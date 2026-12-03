"""Fixed-slot continuous batching for Gemma 4, without padding B=1 prefills.

Only producer layers 0..23 own storage. The decode adapter reuses 22/23 for
layers 24..41 and uses the same per-slot absolute RoPE positions on *all* layers.
The NumPy backend needs no MLX import; MLX storage is explicit opt-in.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from operator import index
from random import Random
from typing import Any, Literal

import numpy as np


N_KV_LAYERS = 24
FULL_LAYERS = frozenset({5, 11, 17, 23})
WINDOW_SIZE = 512
FinishReason = Literal["stop", "length"]


@dataclass(frozen=True, slots=True)
class ScreeningRequest:
    request_id: int
    prompt_ids: Sequence[int]
    max_tokens: int
    seed: int


@dataclass(frozen=True, slots=True)
class CompletedRequest:
    request_id: int
    generated_tokens: list[int]
    finish_reason: FinishReason


@dataclass(slots=True)
class Slot:
    window_size: int
    active: bool = False
    request_id: int | None = None
    prompt_len: int = 0
    generated_tokens: list[int] = field(default_factory=list)
    max_tokens: int = 0
    # Number of tokens consumed by the model, not including the next decode input.
    rope_offset: int = 0
    rng_seed_state: Any = None
    finish_reason: FinishReason | None = None

    @property
    def full_kv_len(self) -> int:
        return self.rope_offset

    @property
    def sliding_ring_pos(self) -> int:
        return self.rope_offset % self.window_size

    @property
    def sliding_valid_len(self) -> int:
        return min(self.rope_offset, self.window_size)


class SlotTable:
    """Host metadata indexed by fixed batch row; inactive rows are never compacted."""

    def __init__(self, B_max: int = 16, *, window_size: int = WINDOW_SIZE):
        if B_max <= 0 or window_size <= 0:
            raise ValueError("B_max and window_size must be positive")
        self.B_max = B_max
        self.window_size = window_size
        self._slots = [Slot(window_size) for _ in range(B_max)]

    def __getitem__(self, slot_id: int) -> Slot:
        if not 0 <= slot_id < self.B_max:
            raise IndexError(f"invalid slot_id: {slot_id}")
        return self._slots[slot_id]

    @property
    def active_mask(self) -> tuple[bool, ...]:
        return tuple(slot.active for slot in self._slots)

    @property
    def active_count(self) -> int:
        return sum(self.active_mask)

    def admit(self, slot_id: int, request: ScreeningRequest, rng_seed_state: Any) -> None:
        if self[slot_id].active:
            raise ValueError(f"slot {slot_id} is already active")
        self._slots[slot_id] = Slot(
            self.window_size,
            active=True,
            request_id=request.request_id,
            prompt_len=len(request.prompt_ids),
            max_tokens=request.max_tokens,
            rng_seed_state=rng_seed_state,
        )

    def retire(self, slot_id: int, reason: FinishReason) -> CompletedRequest:
        slot = self[slot_id]
        if not slot.active or slot.request_id is None:
            raise ValueError(f"slot {slot_id} is not active")
        result = CompletedRequest(slot.request_id, slot.generated_tokens.copy(), reason)
        slot.active = False
        slot.request_id = None
        slot.rng_seed_state = None
        slot.finish_reason = reason
        return result


class FixedSlotKVCache:
    """Static K/V arrays, indexed by producer layer, with layout [B, Hkv, S, D].

    Slots are recycled by changing metadata, without copying or clearing other
    rows. Stale storage outside a slot's *valid* positions may remain, so the
    decode adapter must mask inactive lanes and out-of-range KV. MLX assignment
    builds scatter/slice updates; physical buffer donation is up to MLX.
    """

    def __init__(
        self,
        slot_state: SlotTable,
        *,
        S_max: int = 12800,
        n_kv_heads: int = 2,
        full_head_dim: int = 512,
        sliding_head_dim: int = 256,
        backend: Literal["numpy", "mlx"] = "numpy",
        dtype: Any = None,
    ):
        if min(S_max, n_kv_heads, full_head_dim, sliding_head_dim) <= 0:
            raise ValueError("S_max, n_kv_heads, and head dimensions must be positive")
        if backend == "numpy":
            xp = np
            default_dtype = np.float32
        elif backend == "mlx":
            import mlx.core as mx

            xp = mx
            default_dtype = mx.bfloat16
        else:
            raise ValueError(f"unknown KV cache backend: {backend}")
        self.slot_state = slot_state
        self.S_max = S_max
        self.backend = backend
        self._xp = xp
        dtype = default_dtype if dtype is None else dtype
        self.keys = []
        self.values = []
        for layer in range(N_KV_LAYERS):
            seq_len, head_dim = (
                (S_max, full_head_dim) if layer in FULL_LAYERS
                else (slot_state.window_size, sliding_head_dim)
            )
            shape = (slot_state.B_max, n_kv_heads, seq_len, head_dim)
            self.keys.append(xp.zeros(shape, dtype=dtype))
            self.values.append(xp.zeros(shape, dtype=dtype))

    def token_batch(self, token_ids: Sequence[int]) -> Any:
        return self._xp.array(token_ids, dtype=self._xp.int32).reshape(self.slot_state.B_max, 1)

    def make_rng(self, seed: int) -> Any:
        return Random(seed) if self.backend == "numpy" else self._xp.random.key(seed)

    def insert_prefilled_slot(
        self, slot_id: int, b1_k_list: Sequence[Any], b1_v_list: Sequence[Any], prompt_len: int
    ) -> None:
        """Insert chronological B=1 KV for ``prompt_len`` *consumed* tokens.

        Full inputs can include capacity after the valid prefix. Sliding inputs
        must end with the most recent token (a chronological suffix or the whole
        prompt). The absolute position of each sliding entry determines its ring
        index; when full, the oldest is at the *next* write position.
        """
        if not 0 <= prompt_len <= self.S_max:
            raise ValueError(f"prefill length {prompt_len} outside [0, S_max={self.S_max}]")
        slot = self.slot_state[slot_id]
        if not slot.active or slot.rope_offset:
            raise ValueError(f"slot {slot_id} must be active and empty before prefill insertion")
        self._check_layer_count(b1_k_list, b1_v_list)
        window = self.slot_state.window_size
        valid = min(prompt_len, window)
        for layer, (keys, values) in enumerate(zip(b1_k_list, b1_v_list)):
            _, heads, _, dim = self.keys[layer].shape
            for array in (keys, values):
                if array.ndim != 4 or (array.shape[0], array.shape[1], array.shape[3]) != (1, heads, dim):
                    raise ValueError(f"prefill layer {layer} must have shape [1, {heads}, S, {dim}]")
                size = array.shape[2]
                if layer in FULL_LAYERS and size < prompt_len:
                    raise ValueError(f"full layer {layer} is missing prefill tokens")
                if layer not in FULL_LAYERS and not valid <= size <= prompt_len:
                    raise ValueError(f"sliding layer {layer} does not contain a valid chronological suffix")

        if prompt_len == 0:
            return  # A one-token request has no prefilled KV.
        b = slice(slot_id, slot_id + 1)
        tail_start = (prompt_len - valid) % window
        first = min(valid, window - tail_start)
        for layer in range(N_KV_LAYERS):
            for dst, src in ((self.keys[layer], b1_k_list[layer]), (self.values[layer], b1_v_list[layer])):
                if layer in FULL_LAYERS:
                    dst[b, :, :prompt_len, :] = src[:, :, :prompt_len, :]
                else:
                    tail = src[:, :, -valid:, :]
                    dst[b, :, tail_start:tail_start + first, :] = tail[:, :, :first, :]
                    if first < valid:
                        dst[b, :, :valid - first, :] = tail[:, :, first:, :]
        slot.rope_offset = prompt_len

    @staticmethod
    def _check_layer_count(k_list: Sequence[Any], v_list: Sequence[Any]) -> None:
        if len(k_list) != N_KV_LAYERS or len(v_list) != N_KV_LAYERS:
            raise ValueError(f"expected {N_KV_LAYERS} producer-layer K/V pairs")

    def check_decode_capacity(self, active_mask: Sequence[bool]) -> list[int]:
        """Resolve active row IDs and reject overflow before any decode writes."""
        if len(active_mask) != self.slot_state.B_max:
            raise ValueError("active_mask must have one entry per fixed slot")
        active_ids = [b for b, active in enumerate(active_mask) if active]
        for b in active_ids:
            slot = self.slot_state[b]
            if not slot.active:
                raise ValueError(f"decode mask includes inactive slot {b}")
            if slot.full_kv_len >= self.S_max:
                raise ValueError(f"slot {b} (request {slot.request_id}) would exceed S_max={self.S_max}")
        return active_ids

    def _check_decode_shape(self, layer: int, keys: Any, values: Any) -> None:
        batch, heads, _, dim = self.keys[layer].shape
        expected = (batch, heads, 1, dim)
        if keys.shape != expected or values.shape != expected:
            raise ValueError(f"decode K and V for layer {layer} must both have shape {expected}")

    def _positions(self, active_ids: list[int], *, full: bool) -> Any:
        return self._xp.array([
            self.slot_state[b].full_kv_len if full else self.slot_state[b].sliding_ring_pos
            for b in active_ids
        ], dtype=self._xp.int32)

    def _write_layer(self, layer: int, slots: Any, positions: Any, keys: Any, values: Any) -> None:
        # Omit trailing ':' so MLX 0.32.5 non-adjacent fancy indexing broadcasts to [K, Hkv, D] cleanly
        self.keys[layer][slots, :, positions] = keys[slots, :, 0, :]
        self.values[layer][slots, :, positions] = values[slots, :, 0, :]

    def append_decode_step(self, active_mask: Sequence[bool], k_list: Sequence[Any], v_list: Sequence[Any]) -> None:
        """Write a batch of [B_max, Hkv, 1, D] K/V and advance selected rows once."""
        active_ids = self.check_decode_capacity(active_mask)
        self._check_layer_count(k_list, v_list)
        for layer, (keys, values) in enumerate(zip(k_list, v_list)):
            self._check_decode_shape(layer, keys, values)
        if active_ids:
            slots = self._xp.array(active_ids, dtype=self._xp.int32)
            full_pos = self._positions(active_ids, full=True)
            ring_pos = self._positions(active_ids, full=False)
            for layer, (keys, values) in enumerate(zip(k_list, v_list)):
                self._write_layer(layer, slots, full_pos if layer in FULL_LAYERS else ring_pos, keys, values)
            for b in active_ids:
                self.slot_state[b].rope_offset += 1

    def write_decode_layer(self, layer: int, active_mask: Sequence[bool], keys: Any, values: Any) -> None:
        """Write one producer's KV before its attention, without advancing RoPE.

        The adapter can read the updated KV with a valid length for the current
        token (full: offset + 1, sliding: min(offset + 1, window)). For sliding
        attention the oldest key is at ``(offset + 1 - valid_len) % window``;
        traverse from there to preserve temporal reduction order without rolling
        the ring. Call ``advance_decode_step`` once, after all writes and layers.
        """
        if not 0 <= layer < N_KV_LAYERS:
            raise IndexError(f"invalid KV producer layer: {layer}")
        active_ids = self.check_decode_capacity(active_mask)
        self._check_decode_shape(layer, keys, values)
        if active_ids:
            slots = self._xp.array(active_ids, dtype=self._xp.int32)
            positions = self._positions(active_ids, full=layer in FULL_LAYERS)
            self._write_layer(layer, slots, positions, keys, values)

    def advance_decode_step(self, active_mask: Sequence[bool]) -> None:
        """Advance selected offsets once, for adapters using ``write_decode_layer``."""
        for b in self.check_decode_capacity(active_mask):
            self.slot_state[b].rope_offset += 1


@dataclass(slots=True)
class BatchTelemetry:
    total_decode_steps: int = 0
    total_tokens_generated: int = 0
    prefill_bursts: int = 0
    slot_reuses: int = 0
    _sum_active_slots: int = 0

    @property
    def mean_active_slots(self) -> float:
        return self._sum_active_slots / self.total_decode_steps if self.total_decode_steps else 0.0


class ContinuousBatchScheduler:
    """Synchronous watermark refill followed by fixed-width, lockstep decode.

    ``prefill_b1_fn(full_prompt) -> (keys, values)`` populates N-1 tokens, like
    ``FusedGemma4Model.prefill_kv``. Its adapter packs the per-layer caches as
    chronological arrays (empty time axes for N=1; only the newest window is
    needed for sliding layers). The final prompt token is the first decode input.

    ``decode_step_fn(tokens_b1, slot_state, kv_cache) -> next_tokens_b`` gets a
    [B_max, 1] array, including dummy tokens for inactive lanes. It must commit
    exactly one KV position for each active lane, using one of the cache's two
    write paths, and return [B_max] sampled IDs. Sampling is the adapter's job;
    use/update each active slot's ``rng_seed_state`` independently of other lanes.
    Inactive outputs are ignored. EOS is excluded from outputs and token counts.

    A prompt larger than S_max is rejected at enqueue; decode raises ValueError
    before calling the decode callback if any active slot cannot accept another token.
    """

    def __init__(
        self,
        requests: Iterable[ScreeningRequest],
        *,
        kv_cache: FixedSlotKVCache,
        prefill_b1_fn: Callable[[Sequence[int]], tuple[Sequence[Any], Sequence[Any]]],
        decode_step_fn: Callable[[Any, SlotTable, FixedSlotKVCache], Any],
        watermark: float = 0.75,
        sort_by_length: bool = True,
        eos_ids: Iterable[int] = (1, 106),
        dummy_token_id: int = 0,
        rng_factory: Callable[[int], Any] | None = None,
    ):
        if not 0 <= watermark <= 1:
            raise ValueError("watermark must be between 0 and 1")
        self.kv_cache = kv_cache
        self.slot_state = kv_cache.slot_state
        if self.slot_state.active_count:
            raise ValueError("scheduler needs an empty SlotTable")
        self.prefill_b1_fn = prefill_b1_fn
        self.decode_step_fn = decode_step_fn
        self.eos_ids = frozenset(eos_ids)
        self.refill_threshold = int(watermark * self.slot_state.B_max)
        self._rng_factory = kv_cache.make_rng if rng_factory is None else rng_factory
        self._dummy_token_id = dummy_token_id
        self._input_ids = [dummy_token_id] * self.slot_state.B_max
        self.telemetry = BatchTelemetry()
        pending = list(requests)
        for request in pending:
            if not 1 <= len(request.prompt_ids) <= kv_cache.S_max:
                raise ValueError(f"request {request.request_id} prompt length outside [1, S_max={kv_cache.S_max}]")
            if request.max_tokens < 0:
                raise ValueError(f"request {request.request_id} max_tokens must be non-negative")
        if sort_by_length:
            pending.sort(key=lambda request: len(request.prompt_ids))
        self._pending = deque(pending)

    @property
    def pending_count(self) -> int:
        return len(self._pending)

    def _refill(self, completed: list[CompletedRequest]) -> None:
        burst = False
        for b, active in enumerate(self.slot_state.active_mask):
            if active:
                continue
            # A zero-budget request completes without occupying a KV row.
            while self._pending and self._pending[0].max_tokens == 0:
                request = self._pending.popleft()
                completed.append(CompletedRequest(request.request_id, [], "length"))
            if not self._pending:
                break
            request = self._pending[0]
            keys, values = self.prefill_b1_fn(request.prompt_ids)
            previous = self.slot_state[b]
            self.slot_state.admit(b, request, self._rng_factory(request.seed))
            try:
                self.kv_cache.insert_prefilled_slot(b, keys, values, len(request.prompt_ids) - 1)
            except Exception:
                self.slot_state._slots[b] = previous
                raise
            self._pending.popleft()
            self._input_ids[b] = int(request.prompt_ids[-1])
            if not burst:
                self.telemetry.prefill_bursts += 1
                burst = True
            self.telemetry.slot_reuses += previous.finish_reason is not None

    def step(self) -> list[CompletedRequest]:
        """Refill if due, perform at most one lockstep decode, emit completions."""
        completed: list[CompletedRequest] = []
        active_count = self.slot_state.active_count
        if self._pending and (active_count == 0 or active_count <= self.refill_threshold):
            self._refill(completed)
        mask = self.slot_state.active_mask
        active_ids = self.kv_cache.check_decode_capacity(mask)
        if not active_ids:
            return completed

        offsets = [self.slot_state[b].rope_offset for b in range(self.slot_state.B_max)]
        tokens = self.kv_cache.token_batch(self._input_ids)
        next_tokens = self.decode_step_fn(tokens, self.slot_state, self.kv_cache)
        if hasattr(next_tokens, "tolist"):
            next_tokens = next_tokens.tolist()
        if len(next_tokens) != self.slot_state.B_max:
            raise ValueError("decode_step_fn must return one next token per fixed slot")
        if any(self.slot_state[b].rope_offset != offset + mask[b] for b, offset in enumerate(offsets)):
            raise ValueError("decode_step_fn must advance KV offsets exactly once, only for active slots")
        picks = [(b, index(next_tokens[b])) for b in active_ids]
        stats = self.telemetry
        stats.total_decode_steps += 1
        stats._sum_active_slots += len(active_ids)
        for b, token in picks:
            slot = self.slot_state[b]
            if token in self.eos_ids:
                reason = "stop"
            else:
                slot.generated_tokens.append(token)
                stats.total_tokens_generated += 1
                reason = "length" if len(slot.generated_tokens) == slot.max_tokens else None
            if reason is None:
                self._input_ids[b] = token
            else:
                completed.append(self.slot_state.retire(b, reason))
                self._input_ids[b] = self._dummy_token_id
        return completed

    def run(self) -> list[CompletedRequest]:
        """Drain the pending queue and active slots, returning completion order."""
        completed: list[CompletedRequest] = []
        while self._pending or self.slot_state.active_count:
            completed.extend(self.step())
        return completed
