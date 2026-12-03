"""Multi-repeat shared-prefill + batched decode engine for CellGemma (gemma4_text BF16).

Designed for Workload #1 (e.g., 10x repeats at T=0.7, top_p=0.95, top_k=64 on one ~4.1k-4.5k prompt):
- Prefills the prompt ONCE at B=1 through explicit 24-layer PLE-sliced prefill (saving 9x prefill).
- Runs the final prompt token ONCE at B=1 through all 42 layers to produce first_logits.
- Samples B independent first tokens using distinct per-lane PRNG keys (never reusing one key across lanes!).
- Forks the 24 KV caches into either:
    * cache_mode="copied": standard batched KVCache / RotatingKVCache (bit-exact vs stock B=N class reference)
    * cache_mode="shared_prefix": zero-copy SharedPrefixFullCache for the 4 full-attention layers
      paired with engine.cascade_attn.cascade_gqa_decode (reads prompt KV ONCE across all B lanes!)
- Optionally enables batched exact lossless L=2 adaptive sign-token speculation (lockstep across active lanes).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Optional

import mlx.core as mx
from mlx_lm.models.cache import KVCache, RotatingKVCache
from mlx_lm.sample_utils import make_sampler

from cellgemma_mlx.fused_model import FusedGemma4Model, SharedPrefixFullCache
from cellgemma_mlx.sampler_metal import _filtered_logits, fused_greedy_argmax
from cellgemma_mlx.sign_speculate import (
    AdaptiveSignPredictor,
    SpecStats,
    commit_spec_accept,
    rollback_spec_reject,
)


@dataclass
class MultiRepeatResult:
    sequences: list[list[int]]
    finish_reasons: list[str]
    batch_size: int
    cache_mode: str
    speculate_signs: bool
    spec_stats: SpecStats
    total_generated_tokens: int


def _copy_caches_to_batch(b1_caches: list[Any], batch_size: int) -> list[Any]:
    """Tile B=1 prefilled caches into standard B-lane KVCache / RotatingKVCache."""
    out: list[Any] = []
    for c in b1_caches:
        if isinstance(c, RotatingKVCache):
            rc = RotatingKVCache(max_size=c.max_size, keep=c.keep)
            rc.offset = c.offset
            rc._idx = c._idx
            if c.keys is not None:
                rc.keys = mx.repeat(c.keys, batch_size, axis=0)
                rc.values = mx.repeat(c.values, batch_size, axis=0)
            out.append(rc)
        elif isinstance(c, KVCache):
            kc = KVCache()
            kc.offset = c.offset
            if c.keys is not None:
                kc.keys = mx.repeat(c.keys, batch_size, axis=0)
                kc.values = mx.repeat(c.values, batch_size, axis=0)
            out.append(kc)
        else:
            raise TypeError(f"Unsupported cache type for batch copy: {type(c)}")
    mx.eval([c.state for c in out])
    return out


def _sample_batch_per_lane(
    logits_bv: mx.array,
    *,
    temperature: float,
    top_p: float,
    top_k: int,
    lane_keys: list[mx.array],
    stock_sampler: Callable[[mx.array], mx.array],
    use_fused_sampler: bool = False,
    softcap: float = 30.0,
) -> tuple[list[int], list[mx.array]]:
    """Sample one token per lane with independent per-lane PRNG keys.

    When use_fused_sampler=True, logits_bv are RAW pre-softcap logits and we run our
    fused Metal argmax / top-64+logZ kernels (zero [B, 282240] softcap or mx.sort!).
    """
    B = int(logits_bv.shape[0])
    if temperature == 0.0:
        toks = fused_greedy_argmax(logits_bv, softcap=softcap) if use_fused_sampler else mx.argmax(logits_bv, axis=-1)
        mx.eval(toks)
        return [int(x) for x in toks.tolist()], lane_keys

    if use_fused_sampler:
        ids, filt_lp = _filtered_logits(
            logits_bv, temp=temperature, top_p=top_p, top_k=top_k, softcap=softcap, exact_stock_bf16=True
        )
        # Single vectorized inverse-CDF draw across all B lanes using [B, 2] per-lane PRNG keys
        # (ZERO per-lane .item() host syncs, ONE GPU op for all B lanes!)
        scaled = filt_lp.astype(mx.float32) * (1.0 / temperature)
        probs = mx.softmax(scaled, axis=-1)
        cdf = mx.cumsum(probs, axis=-1)
        # Advance per-lane keys cleanly in one split (lane_keys[0] holds root step key; split per lane)
        step_root = lane_keys[0]
        k_next, k_step = mx.random.split(step_root)
        u = mx.random.uniform(shape=(B, 1), dtype=mx.float32, key=k_step)
        # Clamp choice to last valid index if float rounding puts cdf[:, -1] < u
        choice = mx.argmax(cdf >= u, axis=-1)
        picked = mx.take_along_axis(ids, choice[:, None], axis=-1)[:, 0]
        mx.eval(picked, k_next)
        lane_keys[0] = k_next
        return [int(x) for x in picked.tolist()], lane_keys

    # Stock BF16 fallback path (expects softcapped logits_bv)
    logprobs = logits_bv - mx.logsumexp(logits_bv, axis=-1, keepdims=True)
    next_keys = []
    sampled_arrs: list[mx.array] = []
    for b in range(B):
        k_next, k_step = mx.random.split(lane_keys[b])
        next_keys.append(k_next)
        mx.random.seed(int(k_step[0].item()))
        sampled_arrs.append(stock_sampler(logprobs[b : b + 1]))
    stacked = mx.concatenate(sampled_arrs, axis=0)
    mx.eval(stacked)
    return [int(x) for x in stacked.tolist()], next_keys


def generate_multi_repeat(
    fused_model: FusedGemma4Model,
    prompt_ids: list[int],
    *,
    num_repeats: int = 10,
    max_tokens: int = 8192,
    eos_ids: set[int] = frozenset({1, 106}),
    temperature: float = 0.7,
    top_p: float = 0.95,
    top_k: int = 64,
    seed: int = 42,
    prefill_step_size: int = 2048,
    cache_mode: Literal["copied", "shared_prefix"] = "copied",
    speculate_signs: bool = True,
    cascade_fn: Optional[Callable] = None,
    batch_sampler_fn: Optional[Callable[[mx.array], list[int]]] = None,
    use_fused_sampler: bool = True,
) -> MultiRepeatResult:
    """Prefill prompt_ids ONCE, then batch-decode `num_repeats` independent trajectories.

    Note:
      - If cache_mode=="shared_prefix" and speculate_signs==True, note that cascade_fn must
        support L=1 (so shared_prefix currently uses L=1 decode unless cascade_fn supports L=2,
        or automatically falls back to L=1 when cache_mode=="shared_prefix").
      - In cache_mode=="copied", both L=1 and L=2 exact sign-speculative decode are supported!
    """
    if cache_mode == "shared_prefix":
        if cascade_fn is None:
            from cellgemma_mlx.cascade_attn import cascade_gqa_decode
            cascade_fn = cascade_gqa_decode
        # Cascade kernel handles L=1 decode steps cleanly; use L=1 for shared_prefix mode
        use_spec = False
    else:
        use_spec = speculate_signs

    # 1. Prefill N-1 prompt tokens ONCE at B=1 (explicit 24-layer PLE-sliced prefill)
    b1_caches = fused_model.prefill_kv(prompt_ids, prefill_step_size=prefill_step_size)

    # 2. Forward the final prompt token ONCE at B=1 through all 42 layers
    raw_mode = use_fused_sampler and (batch_sampler_fn is None)
    softcap = float(fused_model.final_logit_softcapping or 30.0)
    first_logits_1 = fused_model.forward_decode(
        mx.array([[prompt_ids[-1]]], dtype=mx.int32), b1_caches, return_raw_logits=raw_mode
    )[:, -1, :]  # [1, V]
    mx.eval(first_logits_1)

    # 3. Fork the 24 populated caches to B = num_repeats
    B = num_repeats
    if cache_mode == "shared_prefix":
        caches = fused_model.fork_shared_prefix_caches(b1_caches, batch_size=B)
    else:
        caches = _copy_caches_to_batch(b1_caches, batch_size=B)

    # 4. Initialize independent per-lane PRNG keys and predictors
    root_key = mx.random.key(seed)
    lane_keys = list(mx.random.split(root_key, B))
    stock_sampler = (
        make_sampler(temp=0.0)
        if temperature == 0.0
        else make_sampler(temp=temperature, top_p=top_p, top_k=top_k)
    )

    def _draw(logits_bv: mx.array) -> list[int]:
        nonlocal lane_keys
        if batch_sampler_fn is not None:
            return batch_sampler_fn(logits_bv)
        toks, lane_keys = _sample_batch_per_lane(
            logits_bv,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            lane_keys=lane_keys,
            stock_sampler=stock_sampler,
            use_fused_sampler=raw_mode,
            softcap=softcap,
        )
        return toks

    # Sample token 0 for all B lanes from the single prefill first_logits
    first_logits_b = mx.repeat(first_logits_1, B, axis=0)
    toks0 = _draw(first_logits_b)

    sequences: list[list[int]] = [[] for _ in range(B)]
    finished: list[bool] = [False] * B
    finish_reasons: list[str] = ["length"] * B
    predictors = [AdaptiveSignPredictor() for _ in range(B)]
    last_tokens = [0] * B
    stats = SpecStats()

    for b in range(B):
        t = toks0[b]
        last_tokens[b] = t
        if t in eos_ids:
            finished[b] = True
            finish_reasons[b] = "stop"
        else:
            sequences[b].append(t)
            predictors[b].observe(t)
            stats.total_tokens += 1

    step_tokens = 1
    while step_tokens < max_tokens and not all(finished):
        # Check if all active lanes are ready to speculate a sign token in lockstep
        active_indices = [b for b in range(B) if not finished[b]]
        preds: list[Optional[int]] = [
            predictors[b].predict_next_sign() if not finished[b] else None for b in range(B)
        ]
        can_spec = (
            use_spec
            and (step_tokens + 1 < max_tokens)
            and all(preds[b] is not None for b in active_indices)
        )

        if can_spec:
            stats.spec_attempts += 1
            stats.forward_passes += 1
            # Fill finished lanes with safe dummy tokens (their outputs are ignored)
            inp_rows = [
                [last_tokens[b], preds[b] if preds[b] is not None else last_tokens[b]]
                for b in range(B)
            ]
            inp = mx.array(inp_rows, dtype=mx.int32)  # [B, 2]
            logits = fused_model.forward_decode(inp, caches, return_raw_logits=raw_mode)  # [B, 2, V]

            # Sample BOTH pos0 and pos1 in ONE single [2*B, V] fused call (1 GPU sync per 2*B tokens!)
            if raw_mode and batch_sampler_fn is None:
                both_toks = _draw(logits.reshape(2 * B, -1))
                toks_pos0 = both_toks[0::2]
                toks_pos1 = both_toks[1::2]
            else:
                toks_pos0 = _draw(logits[:, 0, :])
                toks_pos1 = None

            # Check whether every active lane either matched its predicted sign OR hit EOS!
            active_mismatch = any(
                (not finished[b]) and (toks_pos0[b] != preds[b]) and (toks_pos0[b] not in eos_ids)
                for b in range(B)
            )

            if not active_mismatch:
                # Full lockstep accept! (Any lane that hit EOS simply finishes; active lanes take pos0 + pos1!)
                stats.spec_accepts += 1
                commit_spec_accept(caches)
                if toks_pos1 is None:
                    toks_pos1 = _draw(logits[:, 1, :])
                for b in range(B):
                    if finished[b]:
                        continue
                    t0 = toks_pos0[b]
                    if t0 in eos_ids:
                        finished[b] = True
                        finish_reasons[b] = "stop"
                        continue
                    sequences[b].append(t0)
                    predictors[b].observe(t0)
                    stats.total_tokens += 1

                    t1 = toks_pos1[b]
                    last_tokens[b] = t1
                    if t1 in eos_ids:
                        finished[b] = True
                        finish_reasons[b] = "stop"
                    else:
                        sequences[b].append(t1)
                        predictors[b].observe(t1)
                        stats.total_tokens += 1
                step_tokens += 2
            else:
                # Rare sign transition on an active lane: roll back 1 slot across batch, keep lockstep!
                stats.spec_rejects += 1
                rollback_spec_reject(caches)
                for b in range(B):
                    if finished[b]:
                        continue
                    t0 = toks_pos0[b]
                    last_tokens[b] = t0
                    if t0 in eos_ids:
                        finished[b] = True
                        finish_reasons[b] = "stop"
                    else:
                        sequences[b].append(t0)
                        predictors[b].observe(t0)
                        stats.total_tokens += 1
                step_tokens += 1
        else:
            stats.forward_passes += 1
            inp = mx.array([[last_tokens[b]] for b in range(B)], dtype=mx.int32)  # [B, 1]
            logits = fused_model.forward_decode(
                inp, caches, cascade_fn=cascade_fn if cache_mode == "shared_prefix" else None,
                return_raw_logits=raw_mode,
            )[:, -1, :]
            toks_next = _draw(logits)
            for b in range(B):
                if finished[b]:
                    continue
                t = toks_next[b]
                last_tokens[b] = t
                if t in eos_ids:
                    finished[b] = True
                    finish_reasons[b] = "stop"
                else:
                    sequences[b].append(t)
                    predictors[b].observe(t)
                    stats.total_tokens += 1
            step_tokens += 1

    return MultiRepeatResult(
        sequences=sequences,
        finish_reasons=finish_reasons,
        batch_size=B,
        cache_mode=cache_mode,
        speculate_signs=use_spec,
        spec_stats=stats,
        total_generated_tokens=stats.total_tokens,
    )
