"""Workload #2 distinct-prompt screening adapter: FusedGemma4Model + FixedSlotKVCache + slot_attn + sampler_metal.

Wires `engine/continuous_batch.py`'s watermark B=1 prefill + zero-copy fixed-slot scheduler
to `FusedGemma4Model`, `slot_gqa_decode` (HD=256 ring / HD=512 full), and `sampler_metal`.
Zero left-padding, zero BatchKVCache filter/extend copies, zero ring un-rotation during decode.
"""

from __future__ import annotations

from typing import Any, Sequence

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.cache import KVCache, RotatingKVCache

from cellgemma_mlx.continuous_batch import (
    CompletedRequest,
    ContinuousBatchScheduler,
    FixedSlotKVCache,
    FULL_LAYERS,
    N_KV_LAYERS,
    ScreeningRequest,
    SlotTable,
)
from cellgemma_mlx.fused_model import FusedGemma4Model, _fused_geglu, _fused_ple_gate_act, _fused_res_scale
from cellgemma_mlx.sampler_metal import _filtered_logits, fused_greedy_argmax
from cellgemma_mlx.slot_attn import slot_gqa_decode


def _extract_chronological_kv(b1_caches: Sequence[Any]) -> tuple[list[mx.array], list[mx.array]]:
    """Extract chronological [1, n_kv, S, hd] tensors from 24 B=1 prefilled caches."""
    k_list: list[mx.array] = []
    v_list: list[mx.array] = []
    for c in b1_caches:
        if isinstance(c, RotatingKVCache):
            k = c._temporal_order(c.keys)
            v = c._temporal_order(c.values)
        elif isinstance(c, KVCache):
            k, v = c.keys_and_values()
        else:
            raise TypeError(f"Unsupported B=1 cache type: {type(c)}")
        k_list.append(k)
        v_list.append(v)
    return k_list, v_list


def forward_fixed_slot_decode(
    fused_model: FusedGemma4Model,
    tokens_b1: mx.array,
    slot_state: SlotTable,
    kv_cache: FixedSlotKVCache,
    *,
    return_raw_logits: bool = True,
) -> mx.array:
    """Single lockstep [B_max, 1] decode step across all 42 layers using FixedSlotKVCache + slot_gqa_decode.

    Follows ContinuousBatchScheduler's exact contract:
      1. Uses per-slot absolute `rope_offset` for Q/K RoPE on layers 0..23 AND Q RoPE on KV-shared 24..41.
      2. Writes each producer layer's new K/V via `kv_cache.write_decode_layer(...)` BEFORE attention.
      3. Attends over post-write valid lengths (full: offset+1; sliding: min(offset+1, window); inactive: 0).
      4. Calls `kv_cache.advance_decode_step(active_mask)` ONCE after all 42 layers complete.
    """
    active_mask = slot_state.active_mask
    B_max = slot_state.B_max
    window = slot_state.window_size

    # Per-slot RoPE offsets (shape [B_max], int32) and post-write valid KV lengths
    offsets_list = [slot_state[b].rope_offset if active_mask[b] else 0 for b in range(B_max)]
    full_lens_list = [slot_state[b].rope_offset + 1 if active_mask[b] else 0 for b in range(B_max)]
    sliding_lens_list = [
        min(slot_state[b].rope_offset + 1, window) if active_mask[b] else 0 for b in range(B_max)
    ]

    offsets_arr = mx.array(offsets_list, dtype=mx.int32)
    full_lens = mx.array(full_lens_list, dtype=mx.int32)
    sliding_lens = mx.array(sliding_lens_list, dtype=mx.int32)

    h = fused_model.inner.embed_tokens(tokens_b1) * fused_model.inner.embed_scale
    ple = fused_model._ple_inputs(tokens_b1, h, max_layers=fused_model.num_layers)

    for idx in range(fused_model.num_layers):
        layer = fused_model.layers[idx]
        attn = layer.self_attn
        is_full = idx in FULL_LAYERS or (idx >= N_KV_LAYERS and layer.layer_type == "full_attention")
        src_layer = idx if idx < N_KV_LAYERS else fused_model.previous_kvs[idx]
        lens = full_lens if is_full else sliding_lens

        residual = h
        hn = layer.input_layernorm(h)

        if idx < N_KV_LAYERS:
            if fused_model.qkv_weights[idx] is not None:
                qkv = hn @ fused_model.qkv_weights[idx].T
                s1, s2 = fused_model.qkv_splits[idx]
                q = qkv[..., :s1].reshape(B_max, 1, attn.n_heads, attn.head_dim)
                k = qkv[..., s1:s2].reshape(B_max, 1, attn.n_kv_heads, attn.head_dim)
                v = qkv[..., s2:].reshape(B_max, 1, attn.n_kv_heads, attn.head_dim)
            else:
                q = attn.q_proj(hn).reshape(B_max, 1, attn.n_heads, attn.head_dim)
                k = attn.k_proj(hn).reshape(B_max, 1, attn.n_kv_heads, attn.head_dim)
                v = k if attn.use_k_eq_v else attn.v_proj(hn).reshape(B_max, 1, attn.n_kv_heads, attn.head_dim)

            q = attn.rope(attn.q_norm(q).transpose(0, 2, 1, 3), offset=offsets_arr)
            k = attn.rope(attn.k_norm(k).transpose(0, 2, 1, 3), offset=offsets_arr)
            v = attn.v_norm(v).transpose(0, 2, 1, 3)

            kv_cache.write_decode_layer(idx, active_mask, k, v)
        else:
            q = attn.q_proj(hn).reshape(B_max, 1, attn.n_heads, attn.head_dim)
            q = attn.rope(attn.q_norm(q).transpose(0, 2, 1, 3), offset=offsets_arr)

        out = slot_gqa_decode(q, kv_cache.keys[src_layer], kv_cache.values[src_layer], lens, scale=attn.scale)
        attn_out = attn.o_proj(out.transpose(0, 2, 1, 3).reshape(B_max, 1, -1))
        h = residual + layer.post_attention_layernorm(attn_out)

        # MLP
        residual = h
        hn = layer.pre_feedforward_layernorm(h)
        if fused_model.gate_up_weights[idx] is not None:
            gu = hn @ fused_model.gate_up_weights[idx].T
            mid = gu.shape[-1] // 2
            mlp_mid = _fused_geglu(gu[..., :mid], gu[..., mid:])
        else:
            mlp_mid = nn.gelu_approx(layer.mlp.gate_proj(hn)) * layer.mlp.up_proj(hn)
        h = residual + layer.post_feedforward_layernorm(layer.mlp.down_proj(mlp_mid))

        # PLE gating + layer scalar
        residual = h
        gate = layer.per_layer_input_gate(h)
        gate = _fused_ple_gate_act(gate, ple[:, :, idx, :])
        gate = layer.per_layer_projection(gate)
        gate = layer.post_per_layer_input_norm(gate)
        h = _fused_res_scale(residual, gate, layer.layer_scalar)

    kv_cache.advance_decode_step(active_mask)

    h = fused_model.inner.norm(h)
    raw_logits = (
        fused_model.inner.embed_tokens.as_linear(h)
        if fused_model.tie_word_embeddings
        else fused_model.stock_model.lm_head(h)
    )[:, -1, :]
    if return_raw_logits or fused_model.final_logit_softcapping is None:
        return raw_logits
    from mlx_lm.models.gemma4_text import logit_softcap
    return logit_softcap(fused_model.final_logit_softcapping, raw_logits)


def run_screening_batch(
    fused_model: FusedGemma4Model,
    requests: Sequence[ScreeningRequest],
    *,
    B_max: int = 16,
    S_max: int = 8192,
    watermark: float = 0.75,
    sort_by_length: bool = True,
    eos_ids: set[int] = frozenset({1, 106}),
    temperature: float = 0.7,
    top_p: float = 0.95,
    top_k: int = 64,
    prefill_step_size: int = 2048,
    use_native_window: bool = False,
) -> tuple[list[CompletedRequest], Any]:
    """Run a batch of distinct prompts through FixedSlotKVCache + ContinuousBatchScheduler."""
    slot_state = SlotTable(B_max=B_max)
    kv_cache = FixedSlotKVCache(slot_state, S_max=S_max, backend="mlx")
    softcap = float(fused_model.final_logit_softcapping or 30.0)

    def _prefill_b1(prompt_ids: Sequence[int]) -> tuple[list[mx.array], list[mx.array]]:
        caches = fused_model.prefill_kv(list(prompt_ids), prefill_step_size=prefill_step_size, use_native_window=use_native_window)
        return _extract_chronological_kv(caches)

    def _decode_step(tokens_b1: mx.array, st: SlotTable, cache: FixedSlotKVCache) -> list[int]:
        raw = forward_fixed_slot_decode(fused_model, tokens_b1, st, cache, return_raw_logits=True)
        if temperature == 0.0:
            toks = fused_greedy_argmax(raw, softcap=softcap)
            mx.eval(toks)
            return [int(x) for x in toks.tolist()]

        ids, filt_lp = _filtered_logits(
            raw, temp=temperature, top_p=top_p, top_k=top_k, softcap=softcap, exact_stock_bf16=True
        )
        # Single vectorized inverse-CDF draw across all B_max slots using per-slot independent keys
        probs = mx.softmax(filt_lp.astype(mx.float32) * (1.0 / temperature), axis=-1)
        cdf = mx.cumsum(probs, axis=-1)
        # Draw independent uniform per active slot without host syncs via deterministic Philox-style key hash
        u_vals = []
        for b in range(B_max):
            slot = st[b]
            if slot.active:
                k_next, k_step = mx.random.split(slot.rng_seed_state)
                slot.rng_seed_state = k_next
                u_vals.append(mx.random.uniform(shape=(1, 1), dtype=mx.float32, key=k_step))
            else:
                u_vals.append(mx.zeros((1, 1), dtype=mx.float32))
        u = mx.concatenate(u_vals, axis=0)
        choice = mx.argmax(cdf >= u, axis=-1)
        picked = mx.take_along_axis(ids, choice[:, None], axis=-1)[:, 0]
        mx.eval(picked)
        return [int(x) for x in picked.tolist()]

    sched = ContinuousBatchScheduler(
        requests,
        kv_cache=kv_cache,
        prefill_b1_fn=_prefill_b1,
        decode_step_fn=_decode_step,
        eos_ids=eos_ids,
        watermark=watermark,
        sort_by_length=sort_by_length,
    )
    completed = sched.run()
    return completed, sched.telemetry
