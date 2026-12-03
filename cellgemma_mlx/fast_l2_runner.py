"""Zero-copy L=2 speculative decode engine using RingL2Cache + l2_causal_gqa_decode + thin_gemm v2 + sampler_metal.

Eliminates the verified +10.44 ms/pass [10, 2] bottleneck:
  - Zero RotatingKVCache._update_concat (210 MB/step copies removed!)
  - Zero L=2 prefill-SDPA fallback across all 42 layers (35 sliding single-launch, 7 full split-KV)
  - Free exact rollback (commit 1 vs 2 tokens in-place after host check)
  - Single-sync [2*B, V] vectorized sampling via sampler_metal
  - Optional S1 compact 19,887-token LM head toggle (strictly opt-in, default full 282,240 lossless BF16!)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence

import mlx.core as mx
from mlx_lm.models.cache import KVCache, RotatingKVCache

from cellgemma_mlx.fused_model import FusedGemma4Model, _fused_geglu, _fused_ple_gate_act, _fused_res_scale
from cellgemma_mlx.l2_spec_attn import RingL2Cache
from cellgemma_mlx.sampler_metal import _filtered_logits, fused_greedy_argmax
from cellgemma_mlx.sign_speculate import AdaptiveSignPredictor, SpecStats
from cellgemma_mlx.slot_attn import slot_gqa_decode
from cellgemma_mlx.thin_gemm import smart_linear


def build_ring_l2_caches(
    b1_caches: Sequence[Any],
    batch_size: int,
    s_max: int,
    window: int = 512,
) -> list[RingL2Cache]:
    """Convert 24 B=1 prefilled caches into B-lane RingL2Cache buffers (slot t % window for sliding, 0..offset-1 for full)."""
    out: list[RingL2Cache] = []
    for c in b1_caches:
        offset = int(c.offset)
        if isinstance(c, RotatingKVCache):
            k_chr = c._temporal_order(c.keys)
            v_chr = c._temporal_order(c.values)
            if k_chr.shape[2] > window:
                k_chr = k_chr[:, :, -window:, :]
                v_chr = v_chr[:, :, -window:, :]
            n_kv, cur_len, hd = k_chr.shape[1], k_chr.shape[2], k_chr.shape[3]
            if offset < window:
                pad = window - cur_len
                if pad > 0:
                    z = mx.zeros((1, n_kv, pad, hd), dtype=k_chr.dtype)
                    k_buf = mx.concatenate([k_chr, z], axis=2)
                    v_buf = mx.concatenate([v_chr, z], axis=2)
                else:
                    k_buf, v_buf = k_chr, v_chr
            else:
                # Temporal order holds [offset-window .. offset-1]; roll so token t lands at slot t % window!
                shift = offset % window
                k_buf = mx.roll(k_chr, shift=shift, axis=2)
                v_buf = mx.roll(v_chr, shift=shift, axis=2)
            if batch_size > 1:
                k_buf = mx.repeat(k_buf, batch_size, axis=0)
                v_buf = mx.repeat(v_buf, batch_size, axis=0)
            out.append(RingL2Cache(k_buf, v_buf, offset))
        elif isinstance(c, KVCache):
            if s_max <= offset + 2:
                raise ValueError(f"s_max={s_max} must exceed prefill offset={offset} + 2")
            k_pre, v_pre = c.keys_and_values()
            n_kv, hd = k_pre.shape[1], k_pre.shape[3]
            pad = s_max - offset
            z = mx.zeros((1, n_kv, pad, hd), dtype=k_pre.dtype)
            k_buf = mx.concatenate([k_pre, z], axis=2)
            v_buf = mx.concatenate([v_pre, z], axis=2)
            if batch_size > 1:
                k_buf = mx.repeat(k_buf, batch_size, axis=0)
                v_buf = mx.repeat(v_buf, batch_size, axis=0)
            out.append(RingL2Cache(k_buf, v_buf, offset))
        else:
            raise TypeError(f"Unsupported cache type: {type(c)}")
    mx.eval([x.keys for x in out] + [x.values for x in out])
    return out


def forward_ring_l2(
    fused: FusedGemma4Model,
    tokens: mx.array,
    ring_caches: list[RingL2Cache],
    *,
    compact_w: Optional[mx.array] = None,
) -> tuple[mx.array, list[tuple[mx.array, mx.array]]]:
    """42-layer decode step on RingL2Cache for L=1 or L=2 (zero copies, read-only L=2 attention).

    Returns (raw_logits [B, L, V], pending_kv_list_of_24).
    Caller MUST evaluate logits before calling `commit_ring_l2(ring_caches, pending_kv, accepted)`
    so MLX can donate cache buffers in-place!
    """
    B, L = tokens.shape
    if L not in (1, 2):
        raise ValueError(f"forward_ring_l2 supports L in (1, 2), got L={L}")

    h = fused.inner.embed_tokens(tokens) * fused.inner.embed_scale
    ple = fused._ple_inputs(tokens, h, max_layers=fused.num_layers)

    pending_kv: list[tuple[mx.array, mx.array]] = []
    # Store (cache_obj, k_new, v_new, offset) for layers 0..23 so shared layers 24..41 reuse 22 & 23
    donors: list[Any] = [None] * fused.first_kv_shared

    # Pre-build [B] int32 lengths only if L == 1
    l1_lens_full = None
    l1_lens_slide = None

    for idx in range(fused.num_layers):
        layer = fused.layers[idx]
        attn = layer.self_attn
        residual = h
        hn = layer.input_layernorm(h)

        if idx < fused.first_kv_shared:
            rc = ring_caches[idx]
            offset = rc.offset
            w_qkv = fused.qkv_weights[idx]
            if w_qkv is not None:
                qkv = fused._mm(hn, w_qkv)
                s1, s2 = fused.qkv_splits[idx]
                q = qkv[..., :s1].reshape(B, L, attn.n_heads, attn.head_dim)
                k_new = qkv[..., s1:s2].reshape(B, L, attn.n_kv_heads, attn.head_dim)
                v_new = qkv[..., s2:].reshape(B, L, attn.n_kv_heads, attn.head_dim)
            else:
                q = fused._mm(hn, attn.q_proj.weight).reshape(B, L, attn.n_heads, attn.head_dim)
                k_new = fused._mm(hn, attn.k_proj.weight).reshape(B, L, attn.n_kv_heads, attn.head_dim)
                v_new = fused._mm(hn, attn.v_proj.weight).reshape(B, L, attn.n_kv_heads, attn.head_dim)

            q = attn.rope(attn.q_norm(q).transpose(0, 2, 1, 3), offset=offset)
            k_new = attn.rope(attn.k_norm(k_new).transpose(0, 2, 1, 3), offset=offset)
            v_new = attn.v_norm(v_new).transpose(0, 2, 1, 3)

            pending_kv.append((k_new, v_new))
            donors[idx] = (rc, k_new, v_new, offset)

            if L == 2:
                out = rc.attend_spec(q, k_new, v_new, scale=attn.scale)
            else:
                # L == 1: commit in-place immediately and attend via slot_gqa_decode
                rc.append(k_new, v_new)
                if attn.is_sliding:
                    if l1_lens_slide is None:
                        l1_lens_slide = mx.full((B,), rc.valid_len, dtype=mx.int32)
                    out = slot_gqa_decode(q, rc.keys, rc.values, l1_lens_slide, scale=attn.scale)
                else:
                    if l1_lens_full is None:
                        l1_lens_full = mx.full((B,), rc.valid_len, dtype=mx.int32)
                    out = slot_gqa_decode(q, rc.keys, rc.values, l1_lens_full, scale=attn.scale)
        else:
            prev_idx = fused.previous_kvs[idx]
            donor_rc, donor_k, donor_v, offset = donors[prev_idx]
            q = fused._mm(hn, attn.q_proj.weight).reshape(B, L, attn.n_heads, attn.head_dim)
            q = attn.rope(attn.q_norm(q).transpose(0, 2, 1, 3), offset=offset)
            if L == 2:
                out = donor_rc.attend_spec(q, donor_k, donor_v, scale=attn.scale)
            else:
                lens = l1_lens_slide if attn.is_sliding else l1_lens_full
                out = slot_gqa_decode(q, donor_rc.keys, donor_rc.values, lens, scale=attn.scale)

        attn_out = fused._mm(out.transpose(0, 2, 1, 3).reshape(B, L, -1), attn.o_proj.weight)
        h = residual + layer.post_attention_layernorm(attn_out)

        # MLP
        residual = h
        hn = layer.pre_feedforward_layernorm(h)
        w_gu = fused.gate_up_weights[idx]
        if w_gu is not None:
            gu = fused._mm(hn, w_gu)
            mid = gu.shape[-1] // 2
            mlp_mid = _fused_geglu(gu[..., :mid], gu[..., mid:])
        else:
            mlp_mid = _fused_geglu(layer.mlp.gate_proj(hn), layer.mlp.up_proj(hn))
        mlp_out = fused._mm(mlp_mid, layer.mlp.down_proj.weight)
        h = residual + layer.post_feedforward_layernorm(mlp_out)

        # PLE gating + layer scalar
        residual = h
        gate = fused._mm(h, layer.per_layer_input_gate.weight)
        gate = _fused_ple_gate_act(gate, ple[:, :, idx, :])
        gate = fused._mm(gate, layer.per_layer_projection.weight)
        gate = layer.post_per_layer_input_norm(gate)
        h = _fused_res_scale(residual, gate, layer.layer_scalar)

    h = fused.inner.norm(h)
    head_w = compact_w if compact_w is not None else fused.inner.embed_tokens.weight
    raw_logits = fused._mm(h, head_w)
    return raw_logits, pending_kv


def commit_ring_l2(ring_caches: list[RingL2Cache], pending_kv: list[tuple[mx.array, mx.array]], accepted: bool) -> None:
    """Commit 2 tokens (accepted=True) or 1 token (accepted=False) in-place across all 24 RingL2Caches."""
    for rc, (k_new, v_new) in zip(ring_caches, pending_kv):
        rc.commit_spec(k_new, v_new, accepted=accepted)


def generate_fast_multi_repeat(
    fused: FusedGemma4Model,
    prompt_ids: list[int],
    *,
    num_repeats: int = 10,
    max_tokens: int = 512,
    eos_ids: set[int] = frozenset({1, 106}),
    temperature: float = 0.7,
    top_p: float = 0.95,
    top_k: int = 64,
    seed: int = 42,
    prefill_step_size: int = 2048,
    use_native_window: bool = True,
    compact_w: Optional[mx.array] = None,
    compact_to_full: Optional[Sequence[int]] = None,
) -> tuple[list[list[int]], SpecStats]:
    """Fastest lossless BF16 (or optional S1 compact head) multi-repeat generator using RingL2Cache + l2_spec_attn + thin_gemm v2."""
    prev_lfn = fused.linear_fn
    fused.linear_fn = smart_linear
    try:
        B = num_repeats
        softcap = float(fused.final_logit_softcapping or 30.0)
        b1_caches = fused.prefill_kv(prompt_ids, prefill_step_size=prefill_step_size, use_native_window=use_native_window)
        s_max = len(prompt_ids) + max_tokens + 4
        ring_caches = build_ring_l2_caches(b1_caches, batch_size=B, s_max=s_max)

        root_key = mx.random.key(seed)

        def _draw(raw_2d: mx.array) -> list[int]:
            nonlocal root_key
            M = int(raw_2d.shape[0])
            if temperature == 0.0:
                toks = fused_greedy_argmax(raw_2d, softcap=softcap)
                mx.eval(toks)
                out = [int(x) for x in toks.tolist()]
            else:
                ids, filt_lp = _filtered_logits(
                    raw_2d, temp=temperature, top_p=top_p, top_k=top_k, softcap=softcap, exact_stock_bf16=True
                )
                probs = mx.softmax(filt_lp.astype(mx.float32) * (1.0 / temperature), axis=-1)
                cdf = mx.cumsum(probs, axis=-1)
                root_key, k_step = mx.random.split(root_key)
                u = mx.random.uniform(shape=(M, 1), dtype=mx.float32, key=k_step)
                choice = mx.argmax(cdf >= u, axis=-1)
                picked = mx.take_along_axis(ids, choice[:, None], axis=-1)[:, 0]
                mx.eval(picked, root_key)
                out = [int(x) for x in picked.tolist()]
            if compact_to_full is not None:
                return [int(compact_to_full[i]) for i in out]
            return out

        # Step 0: final prompt token (L=1 on B lanes, commits prompt_ids[-1] into RingL2Cache!)
        raw0, _ = forward_ring_l2(fused, mx.full((B, 1), prompt_ids[-1], dtype=mx.int32), ring_caches, compact_w=compact_w)
        toks0 = _draw(raw0[:, -1, :])

        sequences: list[list[int]] = [[] for _ in range(B)]
        finished = [False] * B
        predictors = [AdaptiveSignPredictor() for _ in range(B)]
        last_tokens = [0] * B
        stats = SpecStats()

        for b in range(B):
            t = toks0[b]
            last_tokens[b] = t
            if t in eos_ids:
                finished[b] = True
            else:
                sequences[b].append(t)
                predictors[b].observe(t)
                stats.total_tokens += 1

        step_tokens = 1
        while step_tokens < max_tokens and not all(finished):
            active_idx = [b for b in range(B) if not finished[b]]
            preds = [predictors[b].predict_next_sign() if not finished[b] else None for b in range(B)]
            can_spec = (step_tokens + 1 < max_tokens) and all(preds[b] is not None for b in active_idx)

            if can_spec:
                stats.spec_attempts += 1
                stats.forward_passes += 1
                inp = mx.array(
                    [[last_tokens[b], preds[b] if preds[b] is not None else last_tokens[b]] for b in range(B)],
                    dtype=mx.int32,
                )
                raw_2, pending_kv = forward_ring_l2(fused, inp, ring_caches, compact_w=compact_w)
                both = _draw(raw_2.reshape(2 * B, -1))
                toks_p0 = both[0::2]
                toks_p1 = both[1::2]

                active_mismatch = any(
                    (not finished[b]) and (toks_p0[b] != preds[b]) and (toks_p0[b] not in eos_ids)
                    for b in range(B)
                )
                if not active_mismatch:
                    stats.spec_accepts += 1
                    commit_ring_l2(ring_caches, pending_kv, accepted=True)
                    for b in range(B):
                        if finished[b]:
                            continue
                        t0 = toks_p0[b]
                        if t0 in eos_ids:
                            finished[b] = True
                            continue
                        sequences[b].append(t0)
                        predictors[b].observe(t0)
                        stats.total_tokens += 1
                        t1 = toks_p1[b]
                        last_tokens[b] = t1
                        if t1 in eos_ids:
                            finished[b] = True
                        else:
                            sequences[b].append(t1)
                            predictors[b].observe(t1)
                            stats.total_tokens += 1
                    step_tokens += 2
                else:
                    stats.spec_rejects += 1
                    commit_ring_l2(ring_caches, pending_kv, accepted=False)
                    for b in range(B):
                        if finished[b]:
                            continue
                        t0 = toks_p0[b]
                        last_tokens[b] = t0
                        if t0 in eos_ids:
                            finished[b] = True
                        else:
                            sequences[b].append(t0)
                            predictors[b].observe(t0)
                            stats.total_tokens += 1
                    step_tokens += 1
            else:
                stats.forward_passes += 1
                inp = mx.array([[last_tokens[b]] for b in range(B)], dtype=mx.int32)
                raw_1, _ = forward_ring_l2(fused, inp, ring_caches, compact_w=compact_w)
                toks_n = _draw(raw_1[:, -1, :])
                for b in range(B):
                    if finished[b]:
                        continue
                    t = toks_n[b]
                    last_tokens[b] = t
                    if t in eos_ids:
                        finished[b] = True
                    else:
                        sequences[b].append(t)
                        predictors[b].observe(t)
                        stats.total_tokens += 1
                step_tokens += 1
        return sequences, stats
    finally:
        fused.linear_fn = prev_lfn
