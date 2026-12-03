"""Variable-length per-slot GQA FlashDecoding kernels for MLX / Metal (fixed-slot continuous batching).

Decode attention for B independent slots, each with its own valid length, for gemma4_text:

  * full-attention layers: head_dim 512, K/V ``[B, n_kv, S_max, 512]``, ``slot_lens[b]`` valid keys
    (positions ``0 <= j < len`` are the slot's absolute positions 0..len-1);
  * sliding-window layers: head_dim 256, ring buffer K/V ``[B, n_kv, 512, 256]``,
    ``valid_lens[b] = min(tokens_seen, 512)``.  Absolute RoPE is already baked into every stored K
    and softmax is permutation-invariant over keys, so the ring is attended in storage order
    ``0 <= j < valid_lens[b]`` with NO un-rotation.

Both use the same kernel (``HD`` is a template constant).  One threadgroup (128 threads) handles one
(split, kv_head, slot): its 4 query heads (GQA = 4) share every K/V read, giving 16 (HD=512) or
8 (HD=256) FP32 accumulators per thread.  All kernels are strictly functional
(``ensure_row_contiguous=False``) and honour every stride of q, k, v and lens.

Two shapes of launch, chosen by ``S_max``:

  * ``S_max <= 512``: ONE launch.  A single split of 512 keys; the kernel normalises and writes the
    BF16 output directly (this is the ring-buffer case).
  * otherwise: TWO launches.  Stage 1 writes unnormalised FP32 partials (O_i, m_i, l_i) per 256-key
    split; stage 2 merges in FP32 (M = max m_i, w_i = exp(m_i - M), O = sum w_i O_i / sum w_i l_i)
    and rounds ONCE to BF16.  Empty splits carry m = -inf, l = 0, O = 0 and weigh exactly 0, so no
    ``exp(-inf - -inf)`` is ever evaluated.  ``len == 0`` returns exactly 0.0 and K/V rows of an
    empty slot (or at positions >= len) are never read.

Contract: q/k/v bfloat16, any strides; lens int32 ``[B]`` (any stride) with ``0 <= len <= S_max``.
A length outside that range is a scheduler bug: that slot's whole output is NaN (loud, no host sync,
safe under ``mx.compile``; the flag travels as ``l < 0`` and a NaN bit pattern is written directly, so it
does not depend on NaN tests surviving the compiler; kernels are compiled with math_mode "safe", the
installed mlx default, so ``-inf`` comparisons keep IEEE behaviour) and none of its K/V is read.  q, k, v must be finite for valid positions.
Pass ``check_lens=True`` (eager only: it evaluates ``lens``) to raise ``ValueError`` instead.
"""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np

GQA = 4
HEAD_DIMS = (256, 512)
_NT = 128  # threads per threadgroup == keys per tile (4 simdgroups == QG rows, one row each)
_BLK_SPLIT = 256  # keys per split in the two-launch path
_BLK_SINGLE = 512  # S_max <= this -> one split, one launch

_SETUP = r"""
    constexpr int NT = 128;
    constexpr int QG = 4;              // query heads per KV head
    constexpr int DPT = HD / NT;       // output dims per thread
    uint tid = thread_position_in_threadgroup.x;
    int split = int(threadgroup_position_in_grid.x);
    int kvh = int(threadgroup_position_in_grid.y);
    int b = int(threadgroup_position_in_grid.z);
    int n_kv = k_shape[1];
    int n_heads = n_kv * QG;
    int S = k_shape[2];
    int NS = (S + BLK - 1) / BLK;

    int raw_len = int(lens[int64_t(b) * lens_strides[0]]);
    bool bad = (raw_len < 0) || (raw_len > S);
    int n_valid = bad ? 0 : raw_len;
    int start = split * BLK;
    int end = min(start + BLK, n_valid);

    float sc_scale = scale_arr[0];
    int64_t qs3 = q_strides[3];
    int64_t ks2 = k_strides[2];
    int64_t ks3 = k_strides[3];
    int64_t vs2 = v_strides[2];
    int64_t vs3 = v_strides[3];
    device const bfloat16_t* kbase = k + int64_t(b) * k_strides[0] + int64_t(kvh) * k_strides[1];
    device const bfloat16_t* vbase = v + int64_t(b) * v_strides[0] + int64_t(kvh) * v_strides[1];

    threadgroup bfloat16_t sQ[QG * HD];
    threadgroup float sS[QG * NT];
    threadgroup float sM[QG];
    threadgroup float sL[QG];
    threadgroup float sA[QG];

    for (int i = 0; i < QG; ++i) {
        int64_t qoff = int64_t(b) * q_strides[0] + int64_t(kvh * QG + i) * q_strides[1];
        for (int d = int(tid); d < HD; d += NT) sQ[i * HD + d] = q[qoff + int64_t(d) * qs3];
    }
    if (tid < QG) {
        sM[tid] = -INFINITY;
        sL[tid] = 0.0f;
        sA[tid] = 1.0f;
    }
    float acc[QG][DPT];
    for (int i = 0; i < QG; ++i)
        for (int e = 0; e < DPT; ++e) acc[i][e] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg = tid / 32;   // simdgroup sg owns query row sg
    uint lane = tid % 32;
    for (int t0 = start; t0 < end; t0 += NT) {
        // scores: one key per thread against the 4 query rows
        int j = t0 + int(tid);
        bool valid = j < end;
        float sc[QG];
        for (int i = 0; i < QG; ++i) sc[i] = 0.0f;
        if (valid) {
            device const bfloat16_t* krow = kbase + int64_t(j) * ks2;
            for (int d = 0; d < HD; d += 8) {
                float kk[8];
                for (int e = 0; e < 8; ++e) kk[e] = float(krow[int64_t(d + e) * ks3]);
                for (int i = 0; i < QG; ++i) {
                    float a = sc[i];
                    for (int e = 0; e < 8; ++e) a = fma(float(sQ[i * HD + d + e]), kk[e], a);
                    sc[i] = a;
                }
            }
        }
        for (int i = 0; i < QG; ++i) sS[i * NT + tid] = valid ? sc[i] * sc_scale : -INFINITY;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // online-softmax statistics for row sg
        {
            int i = int(sg);
            float x0 = sS[i * NT + lane];
            float x1 = sS[i * NT + lane + 32];
            float x2 = sS[i * NT + lane + 64];
            float x3 = sS[i * NT + lane + 96];
            float tmax = simd_max(max(max(x0, x1), max(x2, x3)));
            float m_old = sM[i];
            float m_new = max(m_old, tmax);
            bool dead = (m_new == -INFINITY);
            float alpha = dead ? 1.0f : metal::precise::exp(m_old - m_new);
            float p0 = dead ? 0.0f : metal::precise::exp(x0 - m_new);
            float p1 = dead ? 0.0f : metal::precise::exp(x1 - m_new);
            float p2 = dead ? 0.0f : metal::precise::exp(x2 - m_new);
            float p3 = dead ? 0.0f : metal::precise::exp(x3 - m_new);
            sS[i * NT + lane] = p0;
            sS[i * NT + lane + 32] = p1;
            sS[i * NT + lane + 64] = p2;
            sS[i * NT + lane + 96] = p3;
            float psum = simd_sum((p0 + p1) + (p2 + p3));
            if (lane == 0) {
                sL[i] = sL[i] * alpha + psum;
                sM[i] = m_new;
                sA[i] = alpha;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int i = 0; i < QG; ++i) {
            float al = sA[i];
            for (int e = 0; e < DPT; ++e) acc[i][e] *= al;
        }
        int jn = min(NT, end - t0);
        for (int jj = 0; jj < jn; ++jj) {
            device const bfloat16_t* vrow = vbase + int64_t(t0 + jj) * vs2 + int64_t(int(tid) * DPT) * vs3;
            float vv[DPT];
            for (int e = 0; e < DPT; ++e) vv[e] = float(vrow[int64_t(e) * vs3]);
            for (int i = 0; i < QG; ++i) {
                float p = sS[i * NT + jj];
                for (int e = 0; e < DPT; ++e) acc[i][e] = fma(p, vv[e], acc[i][e]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

_TAIL_PARTIAL = r"""
    for (int i = 0; i < QG; ++i) {
        int h = kvh * QG + i;
        int64_t pidx = (int64_t(b) * n_heads + h) * NS + split;
        for (int e = 0; e < DPT; ++e) o_part[pidx * HD + int(tid) * DPT + e] = acc[i][e];
        if (tid == 0) {
            m_part[pidx] = sM[i];
            l_part[pidx] = bad ? -1.0f : sL[i];  // l < 0 flags an out-of-contract length
        }
    }
"""

# NS == 1 here: the single split is the whole sequence.
_TAIL_FINAL = r"""
    for (int i = 0; i < QG; ++i) {
        int h = kvh * QG + i;
        float l = sL[i];
        int64_t obase = (int64_t(b) * n_heads + h) * HD + int(tid) * DPT;
        for (int e = 0; e < DPT; ++e) {
            out[obase + e] = bad ? BF16_NAN : bfloat16_t(l > 0.0f ? acc[i][e] / l : 0.0f);
        }
    }
"""

_MERGE_SRC = r"""
    constexpr int NT = 128;
    constexpr int DPT = HD / NT;
    uint tid = thread_position_in_threadgroup.x;
    int h = int(threadgroup_position_in_grid.y);
    int b = int(threadgroup_position_in_grid.z);
    int n_heads = o_part_shape[1];
    int NS = o_part_shape[2];
    int64_t base = (int64_t(b) * n_heads + h) * NS;
    int d0 = int(tid) * DPT;

    float M = -INFINITY;
    bool bad = false;
    for (int s = 0; s < NS; ++s) {
        float ms = m_part[base + s];
        bad = bad || (l_part[base + s] < 0.0f);
        M = max(M, ms);
    }
    float L = 0.0f;
    float o[DPT];
    for (int e = 0; e < DPT; ++e) o[e] = 0.0f;
    for (int s = 0; s < NS; ++s) {
        float ms = m_part[base + s];
        float w = (ms == -INFINITY) ? 0.0f : metal::precise::exp(ms - M);
        L = fma(w, l_part[base + s], L);
        for (int e = 0; e < DPT; ++e) o[e] = fma(w, o_part[(base + s) * HD + d0 + e], o[e]);
    }
    for (int e = 0; e < DPT; ++e) {
        out[(int64_t(b) * n_heads + h) * HD + d0 + e] = bad ? BF16_NAN : bfloat16_t(L > 0.0f ? o[e] / L : 0.0f);
    }
"""

_SAFE_MATH = {"math_mode": "safe"}
_HEADER = "#define BF16_NAN bfloat16_t(as_type<float>(0x7FC00000u))\n"
_INPUTS = ["q", "k", "v", "scale_arr", "lens"]

_partial_kernel = mx.fast.metal_kernel(
    name="slot_gqa_partial",
    input_names=_INPUTS,
    output_names=["o_part", "m_part", "l_part"],
    source=_SETUP + _TAIL_PARTIAL,
    header=_HEADER,
    ensure_row_contiguous=False,
    compile_options=_SAFE_MATH,
)
_final_kernel = mx.fast.metal_kernel(
    name="slot_gqa_single",
    input_names=_INPUTS,
    output_names=["out"],
    source=_SETUP + _TAIL_FINAL,
    header=_HEADER,
    ensure_row_contiguous=False,
    compile_options=_SAFE_MATH,
)
_merge_kernel = mx.fast.metal_kernel(
    name="slot_gqa_merge",
    input_names=["o_part", "m_part", "l_part"],
    output_names=["out"],
    source=_MERGE_SRC,
    header=_HEADER,
    ensure_row_contiguous=False,
    compile_options=_SAFE_MATH,
)


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _validate(q, k_cache, v_cache, slot_lens, scale):
    for name, a in (("q", q), ("k_cache", k_cache), ("v_cache", v_cache), ("slot_lens", slot_lens)):
        if not isinstance(a, mx.array):
            raise ValueError(f"{name} must be an mx.array, got {type(a).__name__}")
    if q.ndim != 4 or k_cache.ndim != 4 or v_cache.ndim != 4:
        raise ValueError(f"q, k_cache, v_cache must be 4D, got ndim {q.ndim}, {k_cache.ndim}, {v_cache.ndim}")
    B, n_heads, one, hd = q.shape
    n_kv, s_max = k_cache.shape[1], k_cache.shape[2]
    if hd not in HEAD_DIMS:
        raise ValueError(f"head_dim must be one of {HEAD_DIMS}, got {hd}")
    if one != 1:
        raise ValueError(f"q must be a single decode token [B, H, 1, D], got q.shape={q.shape}")
    if B < 1 or n_kv < 1 or s_max < 1:
        raise ValueError(f"B, n_kv and S_max must be >= 1, got B={B}, n_kv={n_kv}, S_max={s_max}")
    if n_heads != n_kv * GQA:
        raise ValueError(f"need n_heads == {GQA} * n_kv, got q heads={n_heads}, k_cache kv heads={n_kv}")
    expected = (B, n_kv, s_max, hd)
    if tuple(k_cache.shape) != expected or tuple(v_cache.shape) != expected:
        raise ValueError(f"k_cache/v_cache must have shape {expected}, got {k_cache.shape} / {v_cache.shape}")
    for name, a in (("q", q), ("k_cache", k_cache), ("v_cache", v_cache)):
        if a.dtype != mx.bfloat16:
            raise ValueError(f"{name} must be bfloat16, got {a.dtype}")
    if tuple(slot_lens.shape) != (B,) or slot_lens.dtype != mx.int32:
        raise ValueError(f"slot_lens must have shape {(B,)} and dtype int32, got {slot_lens.shape}/{slot_lens.dtype}")
    if not isinstance(scale, (int, float)) or not math.isfinite(scale) or abs(float(scale)) > 3.4e38:
        raise ValueError(f"scale must be a finite float32-representable number, got {scale!r}")
    return B, n_kv, s_max, hd


def slot_gqa_decode(q, k_cache, v_cache, slot_lens, scale: float = 1.0, *, check_lens: bool = False):
    """Per-slot variable-length GQA decode attention.

    q: [B, 4*n_kv, 1, HD]; k_cache/v_cache: [B, n_kv, S_max, HD]; slot_lens: int32 [B] with
    0 <= len <= S_max; HD in (256, 512), bfloat16 throughout.  Slot b attends keys 0..len[b]-1 in
    storage order (for a sliding-window ring buffer pass valid_lens; no un-rotation is needed).
    Returns [B, 4*n_kv, 1, HD] bfloat16; a slot with len == 0 yields exactly 0.0.
    """
    B, n_kv, s_max, hd = _validate(q, k_cache, v_cache, slot_lens, scale)
    if check_lens:
        lo, hi = int(slot_lens.min().item()), int(slot_lens.max().item())
        if lo < 0 or hi > s_max:
            raise ValueError(f"slot_lens must lie in [0, {s_max}], got min={lo}, max={hi}")
    n_heads = n_kv * GQA
    scale_arr = mx.array([scale], dtype=mx.float32)
    inputs = [q, k_cache, v_cache, scale_arr, slot_lens]
    blk = _BLK_SINGLE if s_max <= _BLK_SINGLE else _BLK_SPLIT
    ns = _ceil_div(s_max, blk)
    template = [("HD", hd), ("BLK", blk)]
    grid = (ns * _NT, n_kv, B)

    if ns == 1:
        (out,) = _final_kernel(
            inputs=inputs,
            template=template,
            grid=grid,
            threadgroup=(_NT, 1, 1),
            output_shapes=[(B, n_heads, 1, hd)],
            output_dtypes=[mx.bfloat16],
        )
        return out

    o_part, m_part, l_part = _partial_kernel(
        inputs=inputs,
        template=template,
        grid=grid,
        threadgroup=(_NT, 1, 1),
        output_shapes=[(B, n_heads, ns, hd), (B, n_heads, ns), (B, n_heads, ns)],
        output_dtypes=[mx.float32] * 3,
    )
    (out,) = _merge_kernel(
        inputs=[o_part, m_part, l_part],
        template=[("HD", hd)],
        grid=(_NT, n_heads, B),
        threadgroup=(_NT, 1, 1),
        output_shapes=[(B, n_heads, 1, hd)],
        output_dtypes=[mx.bfloat16],
    )
    return out


def _as_f32(x) -> np.ndarray:
    if isinstance(x, mx.array):  # converting evaluates the array
        return np.array(x.astype(mx.float32))
    return np.asarray(x, dtype=np.float32)


def slot_gqa_decode_reference_numpy(q, k_cache, v_cache, slot_lens, scale: float = 1.0) -> np.ndarray:
    """CPU FP32 reference with the same contract as ``slot_gqa_decode``.

    Accepts numpy arrays or mx arrays (converted to float32; bf16 inputs are therefore taken at
    their exact bf16 values).  Returns float32 ``[B, 4*n_kv, 1, HD]``: len == 0 gives 0.0 and a
    length outside [0, S_max] gives NaN, like the kernel.  Round the result to bf16 before
    comparing against the kernel output.
    """
    qn, kn, vn = _as_f32(q), _as_f32(k_cache), _as_f32(v_cache)
    lens = np.asarray(slot_lens).astype(np.int64).reshape(-1)
    B, n_heads, _, hd = qn.shape
    n_kv, s_max = kn.shape[1], kn.shape[2]
    out = np.zeros((B, n_heads, 1, hd), dtype=np.float32)
    for b in range(B):
        n = int(lens[b])
        if n < 0 or n > s_max:
            out[b] = np.nan
            continue
        if n == 0:
            continue
        for h in range(n_heads):
            kvh = h // GQA
            s = (kn[b, kvh, :n] @ qn[b, h, 0]) * np.float32(scale)
            p = np.exp(s - s.max())
            out[b, h, 0] = (p @ vn[b, kvh, :n]) / p.sum()
    return out
