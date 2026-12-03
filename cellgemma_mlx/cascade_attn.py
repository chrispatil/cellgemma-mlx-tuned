"""Split-prefix (cascade) GQA FlashDecoding kernels for MLX / Metal.

Decode attention for B lanes that share ONE read-only prompt prefix KV and own
private suffix KV caches.  Three kernels, all strictly functional:

  A. shared-prefix partials: grid (n_splits, n_kv_heads, ceil(4B / QG)).  A threadgroup
     loads a block of the single prefix K/V once and attends QG query rows (rows are
     (lane, head-in-group) pairs over ALL lanes) against it, so prefix K/V is read
     ceil(4B / QG) times per KV head instead of B times.  Writes FP32 (O, m, l) per
     (lane, head, split); O is normalised by its own l.
  B1. private-suffix partials: grid (n_suffix_splits, n_kv_heads, B); same maths, each
     threadgroup attends the 4 query heads of one KV group to that lane's own suffix
     (length read per lane on the GPU; empty splits write m=-inf, l=0).
  B2. exact merge: m = max m_i, w_i = exp(m_i - m) * l_i, O = sum(w_i O_i) / sum(w_i)
     in FP32, rounded once to BF16.

Contract: q/k/v are bfloat16 with a contiguous last (head_dim) axis; other axes may be
strided views (e.g. sliced caches) and are never copied.  head_dim == 512, GQA ratio 4.
"""

from __future__ import annotations

import mlx.core as mx

HEAD_DIM = 512
GQA = 4
_NT = 128  # threads per threadgroup == keys per tile
_QG = 16  # query rows per threadgroup in the shared-prefix kernel
_BLK = 256  # keys per split (multiple of _NT)

_PARTIAL_HEAD = r"""
    constexpr int HD = 512;
    constexpr int NT = 128;
    uint tid = thread_position_in_threadgroup.x;
    uint split = threadgroup_position_in_grid.x;
    uint kvh = threadgroup_position_in_grid.y;
    uint z = threadgroup_position_in_grid.z;
    int n_kv = kp_shape[1];
    int NS;
    int n_heads = n_kv * 4;
"""

_SHARED_SETUP = r"""
    int B = q_shape[0];
    int S = kp_shape[2];
    int R = B * 4;
    int row0 = int(z) * QG;
    // per-row (lane b, head h); row i is active when row0 + i < R
    #define ROW_ACTIVE(i) (row0 + (i) < R)
    #define ROW_B(i) ((row0 + (i)) / 4)
    #define ROW_H(i) (int(kvh) * 4 + (row0 + (i)) % 4)
    device const bfloat16_t* kbase = kp + int64_t(kvh) * kp_strides[1];
    device const bfloat16_t* vbase = vp + int64_t(kvh) * vp_strides[1];
    int len = S;
    NS = (S + BLK - 1) / BLK;
"""

_PRIVATE_SETUP = r"""
    int B = q_shape[0];
    int S = kp_shape[2];  // suffix capacity
    int b_lane = int(z);
    int row0 = 0;
    #define ROW_ACTIVE(i) (true)
    #define ROW_B(i) (b_lane)
    #define ROW_H(i) (int(kvh) * 4 + (i))
    device const bfloat16_t* kbase = kp + int64_t(b_lane) * kp_strides[0] + int64_t(kvh) * kp_strides[1];
    device const bfloat16_t* vbase = vp + int64_t(b_lane) * vp_strides[0] + int64_t(kvh) * vp_strides[1];
    int len = min(max(int(lens[int64_t(b_lane) * lens_strides[0]]), 0), S);
    NS = (S + BLK - 1) / BLK;
"""

_PARTIAL_BODY = r"""
    int start = int(split) * BLK;
    int end = min(start + BLK, len);
    float sc_scale = scale_arr[0];
    int64_t qs3 = q_strides[3];
    int64_t ks2 = kp_strides[2];
    int64_t ks3 = kp_strides[3];
    int64_t vs2 = vp_strides[2];
    int64_t vs3 = vp_strides[3];

    threadgroup bfloat16_t sQ[QG * HD];
    threadgroup float sS[QG * NT];
    threadgroup float sM[QG];
    threadgroup float sL[QG];
    threadgroup float sA[QG];

    for (int i = 0; i < QG; ++i) {
        bool act = ROW_ACTIVE(i);
        int64_t qoff = int64_t(ROW_B(i)) * q_strides[0] + int64_t(ROW_H(i)) * q_strides[1];
        for (int d = int(tid); d < HD; d += NT) {
            sQ[i * HD + d] = act ? q[qoff + int64_t(d) * qs3] : bfloat16_t(0.0f);
        }
    }
    if (tid < QG) {
        sM[tid] = -INFINITY;
        sL[tid] = 0.0f;
        sA[tid] = 1.0f;
    }
    float acc[QG][4];
    for (int i = 0; i < QG; ++i)
        for (int e = 0; e < 4; ++e) acc[i][e] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg = tid / 32;
    uint lane = tid % 32;
    for (int t0 = start; t0 < end; t0 += NT) {
        // scores: one key per thread against all QG rows
        int j = t0 + int(tid);
        bool valid = j < end;
        float sc[QG];
        for (int i = 0; i < QG; ++i) sc[i] = 0.0f;
        if (valid) {
            device const bfloat16_t* krow = kbase + int64_t(j) * ks2;
            for (int d = 0; d < HD; d += 8) {
                float kv[8];
                for (int e = 0; e < 8; ++e) kv[e] = float(krow[int64_t(d + e) * ks3]);
                for (int i = 0; i < QG; ++i) {
                    float a = sc[i];
                    for (int e = 0; e < 8; ++e) a = fma(float(sQ[i * HD + d + e]), kv[e], a);
                    sc[i] = a;
                }
            }
        }
        for (int i = 0; i < QG; ++i) sS[i * NT + tid] = valid ? sc[i] * sc_scale : -INFINITY;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // online softmax statistics: simdgroup sg owns rows sg, sg+4, ...
        for (int i = int(sg); i < QG; i += NT / 32) {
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
            for (int e = 0; e < 4; ++e) acc[i][e] *= al;
        }
        int jn = min(NT, end - t0);
        for (int jj = 0; jj < jn; ++jj) {
            device const bfloat16_t* vrow = vbase + int64_t(t0 + jj) * vs2 + int64_t(int(tid) * 4) * vs3;
            float v0 = float(vrow[0]);
            float v1 = float(vrow[vs3]);
            float v2 = float(vrow[2 * vs3]);
            float v3 = float(vrow[3 * vs3]);
            for (int i = 0; i < QG; ++i) {
                float p = sS[i * NT + jj];
                acc[i][0] = fma(p, v0, acc[i][0]);
                acc[i][1] = fma(p, v1, acc[i][1]);
                acc[i][2] = fma(p, v2, acc[i][2]);
                acc[i][3] = fma(p, v3, acc[i][3]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int i = 0; i < QG; ++i) {
        if (!ROW_ACTIVE(i)) continue;
        int64_t pidx = (int64_t(ROW_B(i)) * n_heads + ROW_H(i)) * NS + int(split);
        float l = sL[i];
        float inv = l > 0.0f ? 1.0f / l : 0.0f;
        for (int e = 0; e < 4; ++e) o_part[pidx * HD + int(tid) * 4 + e] = acc[i][e] * inv;
        if (tid == 0) {
            m_part[pidx] = sM[i];
            l_part[pidx] = l;
        }
    }
"""

_MERGE_SRC = r"""
    constexpr int HD = 512;
    uint tid = thread_position_in_threadgroup.x;
    int h = int(threadgroup_position_in_grid.y);
    int b = int(threadgroup_position_in_grid.z);
    int n_heads = o_pre_shape[1];
    int NSP = o_pre_shape[2];
    int NSS = HAS_SUF ? int(o_suf_shape[2]) : 0;
    int64_t pbase = (int64_t(b) * n_heads + h) * NSP;
    int64_t sbase = (int64_t(b) * n_heads + h) * NSS;
    int d0 = int(tid) * 4;

    float m = -INFINITY;
    for (int s = 0; s < NSP; ++s) m = max(m, m_pre[pbase + s]);
    for (int s = 0; s < NSS; ++s) m = max(m, m_suf[sbase + s]);

    float sumw = 0.0f;
    float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int s = 0; s < NSP; ++s) {
        float ms = m_pre[pbase + s];
        float w = (ms == -INFINITY) ? 0.0f : metal::precise::exp(ms - m) * l_pre[pbase + s];
        sumw += w;
        for (int e = 0; e < 4; ++e) o[e] = fma(w, o_pre[(pbase + s) * HD + d0 + e], o[e]);
    }
    for (int s = 0; s < NSS; ++s) {
        float ms = m_suf[sbase + s];
        float w = (ms == -INFINITY) ? 0.0f : metal::precise::exp(ms - m) * l_suf[sbase + s];
        sumw += w;
        for (int e = 0; e < 4; ++e) o[e] = fma(w, o_suf[(sbase + s) * HD + d0 + e], o[e]);
    }
    float inv = sumw > 0.0f ? 1.0f / sumw : 0.0f;
    for (int e = 0; e < 4; ++e) out[(int64_t(b) * n_heads + h) * HD + d0 + e] = bfloat16_t(o[e] * inv);
"""

_shared_kernel = mx.fast.metal_kernel(
    name="cascade_prefix_partial",
    input_names=["q", "kp", "vp", "scale_arr"],
    output_names=["o_part", "m_part", "l_part"],
    header="",
    source=_PARTIAL_HEAD + _SHARED_SETUP + _PARTIAL_BODY,
    ensure_row_contiguous=False,
)
_private_kernel = mx.fast.metal_kernel(
    name="cascade_suffix_partial",
    input_names=["q", "kp", "vp", "scale_arr", "lens"],
    output_names=["o_part", "m_part", "l_part"],
    header="",
    source=_PARTIAL_HEAD + _PRIVATE_SETUP + _PARTIAL_BODY,
    ensure_row_contiguous=False,
)
_merge_kernel = mx.fast.metal_kernel(
    name="cascade_merge",
    input_names=["o_pre", "m_pre", "l_pre", "o_suf", "m_suf", "l_suf"],
    output_names=["out"],
    source=_MERGE_SRC,
)


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def cascade_gqa_decode(q, k_prefix, v_prefix, k_suffix, v_suffix, suffix_len, scale: float = 1.0):
    """Exact split-prefix GQA decode attention.

    q: [B, 8, 1, 512]; k/v_prefix: [1, 2, S_prefix, 512] (shared by all lanes);
    k/v_suffix: [B, 2, S_cap, 512]; suffix_len: int or [B] int32 (<= S_cap).
    Returns [B, 8, 1, 512] bfloat16.
    """
    if q.ndim != 4 or k_prefix.ndim != 4 or v_prefix.ndim != 4 or k_suffix.ndim != 4 or v_suffix.ndim != 4:
        raise ValueError("q, k/v_prefix, and k/v_suffix must all be 4D tensors")
    B, n_heads, one, hd = q.shape
    n_kv = k_prefix.shape[1]
    if B < 1 or n_kv < 1 or one != 1 or hd != HEAD_DIM or n_heads != n_kv * GQA:
        raise ValueError(f"Unsupported shapes: q={q.shape}, k_prefix={k_prefix.shape} (need one=1, hd=512, GQA=4)")
    if k_prefix.shape[0] != 1 or k_prefix.shape != v_prefix.shape or k_prefix.shape[3] != hd:
        raise ValueError(f"Invalid prefix KV shapes: k_prefix={k_prefix.shape}, v_prefix={v_prefix.shape}")
    s_prefix = k_prefix.shape[2]
    if s_prefix < 1:
        raise ValueError("s_prefix must be >= 1")
    for name, a in (("q", q), ("k_prefix", k_prefix), ("v_prefix", v_prefix), ("k_suffix", k_suffix), ("v_suffix", v_suffix)):
        if a.dtype != mx.bfloat16:
            raise ValueError(f"{name} must be bfloat16, got {a.dtype}")
    s_cap = k_suffix.shape[2]
    if k_suffix.shape != (B, n_kv, s_cap, hd) or v_suffix.shape != (B, n_kv, s_cap, hd):
        raise ValueError(f"Invalid suffix KV shapes: k={k_suffix.shape}, v={v_suffix.shape}, expected {(B, n_kv, s_cap, hd)}")

    if isinstance(suffix_len, int):
        if suffix_len < 0 or suffix_len > s_cap:
            raise ValueError(f"suffix_len={suffix_len} out of range [0, s_cap={s_cap}]")
        has_suf = suffix_len > 0
        lens = mx.full((B,), suffix_len, dtype=mx.int32) if has_suf else None
    else:
        if suffix_len.shape != (B,) or suffix_len.dtype != mx.int32:
            raise ValueError(f"suffix_len array must have shape {(B,)} and dtype int32, got {suffix_len.shape}/{suffix_len.dtype}")
        has_suf = s_cap > 0
        lens = suffix_len

    scale_arr = mx.array([scale], dtype=mx.float32)
    ns_pre = _ceil_div(s_prefix, _BLK)
    tmpl = [("BLK", _BLK), ("QG", _QG)]
    o_pre, m_pre, l_pre = _shared_kernel(
        inputs=[q, k_prefix, v_prefix, scale_arr],
        template=tmpl,
        grid=(ns_pre * _NT, n_kv, _ceil_div(B * GQA, _QG)),
        threadgroup=(_NT, 1, 1),
        output_shapes=[(B, n_heads, ns_pre, hd), (B, n_heads, ns_pre), (B, n_heads, ns_pre)],
        output_dtypes=[mx.float32] * 3,
    )

    if has_suf:
        ns_suf = _ceil_div(s_cap, _BLK)
        o_suf, m_suf, l_suf = _private_kernel(
            inputs=[q, k_suffix, v_suffix, scale_arr, lens],
            template=[("BLK", _BLK), ("QG", GQA)],
            grid=(ns_suf * _NT, n_kv, B),
            threadgroup=(_NT, 1, 1),
            output_shapes=[(B, n_heads, ns_suf, hd), (B, n_heads, ns_suf), (B, n_heads, ns_suf)],
            output_dtypes=[mx.float32] * 3,
        )
    else:
        o_suf, m_suf, l_suf = o_pre, m_pre, l_pre  # unused placeholders

    (out,) = _merge_kernel(
        inputs=[o_pre, m_pre, l_pre, o_suf, m_suf, l_suf],
        template=[("HAS_SUF", has_suf)],
        grid=(_NT, n_heads, B),
        threadgroup=(_NT, 1, 1),
        output_shapes=[(B, n_heads, 1, hd)],
        output_dtypes=[mx.bfloat16],
    )
    return out
