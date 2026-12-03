"""L=2 speculative-decode attention for gemma4_text on MLX / Metal: one K/V read serves both query positions.

A sign-speculative step feeds two tokens (positions ``offset`` and ``offset + 1``) through every layer.
Stock mlx-lm handles that with ``RotatingKVCache._update_concat`` (copies the whole ring every step) and a
prefill-shaped SDPA.  Here the cache is never rewritten before attention and never copied:

  * the cache keeps its ``valid_len`` committed keys untouched;
  * the two fresh keys/values ``k_new, v_new`` (``[B, n_kv, 2, HD]``) are read straight from where the
    projection wrote them;
  * after the host has decided accept / reject, ``RingL2Cache.commit_spec`` writes 2 or 1 tokens in place.
    Rollback is therefore free and the ring is bit-identical to what L=1 decoding would have produced.

Visibility per query position (window W = ring size; ``i`` = cache slot, tail 0/1 = the fresh keys):

  * query 0 (position ``offset``):     cache slots except ``exclude_both``; tail 0.  Never tail 1.
  * query 1 (position ``offset + 1``): cache slots except ``exclude_both`` and ``exclude_q1``; tail 0 and 1.

For a full ring (``offset >= W``) token ``offset - W`` sits in slot ``offset % W`` and has left both windows
(``exclude_both``); token ``offset - W + 1`` sits in slot ``(offset + 1) % W``: query 0 still needs it, query 1
does not (``exclude_q1``).  Writing both new tokens into the ring first would overwrite that key before query 0
read it, which is why the fresh keys stay outside the ring until the commit.  ``RingL2Cache.attend_spec``
derives all three numbers; a full-attention cache (``W == S_cap``, never wrapping) passes ``-1, -1``.

Kernel: one threadgroup (128 threads) per (split, kv_head, lane) holds all ``QG = 8`` query rows
(4 heads x 2 positions) and streams K/V once, in tiles of 128 keys.  The virtual key sequence is
``[cache slots 0..valid_len-1] + [tail 0, tail 1]`` and the two masks are a pair of compares per key.
Launch shape follows ``valid_len + 2``: up to 640 keys one launch that writes BF16 directly (every ring);
beyond that two launches (256-key splits, FP32 partials, FP32 merge shared with ``engine.slot_attn``).
Empty splits carry m = -inf, l = 0 and weigh exactly 0.  Strides of q, k, v, k_new, v_new are honoured
(``ensure_row_contiguous=False``), so cache views and transposed projections are never copied.

Contract: bfloat16 q/k/v/k_new/v_new; values finite at every key that is read, including excluded slots
(an excluded slot is read, then masked).  Slots at or beyond ``valid_len`` are never read.
"""

from __future__ import annotations

import math
from functools import lru_cache

import mlx.core as mx

from cellgemma_mlx.slot_attn import _merge_kernel

GQA = 4
HEAD_DIMS = (256, 512)
_NT = 128  # threads per threadgroup == keys per tile
_BLK_SPLIT = 256  # keys per split in the two-launch path
_BLK_SINGLE = 640  # valid_len + 2 <= this -> one split, one launch (ring: 512 + 2)

_HEADER = "#define L2_NT 128\n#define L2_QH 4\n#define L2_QG 8\n"

_SETUP = r"""
    constexpr int DPT = HD / L2_NT;
    uint tid = thread_position_in_threadgroup.x;
    int split = int(threadgroup_position_in_grid.x);
    int kvh = int(threadgroup_position_in_grid.y);
    int b = int(threadgroup_position_in_grid.z);
    int n_kv = k_shape[1];
    int n_rows = n_kv * L2_QH * 2;  // output rows per lane: row = head * 2 + position

    int nv = params[0];
    int ex_both = params[1];
    int ex_q1 = params[2];
    int N = nv + 2;
    int NS = (N + BLK - 1) / BLK;
    int start = split * BLK;
    int end = min(start + BLK, N);

    float sc_scale = scale_arr[0];
    int64_t qs2 = q_strides[2];
    int64_t qs3 = q_strides[3];
    int64_t ks2 = k_strides[2];
    int64_t ks3 = k_strides[3];
    int64_t vs2 = v_strides[2];
    int64_t vs3 = v_strides[3];
    int64_t kns2 = kn_strides[2];
    int64_t kns3 = kn_strides[3];
    int64_t vns2 = vn_strides[2];
    int64_t vns3 = vn_strides[3];
    device const bfloat16_t* kbase = k + int64_t(b) * k_strides[0] + int64_t(kvh) * k_strides[1];
    device const bfloat16_t* vbase = v + int64_t(b) * v_strides[0] + int64_t(kvh) * v_strides[1];
    device const bfloat16_t* knbase = kn + int64_t(b) * kn_strides[0] + int64_t(kvh) * kn_strides[1];
    device const bfloat16_t* vnbase = vn + int64_t(b) * vn_strides[0] + int64_t(kvh) * vn_strides[1];

    threadgroup bfloat16_t sQ[L2_QG * HD];
    threadgroup float sS[L2_QG * L2_NT];
    threadgroup float sM[L2_QG];
    threadgroup float sL[L2_QG];
    threadgroup float sA[L2_QG];

    // row i: head kvh * 4 + i % 4, position i / 4
    for (int i = 0; i < L2_QG; ++i) {
        int64_t qoff = int64_t(b) * q_strides[0] + int64_t(kvh * L2_QH + i % L2_QH) * q_strides[1]
                     + int64_t(i / L2_QH) * qs2;
        for (int d = int(tid); d < HD; d += L2_NT) sQ[i * HD + d] = q[qoff + int64_t(d) * qs3];
    }
    if (tid < L2_QG) {
        sM[tid] = -INFINITY;
        sL[tid] = 0.0f;
        sA[tid] = 1.0f;
    }
    float acc[L2_QG][DPT];
    for (int i = 0; i < L2_QG; ++i)
        for (int e = 0; e < DPT; ++e) acc[i][e] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg = tid / 32;  // simdgroup sg owns rows 2 * sg and 2 * sg + 1
    uint lane = tid % 32;
    for (int t0 = start; t0 < end; t0 += L2_NT) {
        // scores: one key per thread against the 8 query rows
        int j = t0 + int(tid);
        bool valid = j < end;
        float sc[L2_QG];
        for (int i = 0; i < L2_QG; ++i) sc[i] = 0.0f;
        if (valid) {
            bool in_tail = j >= nv;
            device const bfloat16_t* krow = in_tail ? (knbase + int64_t(j - nv) * kns2)
                                                    : (kbase + int64_t(j) * ks2);
            int64_t kst = in_tail ? kns3 : ks3;
            for (int d = 0; d < HD; d += 8) {
                float kk[8];
                for (int e = 0; e < 8; ++e) kk[e] = float(krow[int64_t(d + e) * kst]);
                for (int i = 0; i < L2_QG; ++i) {
                    float a = sc[i];
                    for (int e = 0; e < 8; ++e) a = fma(float(sQ[i * HD + d + e]), kk[e], a);
                    sc[i] = a;
                }
            }
        }
        bool hid0 = (j == ex_both) || (j == nv + 1);
        bool hid1 = (j == ex_both) || (j == ex_q1);
        for (int i = 0; i < L2_QG; ++i) {
            bool hid = (i < L2_QH) ? hid0 : hid1;
            sS[i * L2_NT + tid] = (valid && !hid) ? sc[i] * sc_scale : -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // online-softmax statistics for rows 2 * sg, 2 * sg + 1
        for (int r = 0; r < 2; ++r) {
            int i = int(sg) * 2 + r;
            float x0 = sS[i * L2_NT + lane];
            float x1 = sS[i * L2_NT + lane + 32];
            float x2 = sS[i * L2_NT + lane + 64];
            float x3 = sS[i * L2_NT + lane + 96];
            float tmax = simd_max(max(max(x0, x1), max(x2, x3)));
            float m_old = sM[i];
            float m_new = max(m_old, tmax);
            bool dead = (m_new == -INFINITY);
            float alpha = dead ? 1.0f : metal::precise::exp(m_old - m_new);
            float p0 = dead ? 0.0f : metal::precise::exp(x0 - m_new);
            float p1 = dead ? 0.0f : metal::precise::exp(x1 - m_new);
            float p2 = dead ? 0.0f : metal::precise::exp(x2 - m_new);
            float p3 = dead ? 0.0f : metal::precise::exp(x3 - m_new);
            sS[i * L2_NT + lane] = p0;
            sS[i * L2_NT + lane + 32] = p1;
            sS[i * L2_NT + lane + 64] = p2;
            sS[i * L2_NT + lane + 96] = p3;
            float psum = simd_sum((p0 + p1) + (p2 + p3));
            if (lane == 0) {
                sL[i] = sL[i] * alpha + psum;
                sM[i] = m_new;
                sA[i] = alpha;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int i = 0; i < L2_QG; ++i) {
            float al = sA[i];
            for (int e = 0; e < DPT; ++e) acc[i][e] *= al;
        }
        int jn = min(L2_NT, end - t0);
        for (int jj = 0; jj < jn; ++jj) {
            int jv = t0 + jj;
            bool in_tail = jv >= nv;
            device const bfloat16_t* vrow = in_tail ? (vnbase + int64_t(jv - nv) * vns2)
                                                    : (vbase + int64_t(jv) * vs2);
            int64_t vst = in_tail ? vns3 : vs3;
            vrow += int64_t(int(tid) * DPT) * vst;
            float vv[DPT];
            for (int e = 0; e < DPT; ++e) vv[e] = float(vrow[int64_t(e) * vst]);
            for (int i = 0; i < L2_QG; ++i) {
                float p = sS[i * L2_NT + jj];
                for (int e = 0; e < DPT; ++e) acc[i][e] = fma(p, vv[e], acc[i][e]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

_TAIL_PARTIAL = r"""
    for (int i = 0; i < L2_QG; ++i) {
        int row = (kvh * L2_QH + i % L2_QH) * 2 + i / L2_QH;
        int64_t pidx = (int64_t(b) * n_rows + row) * NS + split;
        for (int e = 0; e < DPT; ++e) o_part[pidx * HD + int(tid) * DPT + e] = acc[i][e];
        if (tid == 0) {
            m_part[pidx] = sM[i];
            l_part[pidx] = sL[i];
        }
    }
"""

# NS == 1 here: the single split is the whole sequence.
_TAIL_FINAL = r"""
    for (int i = 0; i < L2_QG; ++i) {
        int row = (kvh * L2_QH + i % L2_QH) * 2 + i / L2_QH;
        float l = sL[i];
        int64_t obase = (int64_t(b) * n_rows + row) * HD + int(tid) * DPT;
        for (int e = 0; e < DPT; ++e) out[obase + e] = bfloat16_t(l > 0.0f ? acc[i][e] / l : 0.0f);
    }
"""

_SAFE_MATH = {"math_mode": "safe"}
_INPUTS = ["q", "k", "v", "kn", "vn", "scale_arr", "params"]

_partial_kernel = mx.fast.metal_kernel(
    name="l2_gqa_partial",
    input_names=_INPUTS,
    output_names=["o_part", "m_part", "l_part"],
    source=_SETUP + _TAIL_PARTIAL,
    header=_HEADER,
    ensure_row_contiguous=False,
    compile_options=_SAFE_MATH,
)
_final_kernel = mx.fast.metal_kernel(
    name="l2_gqa_single",
    input_names=_INPUTS,
    output_names=["out"],
    source=_SETUP + _TAIL_FINAL,
    header=_HEADER,
    ensure_row_contiguous=False,
    compile_options=_SAFE_MATH,
)


@lru_cache(maxsize=2048)
def _params(valid_len: int, exclude_both: int, exclude_q1: int) -> mx.array:
    return mx.array([valid_len, exclude_both, exclude_q1], dtype=mx.int32)


@lru_cache(maxsize=16)
def _scale_arr(scale: float) -> mx.array:
    return mx.array([scale], dtype=mx.float32)


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _validate(q, k_cache, v_cache, valid_len, k_new, v_new, scale, exclude_both, exclude_q1):
    for name, a in (("q", q), ("k_cache", k_cache), ("v_cache", v_cache), ("k_new", k_new), ("v_new", v_new)):
        if not isinstance(a, mx.array):
            raise ValueError(f"{name} must be an mx.array, got {type(a).__name__}")
        if a.ndim != 4:
            raise ValueError(f"{name} must be 4D, got ndim {a.ndim}")
        if a.dtype != mx.bfloat16:
            raise ValueError(f"{name} must be bfloat16, got {a.dtype}")
    B, n_heads, two, hd = q.shape
    n_kv, s_cap = k_cache.shape[1], k_cache.shape[2]
    if hd not in HEAD_DIMS:
        raise ValueError(f"head_dim must be one of {HEAD_DIMS}, got {hd}")
    if two != 2:
        raise ValueError(f"q must hold two positions [B, H, 2, D], got q.shape={q.shape}")
    if B < 1 or n_kv < 1:
        raise ValueError(f"B and n_kv must be >= 1, got B={B}, n_kv={n_kv}")
    if n_heads != n_kv * GQA:
        raise ValueError(f"need n_heads == {GQA} * n_kv, got q heads={n_heads}, kv heads={n_kv}")
    if tuple(k_cache.shape) != (B, n_kv, s_cap, hd) or tuple(v_cache.shape) != (B, n_kv, s_cap, hd):
        raise ValueError(f"k_cache/v_cache must have shape {(B, n_kv, s_cap, hd)}, got {k_cache.shape} / {v_cache.shape}")
    if tuple(k_new.shape) != (B, n_kv, 2, hd) or tuple(v_new.shape) != (B, n_kv, 2, hd):
        raise ValueError(f"k_new/v_new must have shape {(B, n_kv, 2, hd)}, got {k_new.shape} / {v_new.shape}")
    if isinstance(valid_len, bool) or not isinstance(valid_len, int) or not 0 <= valid_len <= s_cap:
        raise ValueError(f"valid_len must be an int in [0, {s_cap}], got {valid_len!r}")
    for name, idx in (("exclude_both", exclude_both), ("exclude_q1", exclude_q1)):
        if isinstance(idx, bool) or not isinstance(idx, int) or not -1 <= idx < valid_len:
            raise ValueError(f"{name} must be -1 or an int in [0, {valid_len}), got {idx!r}")
    if not isinstance(scale, (int, float)) or not math.isfinite(scale) or abs(float(scale)) > 3.4e38:
        raise ValueError(f"scale must be a finite float32-representable number, got {scale!r}")
    return B, n_kv, hd


def l2_causal_gqa_decode(
    q,
    k_cache,
    v_cache,
    valid_len: int,
    k_new,
    v_new,
    scale: float = 1.0,
    exclude_both: int = -1,
    exclude_q1: int = -1,
):
    """Causal GQA attention for two consecutive query positions with a single K/V read.

    q: [B, 4*n_kv, 2, HD]; k_cache/v_cache: [B, n_kv, S_cap, HD] holding ``valid_len`` committed keys in
    slots ``0..valid_len-1`` (storage order, no ring un-rotation); k_new/v_new: [B, n_kv, 2, HD] the two
    fresh keys/values, NOT in the cache.  Query 0 sees every cache slot except ``exclude_both`` plus fresh
    key 0; query 1 sees every cache slot except ``exclude_both`` and ``exclude_q1`` plus fresh keys 0 and 1.
    Returns [B, 4*n_kv, 2, HD] bfloat16.  Inputs are not modified.
    """
    B, n_kv, hd = _validate(q, k_cache, v_cache, valid_len, k_new, v_new, scale, exclude_both, exclude_q1)
    n_heads = n_kv * GQA
    n_rows = n_heads * 2
    n_keys = valid_len + 2
    inputs = [q, k_cache, v_cache, k_new, v_new, _scale_arr(float(scale)), _params(valid_len, exclude_both, exclude_q1)]
    blk = _BLK_SINGLE if n_keys <= _BLK_SINGLE else _BLK_SPLIT
    ns = _ceil_div(n_keys, blk)
    template = [("HD", hd), ("BLK", blk)]
    grid = (ns * _NT, n_kv, B)

    if ns == 1:
        (out,) = _final_kernel(
            inputs=inputs,
            template=template,
            grid=grid,
            threadgroup=(_NT, 1, 1),
            output_shapes=[(B, n_heads, 2, hd)],
            output_dtypes=[mx.bfloat16],
        )
        return out

    o_part, m_part, l_part = _partial_kernel(
        inputs=inputs,
        template=template,
        grid=grid,
        threadgroup=(_NT, 1, 1),
        output_shapes=[(B, n_rows, ns, hd), (B, n_rows, ns), (B, n_rows, ns)],
        output_dtypes=[mx.float32] * 3,
    )
    (out,) = _merge_kernel(
        inputs=[o_part, m_part, l_part],
        template=[("HD", hd)],
        grid=(_NT, n_rows, B),
        threadgroup=(_NT, 1, 1),
        output_shapes=[(B, n_rows, 1, hd)],
        output_dtypes=[mx.bfloat16],
    )
    return out.reshape(B, n_heads, 2, hd)


class RingL2Cache:
    """Per-layer K/V ring ``[B, n_kv, W, HD]`` (token ``t`` in slot ``t % W``), written in place, never copied.

    ``offset`` is the number of committed tokens.  ``L = 1`` decode steps call ``append``; an ``L = 2``
    speculative step calls ``attend_spec`` (read-only) and then ``commit_spec`` once accept / reject is known.
    For a full-attention layer use ``window = S_cap`` (the ring then never wraps, so no key is excluded);
    the caller must keep ``offset + 2 <= S_cap``.  Layout matches ``compiled_decode._ring_from_cache``.
    """

    def __init__(self, keys: mx.array, values: mx.array, offset: int):
        if keys.ndim != 4 or keys.shape != values.shape:
            raise ValueError(f"keys/values must share one 4D shape, got {keys.shape} / {values.shape}")
        if offset < 0:
            raise ValueError(f"offset must be >= 0, got {offset}")
        self.keys = keys
        self.values = values
        self.offset = offset

    @classmethod
    def empty(cls, batch: int, n_kv: int, window: int, head_dim: int, dtype=mx.bfloat16) -> "RingL2Cache":
        shape = (batch, n_kv, window, head_dim)
        return cls(mx.zeros(shape, dtype), mx.zeros(shape, dtype), 0)

    @property
    def window(self) -> int:
        return self.keys.shape[2]

    @property
    def valid_len(self) -> int:
        return min(self.offset, self.window)

    def spec_mask_args(self) -> tuple[int, int, int]:
        """``(valid_len, exclude_both, exclude_q1)`` for an L=2 step starting at the current offset."""
        w, off = self.window, self.offset
        exclude_both = off % w if off >= w else -1
        exclude_q1 = (off + 1) % w if off + 1 >= w else -1
        return self.valid_len, exclude_both, exclude_q1

    def attend_spec(self, q: mx.array, k_new: mx.array, v_new: mx.array, scale: float = 1.0) -> mx.array:
        """L=2 attention over the committed ring plus the two fresh keys; does not touch the ring."""
        valid_len, exclude_both, exclude_q1 = self.spec_mask_args()
        return l2_causal_gqa_decode(
            q, self.keys, self.values, valid_len, k_new, v_new, scale, exclude_both, exclude_q1
        )

    def append(self, k_new: mx.array, v_new: mx.array) -> None:
        """Write L in (1, 2) tokens at slots ``offset % W ..`` (wrapping) and advance ``offset``."""
        n = k_new.shape[2]
        if n not in (1, 2) or k_new.shape != v_new.shape or k_new.shape[:2] != self.keys.shape[:2] or k_new.shape[3] != self.keys.shape[3]:
            raise ValueError(f"expected k/v [B, n_kv, 1|2, HD] matching the ring, got {k_new.shape} / {v_new.shape}")
        w = self.window
        slot = self.offset % w
        first = min(n, w - slot)
        for buf, x in ((self.keys, k_new), (self.values, v_new)):
            buf[:, :, slot : slot + first, :] = x[:, :, :first, :]
            if first < n:
                buf[:, :, : n - first, :] = x[:, :, first:, :]
        self.offset += n

    def commit_spec(self, k_new: mx.array, v_new: mx.array, accepted: bool) -> None:
        """Finish an L=2 step: write both tokens if accepted, only token 0 on rollback."""
        n = 2 if accepted else 1
        self.append(k_new[:, :, :n, :], v_new[:, :, :n, :])
