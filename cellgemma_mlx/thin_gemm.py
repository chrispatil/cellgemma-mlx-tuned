"""One-pass BF16 NT projection for 8..32 flattened activation rows on M3 Max.

MLX GemvWide streams W once per <=5 vectors and declines a fourth pass. Here
one threadgroup owns all M rows for a strip of N: no other group needs those
weights. K is striped over SIMD groups so even a narrow projection has work
for all cores. A (small and cacheable) is shared across strips via the cache.
"""
from __future__ import annotations

from functools import lru_cache
from math import prod

import mlx.core as mx

M_MIN, M_MAX = 8, 32

_HEADER = r"""
#include <metal_simdgroup_matrix>
using namespace metal;

// A row-contiguous view may still start one BF16 word into its allocation.
// The packed vector only requires 2-byte alignment, unlike ushort4.
template <int V, typename Ptr>
inline ushort4 thin_load(Ptr p) {
    if constexpr (V == 4)
        return ushort4(*reinterpret_cast<device const packed_ushort4*>(p));
    else
        return ushort4(as_type<ushort>(*p));
}
"""
_SOURCE = r"""
    using frag = metal::simdgroup_matrix<float, 8, 8>;
    constexpr int MF = (M + 7) / 8, NF = BN / 8;
    constexpr int plane = MF * 8 * BN;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint n0 = threadgroup_position_in_grid.y * BN;

    // M3 8x8 fragment lane layout (MLX steel/gemm/mma.h, get_coord).
    // Each lane owns two adjacent columns. Compute W @ A.T internally
    // so these two elements are contiguous in the *weight* loads.
    const uint r = (lane / 4 & 4) + (lane / 2 & 3);
    const uint c = (lane / 4 & 2) * 2 + (lane & 1) * 2;
    frag acc[MF][NF];
    #pragma clang loop unroll(full)
    for (int i = 0; i < MF; ++i) {
        #pragma clang loop unroll(full)
        for (int j = 0; j < NF; ++j)
            acc[i][j] = metal::make_filled_simdgroup_matrix<float, 8>(0.0f);
    }

    // Virtual padding: only the last fragment can alias the last real row.
    // Its extra results are never stored. No A copy or tail test in the K loop.
    ulong a0[MF], a1[MF];
    #pragma clang loop unroll(full)
    for (int i = 0; i < MF; ++i) {
        const uint t = 8*i + c;
        a0[i] = ulong(metal::min(t, uint(M-1))) * K + V*r;
        a1[i] = ulong(metal::min(t+1u, uint(M-1))) * K + V*r;
    }

    // For q=0..V-1 each MMA contracts eight K coordinates k + V*d + q
    // (d=0..7). The same permutation on W and A covers 8*V terms exactly.
    // Each A packet stays in registers across all NF output fragments.
    for (uint k = sg * (8*V); k < K; k += KS * (8*V)) {
        ushort4 wl[NF], wh[NF];
        #pragma clang loop unroll(full)
        for (int j = 0; j < NF; ++j) {
            const ulong off = ulong(n0 + 8*j + r) * K + k + V*c;
            wl[j] = thin_load<V>(w + off);
            wh[j] = thin_load<V>(w + off + V);
        }
        #pragma clang loop unroll(full)
        for (int i = 0; i < MF; ++i) {
            const ushort4 lo = thin_load<V>(a + a0[i] + k);
            const ushort4 hi = thin_load<V>(a + a1[i] + k);
            #pragma clang loop unroll(full)
            for (int q = 0; q < V; ++q) {
                frag at;
                at.thread_elements()[0] = float(as_type<bfloat16_t>(lo[q]));
                at.thread_elements()[1] = float(as_type<bfloat16_t>(hi[q]));
                #pragma clang loop unroll(full)
                for (int j = 0; j < NF; ++j) {
                    frag wt;
                    wt.thread_elements()[0] = float(as_type<bfloat16_t>(wl[j][q]));
                    wt.thread_elements()[1] = float(as_type<bfloat16_t>(wh[j][q]));
                    metal::simdgroup_multiply_accumulate(acc[i][j], wt, at, acc[i][j]);
                }
            }
        }
    }

    // Transpose back into [token, column]. One barrier for the whole GEMM;
    // the K partials never leave this group and are combined in fixed order.
    threadgroup float partial[KS * plane];
    #pragma clang loop unroll(full)
    for (int i = 0; i < MF; ++i) {
        #pragma clang loop unroll(full)
        for (int j = 0; j < NF; ++j)
            metal::simdgroup_store(acc[i][j], partial + sg*plane + i*8*BN + j*8,
                                   BN, ulong2(0), true);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = thread_index_in_threadgroup; idx < M * BN; idx += KS * 32) {
        float value = partial[idx];
        #pragma clang loop unroll(full)
        for (int s = 1; s < KS; ++s) value += partial[s*plane + idx];
        out[ulong(idx / BN) * N + n0 + idx % BN] = bfloat16_t(value);
    }
"""


@lru_cache(maxsize=1)
def _kernel():
    return mx.fast.metal_kernel(
        name="thin_bf16_nt", input_names=["a", "w"], output_names=["out"],
        source=_SOURCE, header=_HEADER, ensure_row_contiguous=True,
        compile_options={"math_mode": "safe"},
    )


def _mnk(a: mx.array, w: mx.array) -> tuple[int, int, int]:
    if not isinstance(a, mx.array) or a.ndim < 1:
        raise ValueError("activation must be an mx.array of shape [..., K]")
    if not isinstance(w, mx.array) or w.ndim != 2:
        raise ValueError("weight must be an mx.array of shape [N, K]")
    n, k = w.shape
    if a.shape[-1] != k:
        raise ValueError(f"activation K={a.shape[-1]} does not match weight K={k}")
    return prod(a.shape[:-1]), n, k


def thin_bf16_matmul_nt(a: mx.array, w: mx.array) -> mx.array:
    """Return a @ w.T, preserving all leading dimensions; reject ineligible inputs."""
    m, n, k = _mnk(a, w)
    if a.dtype != mx.bfloat16 or w.dtype != mx.bfloat16:
        raise ValueError("both inputs must be bfloat16")
    if not M_MIN <= m <= M_MAX:
        raise ValueError(f"flattened M={m} must be in [{M_MIN}, {M_MAX}]")
    if n <= 0 or n % 8 or k <= 0 or k % 64:
        raise ValueError(f"need positive N divisible by 8 and K divisible by 64, got {(n, k)}")

    # Widen only the two C3 bottlenecks. Down still has 160 independent
    # strips; gate/up has 640. K partials occupy at most 16 KiB per group.
    if (n, k) == (2560, 10240):      # down_proj
        bn, ks, v = 16, 8, 4
    elif (n, k) == (20480, 2560):    # gate_up
        bn, ks, v = 32, 4, 4
    else:                            # retain v1 geometry and K order
        bn, ks, v = (16, 4, 1) if n >= 16384 and n % 16 == 0 else (8, 8, 1)
    threads = 32 * ks
    return _kernel()(
        inputs=[a, w],
        template=[("M", m), ("N", n), ("K", k), ("BN", bn), ("KS", ks), ("V", v)],
        grid=(threads, n // bn, 1), threadgroup=(threads, 1, 1),
        output_shapes=[(*a.shape[:-1], n)], output_dtypes=[mx.bfloat16],
    )[0]


def smart_linear(x: mx.array, w: mx.array) -> mx.array:
    """Use thin GEMM only for supported BF16 shapes; otherwise use stock matmul."""
    m, n, k = _mnk(x, w)
    if (12 <= m <= M_MAX and n > 0 and not n % 8 and k > 0 and not k % 64
            and x.dtype == mx.bfloat16 and w.dtype == mx.bfloat16):
        return thin_bf16_matmul_nt(x, w)
    return x @ w.T
