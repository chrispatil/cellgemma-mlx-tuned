"""Stock-compatible sampling primitives for Gemma 4.

The hot paths read the raw ``[B, V]`` logits once and apply Gemma's BF16
softcap (three BF16 roundings, matching ``gemma4_text.logit_softcap``) in
registers; softcapped logits are never written to DRAM.  Each kernel is a
two-stage reduction: stage 1 runs ``NB`` threadgroups per row and writes tiny
partials, stage 2 runs one threadgroup per row and merges them.  All ordering
is (value descending, token ID ascending), so results are deterministic and
tie-break to the lowest ID like ``mx.argmax``.
"""

import mlx.core as mx

_SENT = "0xFFFFFFFFu"
_MAX_BLK = 4608   # threadgroup floats per stage-1 block (18 KiB)
_T1 = 256         # stage-1 threads per threadgroup (8 simdgroups)

_HEADER = """
template <bool BF, typename T>
inline float softcap_f(T xv, float c) {
    if (BF) {
        bfloat16_t q = bfloat16_t(float(xv) / c);
        bfloat16_t t = bfloat16_t(metal::precise::tanh(float(q)));
        return float(bfloat16_t(float(t) * c));
    }
    return metal::precise::tanh(float(xv) / c) * c;
}
// (value desc, index asc) total order
inline bool better(float av, uint ai, float bv, uint bi) {
    return av > bv || (av == bv && ai < bi);
}
"""

_softcap_kernel = mx.fast.metal_kernel(
    name="gemma4_softcap_bf16", input_names=["x", "cap"], output_names=["out"],
    source="""
    uint i = thread_position_in_grid.x;
    float c = cap;
    bfloat16_t q = bfloat16_t(float(x[i]) / c);
    bfloat16_t t = bfloat16_t(metal::precise::tanh(float(q)));
    out[i] = bfloat16_t(float(t) * c);
    """,
)

# Shared (value, index) reduction across a threadgroup. `red_v/red_i` are
# double-buffered by `par` so one barrier per round suffices.
_GROUP_ARGMAX = """
        float mv = simd_max(bv);
        uint cand = (bv == mv) ? bi : SENT;
        uint mi = simd_min(cand);
        if (lane == 0) { red_v[par][sg] = mv; red_i[par][sg] = mi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float gv = red_v[par][0]; uint gi = red_i[par][0];
        for (uint s = 1; s < NSG; ++s) {
            float v2 = red_v[par][s]; uint i2 = red_i[par][s];
            if (better(v2, i2, gv, gi)) { gv = v2; gi = i2; }
        }
"""

_greedy1 = mx.fast.metal_kernel(
    name="gemma4_greedy_stage1", input_names=["x", "cap"],
    output_names=["pv", "pi"], header=_HEADER,
    source="""
    const uint SENT = %s;
    const uint NSG = %d;
    uint tid = thread_position_in_threadgroup.x;
    uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    uint gid = threadgroup_position_in_grid.x;
    uint row = gid / NB, blk = gid %% NB;
    uint start = blk * BLK;
    uint n = start >= V ? 0 : min((uint)BLK, (uint)V - start);
    size_t xb = (size_t)row * V + start;
    float c = cap;
    float bv = -INFINITY; uint bi = SENT;
    for (uint i = tid; i < n; i += %d) {
        float s = softcap_f<BF>(x[xb + i], c);
        if (better(s, start + i, bv, bi)) { bv = s; bi = start + i; }
    }
    threadgroup float red_v[2][NSG]; threadgroup uint red_i[2][NSG];
    const uint par = 0;
    %s
    if (tid == 0) { pv[gid] = gv; pi[gid] = (int)gi; }
    """ % (_SENT, _T1 // 32, _T1, _GROUP_ARGMAX),
)

# Merge NB partial (value, index) pairs per row; NB threads, one per partial.
_greedy2 = mx.fast.metal_kernel(
    name="gemma4_greedy_stage2", input_names=["pv", "pi"],
    output_names=["out"], header=_HEADER,
    source="""
    const uint SENT = %s;
    const uint NSG = NB / 32;
    uint tid = thread_position_in_threadgroup.x;
    uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    uint row = threadgroup_position_in_grid.x;
    float bv = pv[row * NB + tid]; uint bi = (uint)pi[row * NB + tid];
    threadgroup float red_v[2][NSG]; threadgroup uint red_i[2][NSG];
    const uint par = 0;
    %s
    if (tid == 0) out[row] = (int)gi;
    """ % (_SENT, _GROUP_ARGMAX),
)

_topk1 = mx.fast.metal_kernel(
    name="gemma4_softcap_topk_stage1", input_names=["x", "cap"],
    output_names=["pv", "pi", "pm", "pl"], header=_HEADER,
    source="""
    const uint SENT = %s;
    const uint NSG = %d;
    uint tid = thread_position_in_threadgroup.x;
    uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    uint gid = threadgroup_position_in_grid.x;
    uint row = gid / NB, blk = gid %% NB;
    uint start = blk * BLK;
    uint n = start >= V ? 0 : min((uint)BLK, (uint)V - start);
    size_t xb = (size_t)row * V + start;
    float c = cap;
    threadgroup float sv[BLK];
    threadgroup float red_v[2][NSG]; threadgroup uint red_i[2][NSG];
    threadgroup float red_m[NSG], red_l[NSG];

    float lm = -INFINITY;
    for (uint i = tid; i < n; i += %d) {
        float s = softcap_f<BF>(x[xb + i], c);
        sv[i] = s; lm = max(lm, s);
    }
    lm = simd_max(lm);
    if (lane == 0) red_m[sg] = lm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m = red_m[0];
    for (uint s = 1; s < NSG; ++s) m = max(m, red_m[s]);
    float ls = 0.0f;
    for (uint i = tid; i < n; i += %d) ls += metal::exp(sv[i] - m);
    ls = simd_sum(ls);
    if (lane == 0) red_l[sg] = ls;
    // red_l is read after the first round's barrier below.

    float bv = -INFINITY; uint bi = SENT;
    for (uint i = tid; i < n; i += %d)
        if (better(sv[i], start + i, bv, bi)) { bv = sv[i]; bi = start + i; }
    for (uint r = 0; r < K1; ++r) {
        const uint par = r & 1;
        %s
        if (tid == 0) { pv[gid * K1 + r] = gv; pi[gid * K1 + r] = (int)gi; }
        if (gi != SENT && bi == gi) {
            // Owner of the winner rescans for its next-best element.
            bv = -INFINITY; bi = SENT;
            for (uint i = tid; i < n; i += %d) {
                float v2 = sv[i]; uint i2 = start + i;
                if (better(gv, gi, v2, i2) && better(v2, i2, bv, bi)) { bv = v2; bi = i2; }
            }
        }
    }
    if (tid == 0) {
        float sum = 0.0f;
        for (uint s = 0; s < NSG; ++s) sum += red_l[s];
        pm[gid] = m; pl[gid] = sum;
    }
    """ % (_SENT, _T1 // 32, _T1, _T1, _T1, _GROUP_ARGMAX, _T1),
)

# k-way merge of the NB sorted per-block lists, one thread per block.
_topk2 = mx.fast.metal_kernel(
    name="gemma4_softcap_topk_stage2",
    input_names=["pv", "pi", "pm", "pl"],
    output_names=["tv", "ti", "z"], header=_HEADER,
    source="""
    const uint SENT = %s;
    const uint NSG = NB / 32;
    uint tid = thread_position_in_threadgroup.x;
    uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    uint row = threadgroup_position_in_grid.x;
    const uint mb = (row * NB + tid) * K1;
    uint ptr = 0;
    float bv = pv[mb]; uint bi = (uint)pi[mb];
    threadgroup float red_v[2][NSG]; threadgroup uint red_i[2][NSG];
    for (uint r = 0; r < K1; ++r) {
        const uint par = r & 1;
        %s
        if (tid == 0) { tv[row * K1 + r] = gv; ti[row * K1 + r] = (int)gi; }
        if (gi != SENT && bi == gi) {
            ++ptr;
            if (ptr < K1) { bv = pv[mb + ptr]; bi = (uint)pi[mb + ptr]; }
            else { bv = -INFINITY; bi = SENT; }
        }
    }
    if (tid == 0) {
        float M = -INFINITY;
        for (uint b = 0; b < NB; ++b) M = max(M, pm[row * NB + b]);
        float L = 0.0f;
        for (uint b = 0; b < NB; ++b)
            L += pl[row * NB + b] * metal::exp(pm[row * NB + b] - M);
        z[row] = M + metal::log(L);
    }
    """ % (_SENT, _GROUP_ARGMAX),
)

# sum_v exp(float(bf16(s - z))) per block; s and the difference never hit DRAM.
_mass1 = mx.fast.metal_kernel(
    name="gemma4_softcap_mass", input_names=["x", "zb", "cap"],
    output_names=["part"], header=_HEADER,
    source="""
    const uint NSG = %d;
    uint tid = thread_position_in_threadgroup.x;
    uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    uint gid = threadgroup_position_in_grid.x;
    uint row = gid / NB, blk = gid %% NB;
    uint start = blk * BLK;
    uint n = start >= V ? 0 : min((uint)BLK, (uint)V - start);
    size_t xb = (size_t)row * V + start;
    float c = cap;
    float zr = float(zb[row]);
    float acc = 0.0f;
    for (uint i = tid; i < n; i += %d) {
        bfloat16_t s = bfloat16_t(softcap_f<true>(x[xb + i], c));
        acc += metal::exp(float(bfloat16_t(float(s) - zr)));
    }
    acc = simd_sum(acc);
    threadgroup float red[NSG];
    if (lane == 0) red[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float t = 0.0f;
        for (uint s = 0; s < NSG; ++s) t += red[s];
        part[gid] = t;
    }
    """ % (_T1 // 32, _T1),
)


def _stock_softcap(x, softcap=30.0):
    if x.dtype != mx.bfloat16:
        return mx.tanh(x / softcap) * softcap
    return _softcap_kernel(
        inputs=[x, mx.array(softcap, dtype=mx.float32)],
        grid=(x.size, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[x.shape], output_dtypes=[mx.bfloat16],
    )[0]


_MAX_NB = 1024    # Metal threadgroup size limit for stage 2
_MAX_K = 256      # bound intermediate B*NB*(k+1) allocation


def _layout(v):
    """Blocks per row (multiple of 32, at most 1024) and elements per block."""
    if v < 1:
        raise ValueError(f"vocabulary size must be >= 1, got {v}")
    blocks = -(-v // _MAX_BLK)
    nb = max(64, -(-blocks // 32) * 32)
    if nb > _MAX_NB:
        raise ValueError(f"vocabulary size {v} requires NB={nb} > {_MAX_NB} threads per threadgroup")
    return nb, -(-v // nb)


def _check(raw_logits):
    if raw_logits.ndim != 2 or raw_logits.shape[0] < 1 or raw_logits.shape[1] < 1:
        raise ValueError(f"expected non-empty [batch, vocabulary], got {raw_logits.shape}")
    if raw_logits.dtype not in (mx.bfloat16, mx.float32):
        raise ValueError("raw logits must be bfloat16 or float32")
    return raw_logits.dtype == mx.bfloat16


def _cap(softcap):
    import math
    if not (math.isfinite(softcap) and softcap > 0.0):
        raise ValueError(f"softcap must be finite and > 0, got {softcap}")
    return mx.array(softcap, dtype=mx.float32)


def fused_greedy_argmax(raw_logits, softcap=30.0):
    """Stock greedy choice, including ties introduced by BF16 softcap."""
    bf = _check(raw_logits)
    b, v = raw_logits.shape
    nb, blk = _layout(v)
    pv, pi = _greedy1(
        inputs=[raw_logits, _cap(softcap)], grid=(b * nb * _T1, 1, 1),
        threadgroup=(_T1, 1, 1), output_shapes=[(b * nb,), (b * nb,)],
        output_dtypes=[mx.float32, mx.int32],
        template=[("V", v), ("NB", nb), ("BLK", blk), ("BF", bf)])
    return _greedy2(
        inputs=[pv, pi], grid=(b * nb, 1, 1), threadgroup=(nb, 1, 1),
        output_shapes=[(b,)], output_dtypes=[mx.int32],
        template=[("NB", nb)])[0]


def fused_softcap_topk_logz(raw_logits, softcap=30.0, k=64, *, exact_stock_bf16=True):
    """Return sorted top k+1 values and IDs and full-vocabulary log-normalizer.

    One read of ``raw_logits``: softcap in registers, per-block top k+1 and
    FP32 online logsumexp, then a merge. Order is value descending, lowest ID
    first among ties. ``logz`` is BF16 when ``exact_stock_bf16`` (as stock
    ``mx.logsumexp`` of BF16 logits) and FP32 otherwise. Values are FP32.
    """
    bf = _check(raw_logits)
    b, v = raw_logits.shape
    if not 0 < k < v or k > _MAX_K:
        raise ValueError(f"expected 0 < k < min(vocabulary={v}, {_MAX_K + 1}), got k={k}")
    k1 = k + 1
    nb, blk = _layout(v)
    pv, pi, pm, pl = _topk1(
        inputs=[raw_logits, _cap(softcap)], grid=(b * nb * _T1, 1, 1),
        threadgroup=(_T1, 1, 1),
        output_shapes=[(b * nb * k1,), (b * nb * k1,), (b * nb,), (b * nb,)],
        output_dtypes=[mx.float32, mx.int32, mx.float32, mx.float32],
        template=[("V", v), ("NB", nb), ("BLK", blk), ("K1", k1), ("BF", bf)])
    tv, ti, z = _topk2(
        inputs=[pv, pi, pm, pl], grid=(b * nb, 1, 1), threadgroup=(nb, 1, 1),
        output_shapes=[(b, k1), (b, k1), (b,)],
        output_dtypes=[mx.float32, mx.int32, mx.float32],
        template=[("NB", nb), ("K1", k1)])
    if exact_stock_bf16:
        z = z.astype(mx.bfloat16)
    return tv, ti, z


def fused_softcap_mass(raw_logits, logz_bf16, softcap=30.0):
    """``sum(exp(float(bf16(s - logz))))`` per row, shape ``[B, 1]`` FP32."""
    if not _check(raw_logits):
        raise ValueError("stock BF16 mass needs bfloat16 logits")
    b, v = raw_logits.shape
    if logz_bf16.shape != (b,):
        raise ValueError(f"logz_bf16 must have shape {(b,)}, got {logz_bf16.shape}")
    nb, blk = _layout(v)
    part = _mass1(
        inputs=[raw_logits, logz_bf16.astype(mx.bfloat16), _cap(softcap)],
        grid=(b * nb * _T1, 1, 1), threadgroup=(_T1, 1, 1),
        output_shapes=[(b, nb)], output_dtypes=[mx.float32],
        template=[("V", v), ("NB", nb), ("BLK", blk)])[0]
    return mx.sum(part, axis=-1, keepdims=True)


def _stock_sparse(s, temp, top_p, top_k):
    from mlx_lm.sample_utils import apply_top_p, apply_top_k
    lp = s - mx.logsumexp(s, axis=-1, keepdims=True)
    if 0 < top_p < 1:
        lp = apply_top_p(lp, top_p)
    lp = apply_top_k(lp, top_k)
    ix = mx.argpartition(-lp, kth=top_k - 1, axis=-1)[:, :top_k]
    selected = mx.take_along_axis(lp, ix, axis=-1)
    return ix.astype(mx.int32), selected


def _filtered_logits(raw_logits, *, temp=0.7, top_p=0.95, top_k=64,
                     softcap=30.0, exact_stock_bf16=True):
    """Return sparse token IDs and pre-temperature log-probabilities.

    Stock filtering (materializing softcapped logits) is used only for
    ambiguous boundaries, including BF16 ties at rank k or the nucleus edge.
    The close-boundary margin is heuristic, not a proof of bit-exact parity:
    the stock cumulative sum and this reduction can round differently.
    """
    if temp <= 0:
        raise ValueError("temp must be positive")
    exact = exact_stock_bf16 and raw_logits.dtype == mx.bfloat16
    vals, ids, z = fused_softcap_topk_logz(raw_logits, softcap, top_k,
                                           exact_stock_bf16=exact)
    if exact:
        lp = vals.astype(mx.bfloat16) - z[:, None]
        total = fused_softcap_mass(raw_logits, z, softcap)
    else:
        lp = vals - z[:, None]
        total = mx.ones((raw_logits.shape[0], 1), dtype=mx.float32)
    lp_k = lp[:, :top_k]
    ids_k = ids[:, :top_k]
    rank_k_tie = lp[:, top_k - 1] == lp[:, top_k]

    if 0 < top_p < 1:
        prob = mx.exp(lp_k.astype(mx.float32))
        before = mx.cumsum(prob, axis=-1, inclusive=False)
        cutoff = top_p * total
        # Rank-k tie ONLY matters if rank k-1 actually survives apply_top_p!
        rank_k_matters = rank_k_tie & (before[:, top_k - 1] < cutoff[:, 0] + 2e-5 * total[:, 0])
        close = mx.any(mx.abs(before - cutoff) < 2e-5 * total, axis=-1)
        ties = mx.any(
            (lp_k[:, 1:] == lp_k[:, :-1]) & ((before[:, 1:] >= cutoff) != (before[:, :-1] >= cutoff)),
            axis=-1,
        )
        bad_row = rank_k_matters | close | ties
        lp_k = mx.where(before < cutoff, lp_k, -mx.inf)
    else:
        bad_row = rank_k_tie

    # Single host check; if only a subset of rows need fallback, run stock only on those rows
    if bool(mx.any(bad_row).item()):
        bad_mask = bad_row.tolist()
        if all(bad_mask):
            return _stock_sparse(_stock_softcap(raw_logits, softcap), temp, top_p, top_k)
        bad_idx = mx.array([i for i, flag in enumerate(bad_mask) if flag], dtype=mx.int32)
        fb_ids, fb_lp = _stock_sparse(_stock_softcap(raw_logits[bad_idx], softcap), temp, top_p, top_k)
        ids_k = mx.array(ids_k)
        lp_k = mx.array(lp_k)
        ids_k[bad_idx] = fb_ids
        lp_k[bad_idx] = fb_lp
    return ids_k, lp_k


def exact_filtered_probs(raw_logits, *, temp=0.7, top_p=0.95, top_k=64,
                         softcap=30.0, exact_stock_bf16=True):
    ids, logits = _filtered_logits(raw_logits, temp=temp, top_p=top_p,
                                    top_k=top_k, softcap=softcap,
                                    exact_stock_bf16=exact_stock_bf16)
    dense = mx.full(raw_logits.shape, -mx.inf, dtype=logits.dtype)
    dense = mx.put_along_axis(dense, ids, logits, axis=-1)
    probs = mx.softmax(dense * (1.0 / temp), axis=-1)
    return ids, mx.take_along_axis(probs, ids, axis=-1)


def sample_exact_top_p_top_k(raw_logits, *, temp=0.7, top_p=0.95, top_k=64,
                              softcap=30.0, fallback_on_rank_k_tie=True,
                              exact_stock_bf16=True):
    if temp == 0:
        return None, fused_greedy_argmax(raw_logits, softcap)
    if not fallback_on_rank_k_tie:
        raise ValueError("disabling stock tie fallback is not supported")
    ids, logits = _filtered_logits(raw_logits, temp=temp, top_p=top_p,
                                    top_k=top_k, softcap=softcap,
                                    exact_stock_bf16=exact_stock_bf16)
    scaled = logits * (1.0 / temp)
    choice = mx.random.categorical(scaled)
    return mx.softmax(scaled, axis=-1), mx.take_along_axis(ids, choice[:, None], axis=-1)[:, 0]
