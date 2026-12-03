"""Portable pure-CPU unit tests for cellgemma_mlx (requires no downloaded model weights)."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest
from mlx_lm.models.cache import RotatingKVCache

from cellgemma_mlx.continuous_batch import (
    ContinuousBatchScheduler,
    FixedSlotKVCache,
    FULL_LAYERS,
    N_KV_LAYERS,
    ScreeningRequest,
    SlotTable,
)
from cellgemma_mlx.gate import (
    BIT_EXACT_THRESHOLDS,
    GateThresholds,
    check_lane_symmetry,
    compare_greedy_tokens,
    compare_logits,
    evaluate_gate,
)
from cellgemma_mlx.prompts import format_gemma4_turn, parse_residual_genes
from cellgemma_mlx.sign_speculate import (
    SIGN_MINUS_SPACE,
    SIGN_PLUS_FIRST,
    SIGN_PLUS_SPACE,
    AdaptiveSignPredictor,
    commit_spec_accept,
    rollback_spec_reject,
)


def test_prompt_formatting_and_gene_parser():
    formatted = format_gemma4_turn("hello")
    assert formatted == "<bos><|turn>user\nhello<turn|>\n<|turn>model\n"
    up, down = parse_residual_genes("+DHRS2 +H1-0 -MDM2 -VIM")
    assert up == ["DHRS2", "H1-0"]
    assert down == ["MDM2", "VIM"]


def test_adaptive_sign_predictor_alternating_and_tail():
    p = AdaptiveSignPredictor()
    assert p.predict_next_sign() is None
    p.observe(SIGN_PLUS_FIRST)
    p.observe(277136)
    assert p.predict_next_sign() == SIGN_MINUS_SPACE
    p.observe(SIGN_MINUS_SPACE)
    p.observe(263701)
    assert p.predict_next_sign() == SIGN_PLUS_SPACE
    # Transition to single-sign tail
    p.observe(SIGN_MINUS_SPACE)
    p.observe(280767)
    assert p.predict_next_sign() == SIGN_MINUS_SPACE


def test_rotating_cache_l2_accept_and_rollback_wrap():
    max_size = 8
    for init_len in (4, 7, 8, 12):
        ref_seq = RotatingKVCache(max_size=max_size, keep=0)
        cand_acc = RotatingKVCache(max_size=max_size, keep=0)
        cand_rej = RotatingKVCache(max_size=max_size, keep=0)
        for t in range(init_len):
            k = mx.full((1, 2, 1, 4), float(t), dtype=mx.float32)
            v = mx.full((1, 2, 1, 4), float(t + 100), dtype=mx.float32)
            ref_seq.update_and_fetch(k, v)
            cand_acc.update_and_fetch(k, v)
            cand_rej.update_and_fetch(k, v)

        k0 = mx.full((1, 2, 1, 4), 500.0, dtype=mx.float32)
        v0 = mx.full((1, 2, 1, 4), 600.0, dtype=mx.float32)
        k1 = mx.full((1, 2, 1, 4), 501.0, dtype=mx.float32)
        v1 = mx.full((1, 2, 1, 4), 601.0, dtype=mx.float32)
        k01 = mx.concatenate([k0, k1], axis=2)
        v01 = mx.concatenate([v0, v1], axis=2)

        ref_1 = RotatingKVCache(max_size=max_size, keep=0)
        ref_1.keys, ref_1.values, ref_1.offset, ref_1._idx = ref_seq.keys, ref_seq.values, ref_seq.offset, ref_seq._idx
        ref_1.update_and_fetch(k0, v0)
        ref_1_k = np.array(ref_1._temporal_order(ref_1.keys))

        ref_2 = RotatingKVCache(max_size=max_size, keep=0)
        ref_2.keys, ref_2.values, ref_2.offset, ref_2._idx = ref_seq.keys, ref_seq.values, ref_seq.offset, ref_seq._idx
        ref_2.update_and_fetch(k0, v0)
        ref_2.update_and_fetch(k1, v1)
        ref_2_k = np.array(ref_2._temporal_order(ref_2.keys))

        cand_acc.update_and_fetch(k01, v01)
        commit_spec_accept([cand_acc])
        assert cand_acc.offset == ref_2.offset
        assert np.array_equal(np.array(cand_acc._temporal_order(cand_acc.keys)), ref_2_k)

        cand_rej.update_and_fetch(k01, v01)
        rollback_spec_reject([cand_rej])
        assert cand_rej.offset == ref_1.offset
        assert np.array_equal(np.array(cand_rej._temporal_order(cand_rej.keys)), ref_1_k)


def test_fixed_slot_kv_mlx_cpu_matches_numpy_across_ring_wrap():
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        B_max, S_max, W, Hkv, Df, Ds = 4, 32, 8, 2, 4, 4
        st_np, st_mx = SlotTable(B_max=B_max, window_size=W), SlotTable(B_max=B_max, window_size=W)
        kv_np = FixedSlotKVCache(st_np, S_max=S_max, backend="numpy", dtype=np.float32, n_kv_heads=Hkv, full_head_dim=Df, sliding_head_dim=Ds)
        kv_mx = FixedSlotKVCache(st_mx, S_max=S_max, backend="mlx", dtype=mx.float32, n_kv_heads=Hkv, full_head_dim=Df, sliding_head_dim=Ds)
        rng = np.random.default_rng(7)
        for slot_id, plen in ((0, 6), (2, 11)):
            req = ScreeningRequest(request_id=slot_id, prompt_ids=list(range(plen + 1)), max_tokens=5, seed=slot_id)
            st_np.admit(slot_id, req, kv_np.make_rng(slot_id))
            st_mx.admit(slot_id, req, kv_mx.make_rng(slot_id))
            ks = [rng.standard_normal((1, Hkv, plen if l in FULL_LAYERS else min(plen, W), Df if l in FULL_LAYERS else Ds)).astype(np.float32) for l in range(N_KV_LAYERS)]
            vs = [rng.standard_normal((1, Hkv, plen if l in FULL_LAYERS else min(plen, W), Df if l in FULL_LAYERS else Ds)).astype(np.float32) for l in range(N_KV_LAYERS)]
            kv_np.insert_prefilled_slot(slot_id, ks, vs, plen)
            kv_mx.insert_prefilled_slot(slot_id, [mx.array(a) for a in ks], [mx.array(a) for a in vs], plen)

        for _ in range(4):
            mask = st_np.active_mask
            for l in range(N_KV_LAYERS):
                d = Df if l in FULL_LAYERS else Ds
                k_step = rng.standard_normal((B_max, Hkv, 1, d)).astype(np.float32)
                v_step = rng.standard_normal((B_max, Hkv, 1, d)).astype(np.float32)
                kv_np.write_decode_layer(l, mask, k_step, v_step)
                kv_mx.write_decode_layer(l, mask, mx.array(k_step), mx.array(v_step))
            kv_np.advance_decode_step(mask)
            kv_mx.advance_decode_step(mask)

        mx.eval(kv_mx.keys + kv_mx.values)
        for l in range(N_KV_LAYERS):
            assert np.array_equal(np.array(kv_mx.keys[l]), kv_np.keys[l])
            assert np.array_equal(np.array(kv_mx.values[l]), kv_np.values[l])
    finally:
        mx.set_default_device(prev_dev)


def test_parity_gate_bug_discriminators():
    rng = np.random.default_rng(1)
    ref = rng.normal(-5.0, 4.0, size=(8, 512)).astype(np.float32)
    for i in range(8):
        ref[i, 10 + i] = 22.0
        ref[i, 20 + i] = 20.5

    m_exact = compare_logits(ref, ref.copy())
    ok, _ = evaluate_gate(m_exact, BIT_EXACT_THRESHOLDS)
    assert ok and m_exact.bit_exact

    # High-margin top-1 flip fails gate
    bad = ref.copy()
    bad[2, 12] = 20.4
    bad[2, 22] = 22.1
    m_bad = compare_logits(ref, bad)
    ok_b, fails_b = evaluate_gate(m_bad, GateThresholds())
    assert not ok_b and m_bad.high_margin_top1_flips == 1

    # Lane symmetry catches single-lane perturbation
    batch = np.repeat(ref[0:1], 10, axis=0)
    assert check_lane_symmetry(batch)[0] is True
    batch[4, 0] += 1e-4
    assert check_lane_symmetry(batch)[0] is False
    assert compare_greedy_tokens([1, 2, 3], [1, 2, 3])["exact_match"] is True
