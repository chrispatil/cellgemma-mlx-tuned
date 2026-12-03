# CellGemma (`google/cellgemma-e4b`) Metal/MLX Kernel-Tuning Report — Apple M3 Max

**Date:** 2026-12-02  
**Hardware:** Apple M3 Max (40-core GPU, Metal 4, 64 GB unified memory, 400 GB/s peak DRAM bandwidth, AC power, Spotlight indexing off, `caffeinate -i`)  
**Baseline:** Stock `mlx-lm==0.32.2` / `mlx==0.32.5` (`gemma4_text`, `bfloat16`), canonical `panobinostat_tahoe` (`4,128` prompt tokens) and `myc_kd_k562` (`4,484` prompt tokens).

---

## Executive Summary

Starting from stock `mlx-lm` BF16 at **`32.08–32.68 tok/s`** (`~73%` of M3 Max's `42.59 tok/s` single-token weight-bandwidth wall), we built and parity-gated a complete staged-hybrid MLX + custom Metal kernel engine in `cellgemma_mlx/` — leaving the downloaded `google/cellgemma-e4b` weights read-only.

| Workload | Stock `mlx-lm` BF16 | **Tuned Lossless BF16** | **+ Opt-in S1 Compact Head** | Wall-Clock Speedup |
|---|---:|---:|---:|---:|
| **Single-stream `B=1` Greedy** (128t) | `32.68 tok/s` | **`60.76 tok/s`** | **`66.89 tok/s`** | **`1.86×`** (`2.05×` S1) |
| **Single-stream `B=1` `T=0.7`** (128t) | `32.08 tok/s` | **`58.24 tok/s`** | — | **`1.82×`** |
| **Workload #1: 10× Repeats `T=0.7`** (`10×1,024 = 10,240` tok incl. 4.1k prefill) | `~336 s` (`30.4 tok/s`) | **`29.89 s` (`342.5 e2e` / `362.7 dec tok/s`)** | **`26.51 s` (`386.2 e2e` / `412.0 dec tok/s`)** | **`11.25×`** (`12.7×` S1) |
| **Workload #1: 16× Repeats `T=0.7`** (`16×1,024 = 16,384` tok incl. 4.1k prefill) | `~538 s` (`30.4 tok/s`) | **`33.17 s` (`494.0 e2e` / `520.0 dec tok/s`)** | **`28.64 s` (`572.0 e2e` / `607.2 dec tok/s`)** | **`16.2×`** (`18.8×` S1) |
| **Workload #2: Distinct-Prompt Screen** (`32×256 = 8,192` tok incl. 32 prefills) | `~311 s` (`26.3 tok/s`) | **`80.71 s` (`101.5 e2e` / `~336 dec tok/s`)** | — | **`3.86×`** (`8–12×` at 1k–2k out) |
| **Peak 42-Layer Decode Step (`B=32`)** | `~242 tok/s` (at `B=16` cliff) | **`624.6 agg tok/s`** (`51.2 ms/step`) | **`685.8 agg tok/s`** (`46.7 ms/step`) | **`19.5×`** (`21.4×` S1) vs `B=1` |

---

## Verified Architecture & Winning Optimizations (All Parity-Gated)

1. **Zero-Draft-Model Exact Lossless `L=2` Sign-Token Speculative Decode (`cellgemma_mlx/sign_speculate.py`)**
   - Empirical logit capture revealed CellGemma strictly alternates `▁+` (`900`) and `▁-` (`753`) with sign-position probability `0.999996–1.000000`, switching to a single-sign tail once one list finishes.
   - A 2-state adaptive predictor verifies 2 tokens (`[gene_tok, pred_sign]`) per single 9.39 GB weight stream with **100.0% accept rate (`2.000 tok/pass`)** on canonical prompts — smashing M3 Max's `42.59 tok/s` single-token BF16 bandwidth ceiling (`32.68 → 60.76 tok/s` greedy, `32.08 → 58.24 tok/s` `T=0.7`) with zero approximation!
2. **Custom Thin BF16 Metal GEMM (`cellgemma_mlx/thin_gemm.py` v2, authored by `gpt-6.2-astra`, reviewed by `claude-opus-5-5`)**
   - Batch Curve (a) exposed a **+44% MLX Steel GEMM cliff at `M=16`** (`B=15: 44.2 ms` → `B=16: 66.1 ms`).
   - v2's zero-barrier register-direct `8×8` FP32 `simdgroup_matrix` kernel (`BN=32` `gate_up`, `BN=16` `down_proj`, 4-BF16 vectorized loads, branch-free M-tail aliasing, `M >= 12` dispatch) eliminates the cliff completely: **`1.58×` at `B=16` (`406.5 tok/s`)**, **`1.57×` at `B=20` (`464.6 tok/s`)**, **`1.56×` at `B=24` (`526.2 tok/s`)**, and **`624.6 agg tok/s` at `B=32`** (`lm_head` hits **`361 GB/s`** — 90% of M3 Max DRAM peak!).
3. **Zero-Copy `L=2` Speculative Attention & In-Place Ring Cache (`cellgemma_mlx/l2_spec_attn.py` + `cellgemma_mlx/fast_l2_runner.py`, authored by `claude-sonnet-5-5`, reviewed by `gpt-6.1-terra`)**
   - Diagnostic isolated a `+10.44 ms/pass` overhead in `[10, 2]` vs `[20, 1]` from `RotatingKVCache._update_concat` (210 MB/step copies) and `L=2` falling back to prefill SDPA.
   - `RingL2Cache` keeps the 2 tentative K/V tokens outside the cache during read-only `l2_causal_gqa_decode` (1 launch for all 35 sliding layers, 2-launch split-KV for the 7 full layers; exact `exclude_both = offset % 512`, `exclude_q1 = (offset+1) % 512`), then commits 1 or 2 tokens in-place after host sampling — **free exact rollback** and **`+10.0%` paired ABAB win** on `B=10 L=2` (`296.8 → 324.5` at 512t; **`342.5 e2e` at 10×1,024**; **`494.0 e2e` at 16×1,024**).
4. **2-Stage Fused Metal Sampler (`cellgemma_mlx/sampler_metal.py`, authored by `claude-sonnet-5-5`, reviewed by `gpt-6.1-terra`)**
   - Reproduces stock `logit_softcap`'s exact 3-step BF16 intermediate rounding (**50,001/50,001 bit-exact**), replaces stock's 282,240-element GPU `mx.sort` with a 2-stage Metal `softcap + top-65 + logZ + mass` reduction + `top_p`-gated per-row tie fallback (`0/20` fallbacks on real `B=10 L=2` logits!) + vectorized inverse-CDF sampling: **`2.42×–3.14×`** faster on `top_p/top_k`, **`10×–19×`** faster on greedy (`0.17–0.22 ms`).
5. **Load-Time Weight Fusion & 24-Layer Prefill (`cellgemma_mlx/fused_model.py`)**
   - Concatenates `gate+up` (42 layers) and `q+k+v` (24 producer layers) in-place (bit-exact `0.0` diff vs stock `B=1` & `B=10`), plus explicit 24-layer PLE-sliced prefill with native `window_size=512` SDPA (`2,498 tok/s`, `+2.6%`).
6. **Workload #2 Fixed-Slot Continuous Batching (`cellgemma_mlx/continuous_batch.py`, `cellgemma_mlx/slot_attn.py`, `cellgemma_mlx/screening_runner.py`)**
   - Watermark `B=1` prefill refill, zero-copy slot recycling, and variable-length per-slot Metal GQA decode (`HD=256` single-launch ring with zero un-rotation; `HD=512` split-KV) — runs 32 mixed-length distinct prompts in `80.71 s` (`101.5 e2e` / `~336 agg decode tok/s`).
7. **Split-Prefix Cascade FlashDecoding (`cellgemma_mlx/cascade_attn.py`)**
   - Zero-copy shared prompt KV across `B=10` lanes (`150/150` kernel tests + 42-layer parity), saving `~630 MB` RAM and matching/edging copied caches (`219.4 vs 215.2 agg tok/s`) for `L=1` multi-repeat runs.

---

## Honest Negative Results (Measured & Reverted)

Keeping a strict keep-or-revert scoreboard prevented three plausible-looking regressions from shipping:
- **F1+F2 Metal micro-fusions (`cellgemma_mlx/micro_fusions.py`, `0.979×`)**: Passed 69/69 Tier-A bit-exact tests, but calling 168 custom `mx.fast.metal_kernel` Python wrappers per step added `-2%` overhead vs MLX's native `mx.fast.rms_norm`/`rope`. Reverted default (`use_micro_fusions=False`).
- **Monolithic `@mx.compile` + `mx.slice_update` (`cellgemma_mlx/compiled_decode.py`, `0.79–0.88×`)**: Traced cleanly once per `(B, S_max)`, but functional `mx.slice_update` copied the full KV buffers every step. Reverted.
- **`thin_gemm` v3 (`cellgemma_mlx/thin_gemm_v3.py`, `0.70–0.86×` vs v2)**: Passed 45/45 parity tests (confirming M3 Max supports native `simdgroup_matrix<bfloat, 8, 8>` + FP32 accum!), but `BK=64` threadgroup staging + per-K barriers stalled the memory pipeline vs v2's zero-barrier register streaming. Reverted.

---

## Secondary Track (Strictly Separated, Validated Opt-In)

- **S1 — Exact 19,887-Token Compact LM Head (`cellgemma_mlx/vocab_subset.py`, `101.8 MB` vs `1,445.1 MB`)**:
  - Includes all 19,881 HGNC genes in `kg_sentences.json` — catching **160 base-vocab genes** (`<262144`: `MET`, `APP`, `TF`, `GAL`, `AR`, `ERG`, `ADA`, `SON`, etc.) alongside the `19,721` added tokens — plus `{1, 106, 753, 900, 236772, 236862}`.
  - **Stage-1 & Stage-2 validation**: **256/256 exact token-for-token match** and **`1.000000` Stage-2 LFC Pearson (`0.0` max diff)** on both `panobinostat_tahoe` and `myc_kd_k562`, lifting `B=1 L=2` to **`66.89 tok/s`**, `10×1,024` to **`386.2 e2e / 412.0 dec tok/s`**, `16×1,024` to **`572.0 e2e / 607.2 dec tok/s`**, and `B=32` decode to **`685.8 agg tok/s`**.
- **S2 — Selective Q8 MLP (`group_size=64`)**:
  - On **10-repeat `T=0.7` consensus**, indistinguishable from BF16's own seed-to-seed variance (`panobinostat`: `lfc_r=0.9941` vs BF16's `0.9911`; `myc_kd`: `lfc_r=0.9951` vs BF16's `0.9952`).
  - Speed: At **`B=1 L=2`**, reaches **`76.39 tok/s`** (`88.34 tok/s` with S1 = `2.70×` stock!). **At `B=10 L=2`, however, our lossless BF16 (`271.4 tok/s`) beats Q8-MLP (`226.9 tok/s`) by `+20%`** — so lossless BF16 is strictly better for multi-repeat screens!

---

## Production Usage (`cellgemma_mlx/runner.py`)

```python
from cellgemma_mlx import TunedCellGemmaRunner

runner = TunedCellGemmaRunner("./weights/cellgemma-e4b")
try:
    # 1. Single-stream interactive (58-61 tok/s lossless BF16; ~67 tok/s with compact_vocab=True)
    text, ids, stats = runner.generate_single(prompt, temperature=0.7, max_new_tokens=2048)

    # 2. Multi-repeat consensus screen (10x1024 in ~30s = 342.5 e2e agg tok/s lossless; ~26.5s with compact_vocab=True)
    texts, res = runner.generate_repeats(prompt, num_repeats=10, temperature=0.7, max_new_tokens=1024)

    # 3. Distinct-prompt virtual screen (B_max=24..32 fixed-slot continuous batching)
    screen_texts, completed, tel = runner.generate_screen(prompts, B_max=24, S_max=8192, max_new_tokens=1024)
finally:
    runner.close()
```

All raw JSON benchmark artifacts live in `benchmarks/results/` (`phase_b_benchmarks.json`, `phase_c3_thin_gemm.json`, `phase_c5_compiled.json`, `phase_d1_benchmarks.json`, `phase_d2_thin_v3.json`, `phase_e1_consensus_s2.json`, `phase_e2_fast_l2.json`, `phase_f_finale.json`, `secondary_s1_s2_validation.json`) alongside `benchmarks/scoreboard.tsv`.
