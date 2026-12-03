# cellgemma-mlx-tuned

Faster, correctness-gated local inference for Google DeepMind's [CellGemma](https://huggingface.co/google/cellgemma-e4b) (`google/cellgemma-e4b`) on Apple Silicon, built on Apple's [MLX](https://github.com/ml-explore/mlx) (`mlx==0.32.5`, `mlx-lm==0.32.2`).

> **Prefer a standalone printable report?** Read the [Practical Guide for Biologists (PDF)](docs/BIOLOGIST_GUIDE.pdf) ([Markdown](docs/BIOLOGIST_GUIDE.md)) or the [Technical Kernel-Tuning Report (PDF)](docs/TECHNICAL_REPORT.pdf) ([Markdown](docs/TECHNICAL_REPORT.md)). Raw benchmark records live in [`benchmarks/scoreboard.tsv`](benchmarks/scoreboard.tsv) and [`benchmarks/results/`](benchmarks/results/).

I am a biologist, not a GPU programmer. When Google DeepMind released CellGemma, I wanted to run real perturbation screens locally on my MacBook Pro (Apple M3 Max, 64 GB unified memory). Many biologists and biotech teams have a straightforward reason to run CellGemma on their own hardware rather than a hosted cloud service: unpublished experimental profiles, proprietary compound structures, and target pathways in which a company has not disclosed an interest should not leave the lab's own machine. If you plan to use a local copy of CellGemma extensively for real screening, making it as fast as possible on local hardware matters immediately. Out of the box, `mlx-lm` runs CellGemma cleanly in full `bfloat16` precision at about **32 tokens per second** (~16 predicted genes per second), which means a single 10-replicate consensus run of 1,024 tokens takes about **5.6 minutes**, and a 100-compound consensus screen would run overnight (~9.3 hours).

With a team of frontier AI models writing and cross-reviewing custom Metal kernels (small programs the GPU runs many copies of at once) and scheduling code under a strict correctness gate, I brought that same **10-replicate, 1,024-token run down to 29.9 seconds (`11.25×` faster) in 100% lossless `bfloat16`** — and **26.5 seconds (`12.7×` faster)** with an opt-in gene-only output head that matched stock CellGemma on 256/256 tokens and `r = 1.000000` Stage-2 log-fold change. Even a single interactive query nearly doubles in speed (**58–61 tok/s** lossless; **66.9 tok/s** with the gene-only head).

*I directed the goals, biological workflows, and verification bar; frontier AI models designed, wrote, and cross-reviewed the Metal kernels and Python code (see [`CREDITS.md`](CREDITS.md) for the model-by-model list).*

---

## Results at a Glance

All speed numbers below were measured on an **Apple M3 Max (40-core GPU, 64 GB unified memory, 400 GB/s memory bandwidth)** on AC power with Spotlight indexing disabled and `caffeinate -i`, using `mlx==0.32.5` and `mlx-lm==0.32.2` on Google's public Panobinostat (Tahoe, 4,128 input tokens) and *MYC* knockdown (K562, 4,484 input tokens) prompts. Multi-batch screen totals marked *projected* scale linearly from the directly measured batch runs.

| Workflow | Stock `mlx-lm` (`bfloat16`) | Tuned Lossless `bfloat16` | + Opt-in Gene-Only Head (`compact_vocab=True`) | Wall-Clock Speedup |
|---|---:|---:|---:|---:|
| **Single interactive query (`B=1`, greedy, 128 tok)** | `32.68 tok/s` | **`60.76 tok/s`** | **`66.89 tok/s`** | **`1.86×`** (`2.05×` compact) |
| **Single interactive query (`B=1`, `T=0.7`, 128 tok)** | `32.08 tok/s` | **`58.24 tok/s`** | — | **`1.82×`** |
| **10× repeats (`T=0.7`, 1,024 tok ≈ 512 genes/rep, incl. prefill)** | `~5.6 min` (`336 s`) | **`29.9 sec`** (`342.5 e2e` / `362.7 dec tok/s`) | **`26.5 sec`** (`386.2 e2e` / `412.0 dec tok/s`) | **`11.25×`** (`12.7×` compact) |
| **16× repeats (`T=0.7`, 1,024 tok ≈ 512 genes/rep, incl. prefill)** | `~9.0 min` (`538 s`) | **`33.2 sec`** (`494.0 e2e` / `520.0 dec tok/s`) | **`28.6 sec`** (`572.0 e2e` / `607.2 dec tok/s`) | **`16.2×`** (`18.8×` compact) |
| **100-compound consensus screen (100 × 10 rep, 1,024 tok)** | `~9.3 hours` | **`~50 min`** *(projected)* | **`~44 min`** *(projected)* | **`11.25×`** (`12.7×` compact) |
| **Distinct-prompt screen (`32 × 256` tok incl. 32 prefills, `T=0.7`)** | `~5.2 min` (`311 s`) | **`80.7 sec`** (`101.5 e2e` / `~336 dec tok/s`) | — | **`3.86×`** (`~7–12×` at 1k–2k tok) |
| **Peak 42-layer decode (`B=32`, generation phase only)** | `~242 tok/s` *(at `B=16` cliff)* | **`624.6 agg tok/s`** (`51.2 ms/step`) | **`685.8 agg tok/s`** (`46.7 ms/step`) | **`19.5×`** (`21.4×` compact) vs `B=1` |

### Limits and Caveats (Read Before Using)

- **Apple Silicon M3 Max only (measured):** All custom Metal kernels and tile choices were tuned and measured on an M3 Max (64 GB, Metal 4). They should run on other Apple Silicon Macs with `mlx==0.32.5`, but speeds on M1/M2/M4/M5 chips are **unmeasured**.
- **Pinned to `mlx==0.32.5` and `mlx-lm==0.32.2`:** Our `thin_gemm` threshold (`M >= 12`) targets a specific `M=16` kernel cliff in `mlx==0.32.5`, and our wrapper relies on `mlx-lm==0.32.2`'s `gemma4_text` layout. Newer MLX releases may close parts of that gap upstream.
- **No weights included:** You must download `google/cellgemma-e4b` (~15.6 GB) from Hugging Face yourself.
- **Biological generalization is unchanged:** This repo speeds up Stage 1 inference and verifies mathematical parity against stock CellGemma. It does not change CellGemma's biological accuracy or transferability to new cell types or assays.

---

## Why Stock CellGemma Is Slow

CellGemma runs in two stages: **Stage 1** is a 42-layer Gemma 4 language model (8.5B total / 4.7B active parameters) that emits ranked residual differentially expressed genes (`+GENE` / `-GENE`), and **Stage 2** (`ExpressionDecoder`) is a 12 KB neural network that maps those rankings into continuous expression and log-fold change (LFC). Stage 2 takes under 1 millisecond on CPU; **>99.9% of runtime is Stage 1**.

Stage 1 has two phases:
1. **Prefill (reading the prompt):** A typical prompt is 4,100–4,500 tokens (the top 1,000 expressed baseline genes plus the top 1,000 mean-shift baseline genes and perturbation description). The GPU processes those tokens in parallel in **~1.7 seconds**.
2. **Decode (writing the gene list):** Each predicted gene is **two tokens** — a sign (`+` or `-`) and a gene symbol. For every single output token, the GPU must stream **9.39 GB of model weights** from memory through all 42 layers. On a 400 GB/s M3 Max, physics caps single-token streaming at `400 / 9.39 = 42.59 tok/s`, and stock `mlx-lm` already reaches `~32 tok/s` (~75% of that ceiling).

Because single-token decode is starved for memory bandwidth while the GPU's math units sit mostly idle, a rewrite in C++ would buy at most ~15–20%. The real 2× to 18× gains come from **getting many predicted genes out of every single pass of the weights**.

<details>
<summary>Exact per-token weight-bandwidth breakdown and Gemma 4 E4B architecture map</summary>

Verified directly from `google/cellgemma-e4b`'s `config.json` and 665 `bfloat16` safetensors headers (15.461 GB total on disk):

- **Layers:** 42 total — 35 sliding-window attention (`window=512`, `head_dim=256`, GQA 8:2) and 7 full attention (layers `5, 11, 17, 23, 29, 35, 41`, `head_dim=512`, proportional RoPE `partial_rotary_factor=0.25`, `theta=1e6`).
- **KV-shared layers:** 18 layers (`24..41`) have no `k_proj`/`v_proj` of their own and reuse K/V from layers `22` (sliding) and `23` (full). During chunked prefill, MLX's lazy evaluation already skips layers `24..41` on prompt positions `0..N-2`.
- **Per-Layer Embeddings (PLE):** `embed_tokens_per_layer.weight` (`[282240, 10752]`, 6.069 GB) is indexed 1 row (21.5 KB) per token and does not stream during decode.

| Component | Active BF16 bytes / step | Share of streamed weights |
|---|---:|---:|
| MLP `gate_proj` + `up_proj` (42 layers) | `4.4040 GB` | `46.9%` |
| MLP `down_proj` (42 layers) | `2.2020 GB` | `23.4%` |
| Tied LM head `[282240, 2560]` | `1.4451 GB` | `15.4%` |
| Attention `q_proj` + `o_proj` (42 layers) | `1.0276 GB` | `11.0%` |
| Attention `k_proj` + `v_proj` (24 producer layers) | `0.1468 GB` | `1.6%` |
| PLE gate + projections + norms | `0.1663 GB` | `1.8%` |
| **Total streamed weights per step** | **`9.3918 GB`** | **`100.0%`** |

</details>

---

## What Worked (Organized by Idea)

### 1. Lossless Sign-Alternation Lookahead (`1.82×–1.86×` on a Single Query)

Inspecting CellGemma's real outputs revealed a remarkable pattern: **CellGemma strictly alternates `+GENE` and `-GENE`** (rank-1 up, rank-1 down, rank-2 up, rank-2 down) with **99.9996%–100.0% certainty** at the sign position until one direction runs out, then emits a clean run of the remaining sign.

That means half of all tokens CellGemma generates are almost completely predictable without any separate draft model. Instead of streaming 9.39 GB of weights once for a gene and *again* for its sign, our engine (`cellgemma_mlx/sign_speculate.py`) sends `[last_gene, predicted_sign]` together in one pass and verifies the sign against the full model's exact probabilities. On full prompts, the prediction hits **100.0% of the time (`2.000 tokens per forward pass`)**, pushing single-query lossless speed from **32.7 → 60.8 tok/s** (greedy) and **32.1 → 58.2 tok/s** (`T=0.7`) — well past the 42.6 tok/s single-token hardware wall. Whenever the sign switches or generation ends, it rolls back cleanly with zero approximation.

<details>
<summary>How lossless L=2 sign speculation and ring-buffer rollback work</summary>

- **Zero-cost 2-state predictor (`AdaptiveSignPredictor`):** Tracks the last two sign tokens (`▁+` id `900`, `▁-` id `753`, `+` id `236862`, `-` id `236772`). In alternating mode it predicts the opposite sign; once two consecutive signs match (single-sign tail), it predicts the same sign.
- **Mathematical exactness:** Because the draft is deterministic (`q = delta(s*)`), drawing `tok0` from position 0's exact full-vocabulary target distribution `p0` and accepting position 1 (`tok1 ~ p1`) only when `tok0 == s*` reproduces the exact sequential target distribution for both greedy (`T=0.0`) and stochastic (`T=0.7, top_p=0.95, top_k=64`) sampling.
- **Measured acceptance:** `31/31 (100.0%, 2.000 tok/pass)` on 4,128-token `panobinostat_tahoe` and 728-token `pano_window_700`; `30/31 (96.8%, 1.939 tok/pass)` on the single-sign tail case `pano_short_256`.
- **Safe `RotatingKVCache` rollback:** Stock `RotatingKVCache.trim(1)` corrupts window order after `_update_concat(L=2)` because `keys.shape[2]` stays `513` while `_idx` drops to `512`. `commit_spec_accept` / `rollback_spec_reject` trim the exact temporal slice (`keys[..., 1:, :]` on accept, `keys[..., :-1, :]` on reject), verified bit-identical across `<512`, `==511` wrap, and `>512`.

</details>

### 2. Multi-Repeat Parallel Decoding & Smashing MLX's `M=16` Cliff (`11.25×–16.2×` Wall-Clock)

In the CellGemma paper's prospective screens, important perturbations are run **10 times at `T=0.7`** (computational technical replicates) to measure stability and consensus. Out of the box, 10 replicates repeat the 1.7-second prompt read 10 times and stream the 9.39 GB weights 10 separate times per token (~5.6 minutes total for 1,024 tokens per repeat).

Because all 10 (or 16) replicates share the exact same prompt, `generate_repeats` reads the prompt **once** and decodes all replicates together in one parallel batch, with independent random draws per replicate and `L=2` sign speculation active across the whole batch (emitting **20 or 32 tokens per single pass of the weights**).

Three custom Metal kernels made this fast instead of hitting MLX bottlenecks:
- **Custom Thin BF16 Metal GEMM (`thin_gemm.py`):** Benchmarking batch sizes 1 to 24 revealed a sharp **+44% slowdown cliff in MLX at batch size 16** (`44.2 ms/step` at `B=15` jumping to `66.1 ms/step` at `B=16`). Our custom zero-barrier Metal matrix-multiply kernel (`M = 12..32`) eliminates that cliff completely (`1.56×–1.58×` faster across `B=16..32`), pushing raw 42-layer decode to **`624.6 agg tok/s` at `B=32`**.
- **Zero-Copy `L=2` Ring Attention (`l2_spec_attn.py`, `fast_l2_runner.py`):** Profiling `10 × 2` decoding exposed a `+10.44 ms/pass` penalty from MLX copying 210 MB/step of sliding-window caches and falling back to prefill attention for 2-token queries. Keeping the 2 tentative keys outside the ring cache during read-only Metal attention and committing 1 or 2 tokens in place after sampling recovered `+10.0%` end-to-end (`296.8 → 324.5 tok/s` at 512t; **`342.5 e2e` at `10×1,024`**, **`494.0 e2e` at `16×1,024`**).
- **2-Stage Fused Metal Sampler (`sampler_metal.py`):** Stock `mlx-lm` runs a full **282,240-element GPU sort** on every sequence at every step (`2.82 million` elements at `B=10`) to apply `top_p=0.95` before `top_k=64`. Our 2-stage Metal scan computes exact softcap + top-65 + full-vocabulary normalizer in registers (matching stock's 3-step BF16 softcap bit-for-bit on 50,001/50,001 values) and runs vectorized inverse-CDF sampling — **2.4×–3.1× faster** on `T=0.7` and **10×–19× faster** on greedy (`0.17–0.22 ms`).

<details>
<summary>Engineering details: Thin BF16 Metal GEMM, L=2 Ring Attention, Fused Sampler, and Weight Fusion</summary>

- **Load-time weight fusion (`fused_model.py`):** Concatenates `gate_proj + up_proj` (42 layers) and `q_proj + k_proj + v_proj` (24 producer layers) in place at load time while using zero-copy row slices during `L > 1` prefill. Verified **100% bit-exact (`0.0` diff)** against both Stock `B=1` and Stock `B=10`.
- **Why MLX cliffs at `M=16` (`thin_gemm.py` v2):** Verified in MLX's `matmul.cpp`: `gemv_wide` handles up to 3 passes of 5 rows (`M <= 15`), and `M >= 16` drops into padded Steel GEMM tiles. Our v2 kernel uses `8×8` FP32 `simdgroup_matrix` accumulators, `BN=32` for `gate_up` (640 strips, `232 GB/s`), `BN=16` for `down_proj` (160 strips, `179 GB/s`), `lm_head` at **`345–361 GB/s`** (90% of M3 Max DRAM peak), vectorized 4-BF16 loads, branch-free tail-row aliasing, and zero per-K barriers. Measured 42-layer decode speedups vs. stock Steel GEMM: `B=15: 44.18 → 39.55 ms (1.12×)`, `B=16: 66.13 → 41.90 ms (1.58×)`, `B=20: 72.00 → 45.85 ms (1.57×)`, `B=24: 74.30 → 47.51 ms (1.56×)`, `B=32: 51.23 ms (624.6 agg tok/s)`.
- **Exact `L=2` ring window (`l2_spec_attn.py`):** For a wrapped 512-token ring at `offset >= 512`, `q0` (at `offset`) needs `t = offset - 511` (which sits at `(offset + 1) % 512`), whereas `q1` must exclude it. Keeping `k_new, v_new` (`[B, 2, 2, HD]`) outside the cache during read-only attention (`exclude_both = offset % 512`, `exclude_q1 = (offset + 1) % 512`) attends all 8 query rows (`4 heads × 2 pos`) in one launch for sliding layers (`514 <= 640`) and 2-launch split-KV for full layers, then commits 2 or 1 tokens in place via `RingL2Cache.commit_spec`. Verified across 80/80 GPU tests + 42-layer `B=1`/`B=10` parity (`0` high-margin flips, `mean_kl = 0.0005–0.0009`).
- **3-step BF16 softcap & `top_p`-gated tie fallback (`sampler_metal.py`):** Hardware testing showed stock `gemma4_text.logit_softcap` rounds to BF16 after *each* op (`div`, `tanh`, `mul`), differing on 11,548/50,001 values from single-rounded float. Reproducing all 3 roundings in Metal registers matched stock 50,001/50,001 bit-exact. Gating rank-64/65 tie fallback on whether rank 63 actually survives `top_p=0.95` dropped fallback on real CellGemma logits from 62–81% to `0/20` rows on `B=10 L=2`.
- **Split-Prefix Cascade FlashDecoding (`cascade_attn.py`):** For `L=1` multi-repeat runs, keeps the 4 full-attention prefix caches read-only (`[1, 2, S_p, 512]`, saving ~630 MB RAM at `B=10`) and merges prefix + private suffix via exact FP32 online softmax (`150/150` kernel tests; `219.4 vs 215.2 agg tok/s` vs. copied caches at `B=10 L=1`).

</details>

### 3. Distinct-Prompt Virtual Screening (`3.9×` at 256 tok; `~7–12×` at 1k–2k tok)

When screening hundreds of *different* compounds, knockdowns, or cell types, each prompt must be read once (~1.7 seconds, using an explicit 24-layer prefill path with MLX's native `window_size=512` attention for `2,498 tok/s`). Once read, `generate_screen` holds **24 to 32 distinct perturbations in fixed GPU memory slots simultaneously** (`continuous_batch.py`, `slot_attn.py`, `screening_runner.py`).

Unlike stock `mlx-lm`'s `BatchGenerator` — which copies gigabytes of KV caches whenever one sequence finishes and requires left-padding across mismatched prompt lengths — our fixed-slot scheduler recycles vacated slots in place with zero copies and attends each slot strictly over its own valid length. Because sliding-window keys already carry their exact positional encoding, our `HD=256` ring-buffer attention kernel runs in a single GPU launch without ever un-rotating the ring.

<details>
<summary>How fixed-slot continuous batching and variable-length slot attention work</summary>

- **Watermark `B=1` prefill refill (`continuous_batch.py`):** Never mixes 24-layer prefill with 42-layer decode in one forward pass. Whenever active slots drop to `watermark * B_max` (default `0.75`), pending prompts (length-sorted by default) prefill cleanly at `B=1` and scatter directly into free slots. Verified bit-identical between MLX CPU and NumPy across 17/17 CPU tests (catching and fixing an MLX 0.32.5 non-adjacent fancy-index reshape bug `arr[slots, :, positions, :]` → `arr[slots, :, positions]`).
- **Variable-length per-slot GQA Metal kernel (`slot_attn.py`):** Supports both `HD=256` sliding rings (1 launch for `S_max <= 512`, attending `0..min(offset+1, 512)-1` in storage order) and `HD=512` full layers (2-launch 256-key split-KV + FP32 merge). Inactive slots (`len == 0`) return exact `0.0` without reading K/V; out-of-range lengths signal NaN cleanly without a host sync. Verified across 14/14 kernel tests + end-to-end mixed-length (`308` + `728` tok) 42-layer parity (`mean_kl = 0.00055`, `0` high-margin flips, bit-exact slot-recycling invariance).

</details>

### 4. Opt-In Accuracy Tiers: Gene-Only Output Head (Win) vs. 8-Bit Quantization (Mixed)

Everything above is **100% lossless `bfloat16`** over the full 282,240-token vocabulary. I also tested two strictly separated secondary tracks against stock Stage-1 and Stage-2 (`ExpressionDecoder`) predictions:

- **S1 — Compact 19,887-Gene Output Head (`compact_vocab=True`, recommended opt-in):** CellGemma's full vocabulary contains 262,144 general Gemma 4 text tokens that CellGemma never outputs, costing 1.45 GB of memory reads on every step. Restricting the final output projection strictly to the **19,887 valid CellGemma output tokens** — all **19,881 HGNC protein-coding genes** in `kg_sentences.json` (crucially including **160 short gene symbols** like *MET*, *APP*, *TF*, *GAL*, *AR*, and *ERG* that sit inside Gemma 4's base vocabulary `<262144`, not the added gene block!) plus `+`, `-`, `<turn|>`, and `<eos>` — shrinks the output head 14.2× (to **101.8 MB**). On both Panobinostat (Tahoe) and *MYC* knockdown (K562), it produced a **256/256 exact token-for-token match** and **Stage-2 LFC Pearson *r* = 1.000000 (`0.0` max diff)** while adding another **`+13%–16%` speed** (`66.9 tok/s` at `B=1`, `386.2 e2e` at `10×1,024`, `572.0 e2e` at `16×1,024`, and `685.8 agg tok/s` at `B=32`).
- **S2 — Selective 8-Bit MLP Quantization (`Q8`, `group_size=64`):** On 10-replicate `T=0.7` consensus LFC profiles, 8-bit MLP quantization matched `bfloat16`'s own replicate-to-replicate sampling variance (*r* = `0.9941` vs. `0.9911` on Panobinostat; *r* = `0.9951` vs. `0.9952` on *MYC* KD), and lifted single-query speed to **`76.4 tok/s`** (**`88.3 tok/s`** with S1). **However, at `B=10 L=2`, our lossless `bfloat16` engine (`271.4 tok/s`) actually beat 8-bit MLP (`226.9 tok/s`) by +20%** because MLX's unfused `QuantizedLinear` could not use our fused `thin_gemm` kernel. For batched screens, you do not need to quantize at all.

<details>
<summary>Stage-1 and Stage-2 validation metrics for S1 (compact head) and S2 (Q8 MLP)</summary>

- **S1 OOV probability mass** across 64 saved reference logit positions (`pano_short_256`, `pano_window_700`, `panobinostat_tahoe`, `myc_kd_k562`): `sign_OOV = 0.0` on canonical prompts; `gene_OOV max = 1.79e-7` (Panobinostat) and `1.19e-5` (*MYC* KD); `top1_in_set = 64/64 (100%)`.
- **S1 256-token Stage-2 parity (pure-NumPy `ExpressionDecoder`):** `panobinostat_tahoe` and `myc_kd_k562` both `exact_256_tok = True`, `lfc_pearson = 1.000000`, `residual_pearson = 1.000000`, `lfc_max_abs_diff = 0.0`, `top20_up/down_jaccard = 1.0`.
- **S2 10-repeat `T=0.7` consensus (256 tok/repeat):**
  - `panobinostat_tahoe`: BF16 seed 42 vs. seed 999 `lfc_r = 0.99107, res_r = 0.97551` (`271.4 tok/s`); Q8-MLP vs. BF16 `lfc_r = 0.99409, res_r = 0.98349` (`226.9 tok/s`).
  - `myc_kd_k562`: BF16 seed 42 vs. seed 999 `lfc_r = 0.99523, res_r = 0.77543` (`257.2 tok/s`); Q8-MLP vs. BF16 `lfc_r = 0.99513, res_r = 0.76141` (`214.4 tok/s`).

</details>

---

## What Did Not Work (Measured & Reverted)

Keeping a strict keep-or-revert scoreboard caught three clean, parity-passing ideas that turned out to be **slower** on M3 Max:

1. **Custom Metal Norm + Residual + RoPE Micro-Fusions (`0.979×`, `-2.1%`):** We built `640×4` bit-exact fused RMSNorm+Residual+PreNorm and QKV-Norm+RoPE Metal kernels (passing 69/69 Tier-A bit-exact tests), saving ~348 launches per token — yet paired ABAB testing showed `32.83 → 32.22 tok/s` at `B=1 L=1` and `60.31 → 59.17 tok/s` at `B=1 L=2`. Calling 168 custom `mx.fast.metal_kernel` Python wrappers per step costs more overhead than MLX's native C++ `mx.fast.rms_norm` and `mx.fast.rope`. **Reverted.**
2. **Monolithic `@mx.compile` Static-Buffer Decode (`0.79×–0.88×`):** Compiling all 42 layers into one graph with fixed-shape KV buffers traced cleanly once per `(B, S_max)`, but functional `mx.slice_update` copied the full KV buffers on every step (`32.6 → 25.7 tok/s` at `B=1`; `523.5 → 461.0` at `B=24`). Eager in-place KV updates overlapped with `mx.async_eval` beat it decisively. **Reverted.**
3. **Threadgroup-Staged `thin_gemm` v3 (`0.70×–0.86×` vs. v2):** Staging `A` and `W` into `BK=64` threadgroup memory tiles with native `simdgroup_matrix<bfloat, 8, 8>` and 8-way Split-K passed 45/45 parity tests, but per-K barriers stalled M3 Max's memory pipeline compared to v2's zero-barrier register-direct streaming (`625.8 → 510.2 agg tok/s` at `B=32`). **Reverted.**

---

## Correctness Gate and Benchmarking Method

Every kernel change had to pass parity checks against stock `mlx-lm` `bfloat16` before its speed counted. Because `bfloat16` has only 7 mantissa bits (a single step near logit 25 is `0.125`), changing batch size from `B=1` to `B=10` shifts reduction order in stock MLX itself. We therefore calibrated stock MLX's own batch classes first (`B=1`, `B=2..5`, `B=6..15`, `B>=16`) and gated candidates on **two references** — bit-exact against same-class stock where arithmetic matches, plus margin-aware top-1 checks (zero high-margin `>= 0.25` flips allowed), FP32 KL divergence, bit-exact `0.0` lane symmetry, cross-lane isolation, and determinism. All speed comparisons used paired alternating ABAB trials on AC power with Spotlight indexing off.

<details>
<summary>Two-reference parity gate calibration and full verification summary</summary>

- **Tier-0 stock MLX class calibration (`benchmarks/results/tier0-class-calibration.json`):** Verified on `pano_short_256` and `pano_window_700` that stock `B=2` & `B=5` are bit-identical (`max_kl = 0.0020–0.0022`), stock `B=6` & `B=10` are bit-identical (`max_kl = 0.0024–0.0028`), stock `B=16` is Steel GEMM (`max_kl = 0.0033–0.0122`), and **all** batch sizes have `0.0` lane-symmetry difference and `0` high-margin top-1 flips against `B=1`.
- **Gate bug discriminators (`cellgemma_mlx/gate.py`):** Checks `max_abs_diff`, `top64_max_abs_diff`, `max_rel_l2`, FP32 `mean_kl` & `max_kl`, Total Variation `max_tv`, linear `kl_drift_slope` over position (catches slow KV corruption), `high_margin_top1_flips` (`ref_margin >= 0.25`), `check_lane_symmetry`, and 6 seeded-bug negative tests.
- **Cross-lab adversarial review:** Every delegated Metal kernel and scheduler (`cascade_attn`, `sampler_metal`, `continuous_batch`, `slot_attn`, `micro_fusions`, `thin_gemm`, `compiled_decode`, `l2_spec_attn`) received an independent adversarial review from a model from a different lab before promotion.

</details>

---

## Quick Start

### 1. Clone and install `cellgemma-mlx-tuned`

```bash
git clone https://github.com/chrispatil/cellgemma-mlx-tuned.git
cd cellgemma-mlx-tuned
uv sync --extra dev
uv run pytest   # portable pure-CPU unit tests (no weights needed)
```

*(To install directly into an existing `uv` project instead of cloning: `uv pip install git+https://github.com/chrispatil/cellgemma-mlx-tuned.git`.)*

### 2. Download CellGemma weights (read-only)

```bash
hf download google/cellgemma-e4b --local-dir ./weights/cellgemma-e4b
```

### 3. Run the CLI quickstart

```bash
# 10-replicate consensus run on Panobinostat (Tahoe)
uv run python examples/quickstart.py --model-dir ./weights/cellgemma-e4b --mode repeats --repeats 10

# Same run with opt-in compact 19,887-gene output head (+13% faster)
uv run python examples/quickstart.py --model-dir ./weights/cellgemma-e4b --mode repeats --repeats 10 --compact-vocab

# Single interactive query (~1.85x faster lossless)
uv run python examples/quickstart.py --model-dir ./weights/cellgemma-e4b --mode single

# Distinct-prompt virtual screen
uv run python examples/quickstart.py --model-dir ./weights/cellgemma-e4b --mode screen --batch-size 4
```

### 4. Use in Python

```python
from cellgemma_mlx import TunedCellGemmaRunner, reconstruct_lfc_numpy

runner = TunedCellGemmaRunner("./weights/cellgemma-e4b")
try:
    # 1. Interactive single perturbation (58-61 tok/s lossless; ~67 tok/s with compact_vocab=True)
    text, token_ids, stats = runner.generate_single(prompt, temperature=0.7, max_new_tokens=2048)

    # 2. Multi-repeat consensus screen (10x1024 in ~30s lossless; ~26.5s with compact_vocab=True)
    rep_texts, res = runner.generate_repeats(prompt, num_repeats=10, temperature=0.7, max_new_tokens=1024)

    # 3. Broad distinct-prompt virtual screen (24-32 prompts in parallel)
    screen_texts, completed, telemetry = runner.generate_screen(prompts, B_max=24, S_max=8192, max_new_tokens=1024)
finally:
    runner.close()
```

---

## Credits & License

Built on **Google DeepMind's CellGemma** (`google/cellgemma-e4b`, Apache 2.0), **Apple MLX** and **`mlx-lm`** (MIT), **Andrej Karpathy's `autoresearch`** keep-or-revert pattern (MIT, ideas only), and **Simon Willison's** layered `<details>` documentation pattern. Full source ledger and AI model credits live in [`CREDITS.md`](CREDITS.md).

All code in this repository is released under the **MIT License** ([`LICENSE`](LICENSE)).
