# Running CellGemma Faster Locally: A Practical Guide for Biologists

**Date:** December 2, 2026  
**Hardware:** Apple M3 Max MacBook Pro (64 GB unified memory)  
**Model:** Google DeepMind CellGemma (`google/cellgemma-e4b`, Apache 2.0)

---

## Why Run CellGemma Locally — and Why It Can Be Made Much Faster

Many biologists and biotech teams have a compelling reason to run CellGemma on their own machines rather than a cloud API: unpublished RNA-seq profiles, proprietary compound structures, and biological pathways in which an organization has not disclosed an interest should never have to leave local hardware. Because CellGemma (`google/cellgemma-e4b`) is released under Apache 2.0 and fits comfortably in a 64 GB Apple Silicon Mac, running it privately on a laptop or workstation is completely practical — provided it is fast enough for real day-to-day screening rather than occasional one-off queries.

When you run CellGemma on a perturbation query — say, asking how a K562 cell responds to *MYC* knockdown or how a Tahoe cancer cell line responds to 0.5 µM Panobinostat — the pipeline has two stages. **Stage 1** is a 42-layer neural network (an 8.5-billion-parameter language model built on Gemma 4) that reads your baseline cell state (`Source:`), the perturbation description, and the dataset-wide average response (`Mean Global prediction:`), and then generates a ranked list of residual differentially expressed genes (`+GENE` for upregulated, `-GENE` for downregulated). **Stage 2** is a tiny 12-kilobyte neural network (`ExpressionDecoder`) that converts that ranked list into continuous post-perturbation gene expression and log-fold change (LFC) values.

Stage 2 takes less than one millisecond on CPU. More than **99.9% of your wait time** is spent in Stage 1.

Stage 1 itself has two distinct phases, and understanding the difference between them explains almost everything about our speedups:

1. **Reading the input prompt ("prefill"):** A standard CellGemma query is about 4,100 to 4,500 tokens long (dominated by the top 1,000 expressed genes in `Source:` and the top 1,000 genes in `Mean Global prediction:`). The GPU processes all 4,100+ input tokens together in parallel, which takes about **1.7 seconds**.
2. **Writing the predicted gene list ("decode"):** CellGemma writes its output one token at a time. Each predicted gene takes **two tokens** — a sign (`+` or `-`) followed by the gene symbol (`HSP90AA1`, `MDM2`, `DHRS2`, etc.) — so a 1,024-token prediction contains roughly 512 residual genes. Out of the box, generating each single token forces the GPU to stream **9.39 gigabytes** of model weights from memory through all 42 layers. Because the M3 Max's memory bus moves data at 400 GB/second, stock CellGemma runs at about **32 tokens/second** (~16 genes/second), meaning a single 1,024-token prediction takes ~34 seconds, and a 10-replicate consensus run takes **5.6 minutes**.

Crucially, during gene generation the GPU's math units are mostly sitting idle waiting for those 9.39 GB of weights to arrive from memory. Almost all of our speedups come from **getting far more predicted genes out of every single pass of those weights** — without changing the model's biological predictions.

---

## What the Different Workflows Mean (and Which Speedup Applies to Each)

Different experimental designs ask CellGemma to do different kinds of work, so different optimizations apply depending on how you structure your screen.

### 1. Multi-Repeat Consensus Runs ("Repeats")

In Google DeepMind's CellGemma paper (including the prospective UPenn GPNMB / CAR T screen), the authors do not rely on a single prediction for an important perturbation. Instead, they run the **exact same prompt 10 times** with stochastic sampling (`temperature = 0.7`) — essentially computational technical replicates — and average or aggregate the resulting gene rankings and LFC profiles to measure consensus and stability.

Out of the box, running 10 repeats means paying the 1.7-second input-reading cost 10 separate times and streaming the 9.39 GB of model weights 10 separate times for every output token.

Because all 10 (or 16) replicates share **100% of the same ~4,100-token prompt**, our tuned runner (`generate_repeats`) reads the prompt **once** and then generates all 10 (or 16) replicate gene lists simultaneously in parallel, while giving each replicate its own independent random draw. Combined with our custom Apple Silicon GPU kernels and sign-alternation lookahead (explained below), a **10-replicate, 1,024-token Panobinostat run drops from ~5.6 minutes to 29.9 seconds (`11.25×` faster)** with **100% mathematically lossless `bfloat16` precision**. Running **16 replicates** takes barely any longer — **33.2 seconds** instead of **9.0 minutes (`16.2×` faster)**.

> **When to use this:** Whenever you want high-confidence consensus predictions, uncertainty estimates across replicates, or calibration checks on specific perturbations of interest.

### 2. Distinct-Prompt Virtual Screens ("Screening Many Perturbations")

In a broad virtual screen — for example, scoring 300 candidate small molecules, a CRISPR knockdown library, or testing one compound across 50 different cell lines — every query has a **different** input prompt. (Because CellGemma's fixed prompt template places the drug or gene description *before* the 1,000-gene `Source:` list, two different perturbations on the same cell cannot easily share the prompt-reading step.)

Here, each distinct prompt still needs its own ~1.7-second input-reading step. However, once a batch of prompts has been read, our continuous-batching scheduler (`generate_screen`) holds **24 to 32 distinct perturbations in GPU memory simultaneously** and generates all of their gene lists in lockstep. Whenever one perturbation finishes early (stops at `<turn|>`), its slot is immediately refilled with the next perturbation in the queue without copying or stalling the other active perturbations.

For short screens (256 output tokens ≈ top 128 residual genes), prompt reading is a large share of total time, so a 32-perturbation batch runs in **80.7 seconds instead of ~5.2 minutes (`3.9×` faster)**. For deeper screens (1,024–2,048 output tokens ≈ 512–1,024 genes), generation dominates over prompt reading and the end-to-end speedup grows to **`~7–12×`**.

> **When to use this:** Broad virtual screens across many compounds, doses, genetic knockdowns, or cell types (1 replicate each, or combined with repeats for top hits).

### 3. Single-Query Interactive Exploration

Sometimes you just want to test a single perturbation interactively — tweaking a prompt, checking one control cell, or running a quick sanity check. Even when running **just one query at a time** (batch size 1), our tuned runner (`generate_single`) runs nearly **twice as fast** — jumping from **32 tok/s to 58–61 tok/s (`1.82–1.86×` faster)** with zero loss of fidelity.

How is it possible to beat the hardware's 42.6 tok/s single-token memory-bandwidth ceiling without approximating the model? By inspecting real CellGemma outputs, we discovered a clean structural property of the model: **CellGemma strictly alternates `+GENE` and `-GENE`** (rank-1 upregulated gene, rank-1 downregulated gene, rank-2 upregulated gene, rank-2 downregulated gene, and so on) with **>99.999% certainty** until one direction runs out, at which point it emits a clean run of the remaining sign. That means half of all output tokens — every `+` or `-` sign — can be predicted in advance with near-100% accuracy. Instead of reading the 9.39 GB of model weights once for a gene and *again* for the predictable sign, our engine feeds `[last_gene, predicted_sign]` together in a **single** pass and verifies the sign against the exact full model. Whenever the prediction matches (~100% of steps on full prompts), we get **two exact tokens for the memory cost of one**; on the rare step where the sign flips or generation ends, the engine rolls back cleanly with zero approximation.

> **When to use this:** One-off interactive queries, prompt development, and quick single-cell checks.

---

## Decoding One Technical Term: What Does "Peak 42-Layer Decode (`B=32`)" Mean?

In the engineering report, you will see a row titled **"Peak 42-layer decode (`B=32`): 624.6 agg tok/s (685.8 with S1)"**. Here is what that actually measures in plain terms:

- **42-layer decode** is the gene-generation phase (excluding the one-time ~1.7-second reading of each input prompt).
- **`B=32`** means 32 gene lists are being generated side-by-side in parallel on the GPU.
- **`624.6 agg tok/s`** ("aggregate tokens per second") is the combined output rate across all 32 parallel predictions — roughly **312 predicted genes per second** across the batch, or **19.5×** the single-stream baseline of 32 tok/s.

Think of it like a 32-lane highway vs. a 1-lane road: any individual perturbation still takes a similar amount of wall-clock time to finish its gene list, but **32 perturbations finish together** in roughly the time stock CellGemma takes to finish two. In a real virtual screen, your total wall-clock speed is a blend of prompt reading (~1.7 s per distinct prompt) and this high-speed parallel generation phase; the longer the gene lists you generate (or the more replicates share one prompt), the closer your real end-to-end speedup gets to this ceiling.

---

## Real-World Wall-Clock Impact on Biological Workflows

The table below translates our measured M3 Max benchmarks into concrete wall-clock times for typical projects (using `T = 0.7`, ~4,100–4,500-token prompts):

| Biological Workflow | Stock `mlx-lm` (Out of the Box) | **Tuned Lossless `bfloat16`** | **+ Compact Gene-Only Head (`compact_vocab=True`)** | Practical Speedup |
|---|---:|---:|---:|---:|
| **1 perturbation × 10 replicates** (1,024 tok ≈ 512 genes/rep) | **5.6 min** (`336 s`) | **29.9 sec** *(measured)* | **26.5 sec** *(measured)* | **`11.2×`–`12.7×`** |
| **1 perturbation × 16 replicates** (1,024 tok ≈ 512 genes/rep) | **9.0 min** (`538 s`) | **33.2 sec** *(measured)* | **28.6 sec** *(measured)* | **`16.2×`–`18.8×`** |
| **100-compound consensus screen** (100 × 10 replicates, 1,024 tok) | **9.3 hours** *(overnight)* | **~50 min** *(projected from measured 10×)* | **~44 min** *(projected)* | **`11.2×`–`12.7×`** |
| **320-compound quick triage** (1 rep each, top ~128 genes / 256 tok) | **52 min** | **~13.5 min** *(10× measured 32-batch)* | — | **`3.9×`** |
| **320-compound deep screen** (1 rep each, ~512 genes / 1,024 tok) | **~3.0 hours** | **~26 min** *(projected from measured 336 tok/s W2 decode)* | — | **`~7.0×`** |
| **1 single interactive query** (1,024 tok ≈ 512 genes) | **34 sec** | **~19 sec** *(from measured 58–61 tok/s)* | **~17 sec** *(from measured 66.9 tok/s)* | **`1.8×`–`2.0×`** |

*Note: Rows marked "measured" were timed directly on this M3 Max; multi-batch screen totals scale linearly from those measured batch timings.*

---

## Accuracy & Precision: Which Mode Should You Pick?

Every optimization was strictly gated against stock `bfloat16` CellGemma outputs before any speed numbers counted. You have three clearly separated accuracy tiers to choose from:

| Mode | What Changes? | Biological Accuracy vs. Stock CellGemma | Recommendation |
|---|---|---|---|
| **1. Default Lossless `bfloat16`** (`compact_vocab=False`) | Pure GPU scheduling, custom Apple Silicon matrix/attention kernels, and verified `+`/`-` sign lookahead. Full 282,240-token vocabulary, full `bfloat16` weights. | **Mathematically lossless.** Zero approximation; teacher-forced logits match stock `bfloat16` within hardware floating-point noise (0 high-margin rank flips). | **Default for everything** — especially calibration, publication figures, and all batched/multi-repeat runs. |
| **2. Compact Gene-Only Output Head** (`compact_vocab=True`) | CellGemma's full vocabulary has 282,240 tokens (262K general English/code tokens + protein-coding genes), which costs 1.45 GB per step just to score the final output. This mode restricts the final scoring layer strictly to the **19,887 valid CellGemma output tokens** — all **19,881 HGNC protein-coding genes** (including 160 short gene symbols like *MET*, *APP*, *TF*, *GAL*, *AR*, and *ERG* that live in Gemma's base vocabulary) plus `+`, `-`, and stop tokens — shrinking that layer 14× (to 102 MB). | **256/256 exact token-for-token match** and **Stage-2 LFC Pearson *r* = 1.000000 (0.000000 max difference)** against stock on both Panobinostat (Tahoe) and *MYC* knockdown (K562). Less than 0.001% of probability mass ever falls outside these 19,887 tokens. | **Safe opt-in for +13–16% extra speed** (`342 → 386 tok/s` on 10× repeats; `494 → 572 tok/s` on 16× repeats; `61 → 67 tok/s` single-query). |
| **3. 8-Bit Weight Quantization** (Secondary experimental track) | Compresses the dense MLP layers from 16-bit to 8-bit (`Q8`). | On 10-replicate `T = 0.7` consensus LFC profiles, matches stock `bfloat16`'s own replicate-to-replicate variance (*r* = 0.994 vs. 0.991 on Panobinostat; *r* = 0.995 vs. 0.995 on *MYC* KD). Single greedy runs can diverge slightly on low-margin genes. | **Only useful for single-query speed (`88 tok/s` with S1).** Surprisingly, on 10-repeat batched screens, **our lossless `bfloat16` engine (271 tok/s) is actually 20% faster than 8-bit (227 tok/s)** — so there is no reason to quantize batched screens! |

---

## How to Use It in Your CellGemma Workflows

Install `cellgemma-mlx-tuned` in your Python 3.12+ environment (`uv sync`, using `mlx==0.32.5` and `mlx-lm==0.32.2`), point it at a local Hugging Face download of `google/cellgemma-e4b` (leaving the downloaded weights read-only), and import `TunedCellGemmaRunner` directly as a drop-in Stage-1 backend before passing the resulting `+GENE`/`-GENE` strings into Stage 2 (`ExpressionDecoder`):

```python
from cellgemma_mlx import TunedCellGemmaRunner

runner = TunedCellGemmaRunner("./weights/cellgemma-e4b")
try:
    # 1. Interactive single perturbation (~1.85x faster lossless, ~2.05x with compact_vocab=True)
    text, token_ids, stats = runner.generate_single(
        prompt, temperature=0.7, max_new_tokens=2048
    )

    # 2. High-confidence 10-replicate consensus screen (~11.2x faster lossless, ~12.7x with compact_vocab=True)
    rep_texts, res = runner.generate_repeats(
        prompt, num_repeats=10, temperature=0.7, max_new_tokens=1024, compact_vocab=False
    )

    # 3. Broad virtual screen across many distinct perturbations (~4x-12x faster)
    screen_texts, completed, telemetry = runner.generate_screen(
        list_of_prompts, B_max=24, S_max=8192, max_new_tokens=1024
    )
finally:
    runner.close()
```

### Quick Rule of Thumb
- **Testing 1 drug/knockdown deeply (consensus replicates)?** Call `generate_repeats(..., num_repeats=10)` (or `16` — 16 replicates take only ~3 seconds longer than 10!).
- **Screening 50–1,000 different drugs/knockdowns/cell lines?** Call `generate_screen(prompts, B_max=24)` (or `B_max=32` if total prompt + output stays under ~5,000–6,000 tokens).
- **Quick single query?** Call `generate_single(...)`.
- **Want an extra ~13–16% speedup with zero observed biological drift?** Add `compact_vocab=True`.
