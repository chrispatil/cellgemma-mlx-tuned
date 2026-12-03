# Credits and Sources

This repository is MIT-licensed code written around open-source models and libraries. No model weights are redistributed here; download `google/cellgemma-e4b` directly from Hugging Face under its own license.

## Models, Libraries, and Inspiration

| Source | Link | License | How it was used |
|---|---|---|---|
| **CellGemma (`google/cellgemma-e4b`)** — Google DeepMind (Wang, Mahmoudieh et al., Dec 2026) | https://huggingface.co/google/cellgemma-e4b · https://gemma.ai/models/cellgemma/model-card/ | Apache 2.0 | The perturbation-response model accelerated here. All public examples use the model card's Panobinostat (Tahoe) and *MYC* knockdown (K562) prompts, `controls_sample.json`, `kg_sentences.json`, and pretrained `ExpressionDecoder`s. |
| **Apple MLX** | https://github.com/ml-explore/mlx | MIT | Core Apple Silicon array runtime, `mx.fast.metal_kernel` JIT interface, and reference Metal source (`matmul.cpp`, `kernels/gemv.h`, `kernels/steel/gemm/`, `rope.metal`, `rms_norm`) inspected to match BF16 reduction order and diagnose the `M=16` Steel GEMM cliff. |
| **Apple `mlx-lm`** | https://github.com/ml-explore/mlx-lm | MIT | Reference `gemma4_text` model (`gemma4_text.py`), KV caches (`KVCache`, `RotatingKVCache`), and stock sampler (`sample_utils.py`) used as both the baseline oracle and our wrapper base. |
| **`autoresearch`** — Andrej Karpathy | https://github.com/karpathy/autoresearch | MIT | Conceptual inspiration for running a disciplined, correctness-gated keep-or-revert tuning loop with one scoreboard (pattern only; no code copied). |
| **Collapsible README detail pattern** — Simon Willison | https://simonwillison.net/ | — | Layered documentation pattern (`<details><summary>…</summary>`) separating plain main prose from collapsible engineering details. |

## AI Models Used to Design, Write, and Review This Repo

I am a biologist, not a GPU programmer. I directed the goals, constraints, biological workflows, and verification standards, while frontier AI models handled orchestration, Metal kernel authoring, and cross-lab adversarial code review:

| Model | Role in this project |
|---|---|
| **Gemini 4 Neon** (`openrouter/google/gemini-4-neon`) | Session orchestrator, architecture/bandwidth mapping, `fused_model.py`, `sign_speculate.py`, `batched_decode.py`, `fast_l2_runner.py`, `screening_runner.py`, `vocab_subset.py`, `stage2_eval.py`, `gate.py`, benchmark harness, and documentation. |
| **GPT-6.2 Astra** (`openai-codex/gpt-6.2-astra`) | T0 architecture council seat; authored `thin_gemm.py` (v1, kept v2, and reverted v3) smashing MLX's `M=16` Steel GEMM cliff. |
| **Claude Fable 5.2** (`anthropic/claude-fable-5-2`) | T0 architecture council seat (domain-neutral `gemma4_text` inference framing). |
| **Claude Sonnet 5.5** (`anthropic/claude-sonnet-5-5`) | Authored `cascade_attn.py`, `sampler_metal.py` (v2 fused Metal scan), `slot_attn.py`, `l2_spec_attn.py` (and `RingL2Cache`), plus reverted `micro_fusions.py` and `compiled_decode.py`. |
| **GPT-6.2 Sol** (`openai-codex/gpt-6.2-sol`) | Authored `continuous_batch.py` (`FixedSlotKVCache` + `ContinuousBatchScheduler`). |
| **Claude Opus 5.5** (`anthropic/claude-opus-5-5`) | Cross-lab adversarial reviews of `continuous_batch.py` (catching the MLX 0.32.5 non-adjacent fancy-index blocker on CPU) and `thin_gemm.py`. |
| **GPT-6.1 Terra** (`openai-codex/gpt-6.1-terra`) | Initial `sampler_metal.py` prototype (discovering stock `logit_softcap`'s 3-step BF16 intermediate rounding); cross-lab adversarial reviews of `cascade_attn.py`, `sampler_metal.py`, `slot_attn.py`, `micro_fusions.py`, `compiled_decode.py`, and `l2_spec_attn.py`. |
| **Claude Haiku 5.5** (`anthropic/claude-haiku-5-5`) | Lightweight read-only watchdog monitoring long GPU test and benchmark runs for stalls, lock deadlocks, and crashes. |
