"""Runnable quickstart demonstrating all three CellGemma workloads on Apple Silicon.

Prerequisites:
    hf download google/cellgemma-e4b --local-dir ./weights/cellgemma-e4b

Usage:
    uv run python examples/quickstart.py --model-dir ./weights/cellgemma-e4b --mode single
    uv run python examples/quickstart.py --model-dir ./weights/cellgemma-e4b --mode repeats --repeats 10
    uv run python examples/quickstart.py --model-dir ./weights/cellgemma-e4b --mode screen --batch-size 4
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from cellgemma_mlx import TunedCellGemmaRunner, reconstruct_lfc_numpy, standard_cases


def main():
    p = argparse.ArgumentParser(description="Run tuned CellGemma Stage-1 + Stage-2 inference on Apple Silicon")
    p.add_argument("--model-dir", type=Path, default=Path("./weights/cellgemma-e4b"))
    p.add_argument("--mode", choices=["single", "repeats", "screen"], default="repeats")
    p.add_argument("--case", choices=["panobinostat_tahoe", "myc_kd_k562"], default="panobinostat_tahoe")
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--compact-vocab", action="store_true", help="Opt-in S1 19,887-token gene-only LM head")
    args = p.parse_args()

    if not args.model_dir.exists():
        raise FileNotFoundError(
            f"Model directory not found: {args.model_dir}\n"
            "Download first: hf download google/cellgemma-e4b --local-dir ./weights/cellgemma-e4b"
        )

    cases = standard_cases(args.model_dir)
    case = cases[args.case]
    runner = TunedCellGemmaRunner(args.model_dir)
    try:
        t0 = time.perf_counter()
        if args.mode == "single":
            text, ids, stats = runner.generate_single(
                case.prompt_text,
                temperature=args.temperature,
                max_new_tokens=args.max_new_tokens,
                compact_vocab=args.compact_vocab,
            )
            dt = time.perf_counter() - t0
            s2 = reconstruct_lfc_numpy(text, case.dataset, cell_idx=case.cell_idx, model_dir=args.model_dir)
            print(f"[single] {len(ids)} tok in {dt:.2f}s ({len(ids)/dt:.1f} tok/s, spec accept={100*stats.accept_rate:.1f}%)")
            print("  Top 10 residual up:  ", s2["up"][:10])
            print("  Top 10 residual down:", s2["down"][:10])

        elif args.mode == "repeats":
            texts, res = runner.generate_repeats(
                case.prompt_text,
                num_repeats=args.repeats,
                temperature=args.temperature,
                max_new_tokens=args.max_new_tokens,
                compact_vocab=args.compact_vocab,
            )
            dt = time.perf_counter() - t0
            print(
                f"[repeats x{args.repeats}] {res.total_generated_tokens} total tok in {dt:.2f}s "
                f"({res.total_generated_tokens/dt:.1f} agg tok/s, spec accept={100*res.spec_stats.accept_rate:.1f}%, "
                f"unique={len(set(texts))}/{args.repeats})"
            )
            s2_0 = reconstruct_lfc_numpy(texts[0], case.dataset, cell_idx=case.cell_idx, model_dir=args.model_dir)
            print("  Repeat 0 top 10 up:  ", s2_0["up"][:10])
            print("  Repeat 0 top 10 down:", s2_0["down"][:10])

        else:
            prompts = [cases["panobinostat_tahoe"].prompt_text, cases["myc_kd_k562"].prompt_text]
            prompts = [prompts[i % len(prompts)] for i in range(args.batch_size)]
            texts, completed, tel = runner.generate_screen(
                prompts,
                B_max=min(24, len(prompts)),
                S_max=5120,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
            )
            dt = time.perf_counter() - t0
            total_tok = sum(len(c.generated_tokens) for c in completed)
            print(f"[screen x{len(prompts)}] {total_tok} tok in {dt:.2f}s ({total_tok/dt:.1f} e2e gen tok/s)")
    finally:
        runner.close()


if __name__ == "__main__":
    main()
