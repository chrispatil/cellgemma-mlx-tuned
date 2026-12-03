"""cellgemma-mlx-tuned: Correctness-gated MLX/Metal acceleration for CellGemma on Apple Silicon."""

from cellgemma_mlx.prompts import build_prompt_case, format_gemma4_turn, parse_residual_genes, standard_cases
from cellgemma_mlx.runner import TunedCellGemmaRunner
from cellgemma_mlx.stage2_eval import compare_stage2_predictions, reconstruct_lfc_numpy

__version__ = "1.0.0"
__all__ = [
    "TunedCellGemmaRunner",
    "build_prompt_case",
    "format_gemma4_turn",
    "parse_residual_genes",
    "standard_cases",
    "reconstruct_lfc_numpy",
    "compare_stage2_predictions",
]
