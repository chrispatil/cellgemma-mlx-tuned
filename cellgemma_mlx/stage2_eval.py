"""Pure-NumPy exact Stage-2 ExpressionDecoder evaluator for Secondary Track (S1/S2/S3) validation.

Matches Google DeepMind's CellGemma model-card inference script's ExpressionDecoder MLP bit-for-bit in FP32
without requiring PyTorch, using safetensors.numpy.load_file on google/cellgemma-e4b (local download directory)/.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

from cellgemma_mlx.prompts import DEFAULT_MODEL_DIR, parse_residual_genes


class NumpyExpressionDecoder:
    """Exact FP32 NumPy port of CellGemma's eval-mode Stage-2 ExpressionDecoder MLP."""

    def __init__(self, weights: dict[str, np.ndarray], max_exp_arg: float = 88.0, bn_eps: float = 1e-5):
        self.w = weights
        self.max_exp_arg = max_exp_arg
        self.bn_eps = bn_eps
        # Collect sequential linear layer indices in order (mlp.1, mlp.3, mlp.5, mlp.7, ...)
        lin_keys = sorted(
            {int(k.split(".")[1]) for k in weights if k.startswith("mlp.") and k.endswith(".weight") and weights[k].ndim == 2}
        )
        self.linear_indices = lin_keys

    def __call__(self, features: np.ndarray, control_expression: np.ndarray) -> np.ndarray:
        eps = 1e-6
        ctrl = control_expression.astype(np.float32).reshape(-1, 1)
        x = np.concatenate([features.astype(np.float32), ctrl], axis=1)

        # BatchNorm1d in eval mode (bn0)
        mean = self.w["bn0.running_mean"].astype(np.float32)
        var = self.w["bn0.running_var"].astype(np.float32)
        gamma = self.w["bn0.weight"].astype(np.float32)
        beta = self.w["bn0.bias"].astype(np.float32)
        x = ((x - mean) / np.sqrt(var + self.bn_eps)) * gamma + beta

        for i, idx in enumerate(self.linear_indices):
            W = self.w[f"mlp.{idx}.weight"].astype(np.float32)
            b = self.w[f"mlp.{idx}.bias"].astype(np.float32)
            x = x @ W.T + b
            if i < len(self.linear_indices) - 1:
                x = np.maximum(x, 0.0)

        ctrl_safe = ctrl - np.where(x >= 0.0, eps, -eps)
        exp_term = np.minimum(x / ctrl_safe, self.max_exp_arg)
        neg_delta = ctrl_safe * (np.exp(exp_term) - 1.0)
        return np.where(x > 0.0, x, neg_delta) + eps


def reconstruct_lfc_numpy(
    text: str,
    dataset: str,
    cell_idx: int = 0,
    model_dir: Path = DEFAULT_MODEL_DIR,
) -> dict:
    """Reconstruct continuous post-perturbation expression & LFC from Stage-1 text output."""
    controls_all = json.loads((model_dir / "controls_sample.json").read_text(encoding="utf-8"))
    mean_deltas = json.loads((model_dir / f"decoders/{dataset}/mean_delta_global.json").read_text(encoding="utf-8"))
    dec_weights = load_file(str(model_dir / f"decoders/{dataset}/model.safetensors"))
    decoder = NumpyExpressionDecoder(dec_weights)

    controls = controls_all[dataset]
    genes = [g.upper() for g in controls["genes"]]
    ctrl_expr = np.array(controls["cells"][cell_idx]["expression"], dtype=np.float32)
    mean_map = {k.upper(): float(v) for k, v in mean_deltas.items()}
    mean_vec = np.array([mean_map[g] for g in genes], dtype=np.float32)
    baseline = np.maximum(0.0, ctrl_expr + mean_vec)

    gene_to_idx = {g: i for i, g in enumerate(genes)}
    up_raw, down_raw = parse_residual_genes(text)
    up = [g for g in up_raw if g in gene_to_idx]
    down = [g for g in down_raw if g in gene_to_idx]

    residual_vec = np.zeros_like(baseline)
    if up or down:
        task_oh = [0.0] * 7 + [1.0]
        feats, ctrl_vals, idxs = [], [], []
        for is_up, g_list in ((1.0, up), (0.0, down)):
            for rank, g in enumerate(g_list):
                idx = gene_to_idx[g]
                feats.append([is_up, float(rank), float(len(up)), float(len(down))] + task_oh)
                ctrl_vals.append(baseline[idx])
                idxs.append(idx)
        deltas = decoder(np.array(feats, dtype=np.float32), np.array(ctrl_vals, dtype=np.float32)).reshape(-1)
        residual_vec[idxs] = deltas

    pred_expr = baseline + residual_vec
    pred_lfc = pred_expr - ctrl_expr
    return {
        "genes": genes,
        "up": up,
        "down": down,
        "pred_expr": pred_expr,
        "pred_lfc": pred_lfc,
        "residual_vec": residual_vec,
    }


def compare_stage2_predictions(ref_out: dict, cand_out: dict, top_k: int = 20) -> dict:
    """Compare Stage-1 DEG overlap and Stage-2 continuous LFC Pearson correlation."""
    ref_lfc = ref_out["pred_lfc"]
    cand_lfc = cand_out["pred_lfc"]
    ref_res = ref_out["residual_vec"]
    cand_res = cand_out["residual_vec"]

    def _pearson(a: np.ndarray, b: np.ndarray) -> float:
        sa, sb = float(np.std(a)), float(np.std(b))
        if sa < 1e-12 or sb < 1e-12:
            return 1.0 if np.allclose(a, b) else 0.0
        return float(np.corrcoef(a, b)[0, 1])

    def _jaccard(a: list[str], b: list[str], k: int) -> float:
        sa, sb = set(a[:k]), set(b[:k])
        u = len(sa | sb)
        return len(sa & sb) / u if u else 1.0

    return {
        "lfc_pearson": round(_pearson(ref_lfc, cand_lfc), 6),
        "residual_pearson": round(_pearson(ref_res, cand_res), 6),
        "lfc_max_abs_diff": round(float(np.max(np.abs(ref_lfc - cand_lfc))), 6),
        f"top{top_k}_up_jaccard": round(_jaccard(ref_out["up"], cand_out["up"], top_k), 4),
        f"top{top_k}_down_jaccard": round(_jaccard(ref_out["down"], cand_out["down"], top_k), 4),
        "ref_n_up_down": [len(ref_out["up"]), len(ref_out["down"])],
        "cand_n_up_down": [len(cand_out["up"]), len(cand_out["down"])],
    }
