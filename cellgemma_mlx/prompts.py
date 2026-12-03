"""Deterministic CellGemma prompt builders (read-only access to a local CellGemma download directoryweights)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

import os

DEFAULT_MODEL_DIR = Path(
    os.environ.get("CELLGEMMA_MODEL_DIR", "./weights/cellgemma-e4b")
)

PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)


@dataclass(frozen=True)
class PromptCase:
    name: str
    dataset: str
    cell_idx: int
    prompt_text: str
    formatted_text: str
    top_k_genes: int


def format_gemma4_turn(prompt: str) -> str:
    return f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"


def _load_json(model_dir: Path, rel: str):
    with open(model_dir / rel, encoding="utf-8") as f:
        return json.load(f)


def _top_genes(v: np.ndarray, genes: list[str], k: int) -> str:
    ranked = [genes[i] for i in np.argsort(v)[::-1] if v[i] > 0]
    return " ".join(ranked[:k])


def build_prompt_case(
    name: str,
    dataset: str,
    perturbation_text: str,
    cell_idx: int = 0,
    top_k_genes: int = 1000,
    model_dir: Path = DEFAULT_MODEL_DIR,
) -> PromptCase:
    controls_all = _load_json(model_dir, "controls_sample.json")
    mean_deltas = _load_json(model_dir, f"decoders/{dataset}/mean_delta_global.json")

    controls = controls_all[dataset]
    genes = [g.upper() for g in controls["genes"]]
    ctrl_expr = np.array(controls["cells"][cell_idx]["expression"], dtype=np.float32)
    mean_map = {k.upper(): float(v) for k, v in mean_deltas.items()}
    mean_vec = np.array([mean_map[g] for g in genes], dtype=np.float32)
    baseline = np.maximum(0.0, ctrl_expr + mean_vec)

    prompt = (
        f"{PREAMBLE}\n\n{perturbation_text}\n\n"
        f"Source: {_top_genes(ctrl_expr, genes, k=top_k_genes)}\n\n"
        f"Mean Global prediction: {_top_genes(baseline, genes, k=top_k_genes)}\n"
        "Target: "
    )
    return PromptCase(
        name=name,
        dataset=dataset,
        cell_idx=cell_idx,
        prompt_text=prompt,
        formatted_text=format_gemma4_turn(prompt),
        top_k_genes=top_k_genes,
    )


def standard_cases(model_dir: Path = DEFAULT_MODEL_DIR) -> dict[str, PromptCase]:
    """Return canonical full-length and compact gate cases."""
    kg = _load_json(model_dir, "kg_sentences.json")
    pano_pert = (
        "Drug name: Panobinostat\n"
        "Drug SMILES: Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1\n"
        "Concentration: 0.5 uM"
    )
    myc_pert = f"Gene knockdown: {kg['MYC'].strip()}"
    tp53_pert = f"Gene knockdown: {kg['TP53'].strip()}"

    return {
        # Full canonical workload cases (~4.1k-4.5k tokens)
        "panobinostat_tahoe": build_prompt_case(
            "panobinostat_tahoe", "tahoe", pano_pert, cell_idx=0, top_k_genes=1000, model_dir=model_dir
        ),
        "myc_kd_k562": build_prompt_case(
            "myc_kd_k562", "k562", myc_pert, cell_idx=0, top_k_genes=1000, model_dir=model_dir
        ),
        "tp53_kd_k562": build_prompt_case(
            "tp53_kd_k562", "k562", tp53_pert, cell_idx=0, top_k_genes=1000, model_dir=model_dir
        ),
        # Compact cases for fast correctness gating (~300 and ~700 tokens, straddling sliding_window=512)
        "pano_short_256": build_prompt_case(
            "pano_short_256", "tahoe", pano_pert, cell_idx=0, top_k_genes=45, model_dir=model_dir
        ),
        "pano_window_700": build_prompt_case(
            "pano_window_700", "tahoe", pano_pert, cell_idx=0, top_k_genes=150, model_dir=model_dir
        ),
    }


def parse_residual_genes(text: str) -> tuple[list[str], list[str]]:
    tokens = text.split()
    up = [t[1:].upper() for t in tokens if t.startswith("+") and len(t) > 1]
    down = [t[1:].upper() for t in tokens if t.startswith("-") and len(t) > 1]
    return up, down
