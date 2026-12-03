"""Exact 19,887-token output vocabulary tables for CellGemma (Secondary Track S1 — strictly separated).

Verified directly against google/cellgemma-e4b (local download directory)/{kg_sentences.json,tokenizer.json}:
- All 19,881 HGNC protein-coding genes in kg_sentences.json are single tokens:
    * 19,721 in the added gene block (>= 262,144)
    * 160 in Gemma 4's base vocabulary (< 262,144, e.g. MET, APP, TF, GAL, AR, ERG, ADA, SON)
- Combined with the 6 sign & stop tokens {1, 106, 753, 900, 236772, 236862}, those 19,887 tokens
  (7.05% of the 282,240 vocabulary) cut the tied LM head from 1,445.1 MB to 101.8 MB (14.2x)
  while capturing 99.9988%-99.99999% of probability mass on canonical CellGemma prompts.

NOTE: This is a Secondary Track (constrained/lossy) artifact and is NEVER used by the primary
lossless BF16 track without explicit opt-in and downstream validation.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cellgemma_mlx.prompts import DEFAULT_MODEL_DIR

SIGN_AND_STOP_IDS: tuple[int, ...] = (
    1,       # <eos>
    106,     # <turn|>
    753,     # ▁-
    900,     # ▁+
    236772,  # -
    236862,  # +
)
STOP_IDS: tuple[int, ...] = (1, 106)


@dataclass(frozen=True)
class CompactVocabTable:
    """Bidirectional index tables between compact output IDs and full 282,240 vocab IDs."""

    full_vocab_size: int
    compact_to_full: np.ndarray       # int32 [19887], sorted ascending
    gene_phase_to_full: np.ndarray    # int32 [19883] = 19,881 genes + <eos> + <turn|>
    sign_phase_to_full: np.ndarray    # int32 [6] = signs + <eos> + <turn|>
    base_vocab_gene_count: int        # 160 genes with token_id < 262144
    added_vocab_gene_count: int       # 19,721 genes with token_id >= 262144

    @property
    def compact_size(self) -> int:
        return int(self.compact_to_full.shape[0])

    @property
    def lm_head_bytes_bf16(self) -> int:
        return self.compact_size * 2560 * 2


def build_compact_vocab(model_dir: Path = DEFAULT_MODEL_DIR) -> CompactVocabTable:
    """Build exact 19,887-token output tables purely on CPU from tokenizer.json + kg_sentences.json."""
    tok_json = json.loads((model_dir / "tokenizer.json").read_text(encoding="utf-8"))
    kg = json.loads((model_dir / "kg_sentences.json").read_text(encoding="utf-8"))

    tok_map: dict[str, int] = dict(tok_json["model"]["vocab"])
    for entry in tok_json.get("added_tokens", []):
        tok_map[entry["content"]] = int(entry["id"])

    full_vocab_size = len(tok_json["model"]["vocab"])
    gene_ids: list[int] = []
    missing: list[str] = []
    for gene_sym in kg.keys():
        tid = tok_map.get(gene_sym)
        if tid is None:
            missing.append(gene_sym)
        else:
            gene_ids.append(int(tid))

    if missing:
        raise ValueError(f"{len(missing)} HGNC genes in kg_sentences.json missing single-token IDs: {missing[:10]}")

    gene_ids_unique = sorted(set(gene_ids))
    base_count = sum(1 for tid in gene_ids_unique if tid < 262144)
    added_count = sum(1 for tid in gene_ids_unique if tid >= 262144)

    compact_sorted = np.array(sorted(set(gene_ids_unique) | set(SIGN_AND_STOP_IDS)), dtype=np.int32)
    gene_phase = np.array(sorted(set(gene_ids_unique) | set(STOP_IDS)), dtype=np.int32)
    sign_phase = np.array(sorted(SIGN_AND_STOP_IDS), dtype=np.int32)

    return CompactVocabTable(
        full_vocab_size=full_vocab_size,
        compact_to_full=compact_sorted,
        gene_phase_to_full=gene_phase,
        sign_phase_to_full=sign_phase,
        base_vocab_gene_count=base_count,
        added_vocab_gene_count=added_count,
    )


def evaluate_restricted_logits_cpu(
    full_logits_fp32: np.ndarray,
    allowed_ids: np.ndarray,
) -> dict[str, float]:
    """Pure-CPU OOV mass & KL(p_full || p_restricted) check on [N, V] FP32 reference logits."""
    arr = np.asarray(full_logits_fp32, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    n_pos, vocab = arr.shape
    mask = np.zeros(vocab, dtype=bool)
    mask[allowed_ids] = True

    oov_masses: list[float] = []
    kls: list[float] = []
    top1_hits = 0
    for i in range(n_pos):
        x = arr[i]
        m = float(np.max(x))
        e = np.exp(x - m)
        p = e / float(np.sum(e))
        p_in = float(np.sum(p[mask]))
        oov_masses.append(max(0.0, 1.0 - p_in))
        kls.append(max(0.0, float(-np.log(max(p_in, 1e-30)))))
        if mask[int(np.argmax(x))]:
            top1_hits += 1
    return {
        "n_positions": n_pos,
        "max_oov_mass": max(oov_masses),
        "mean_oov_mass": float(np.mean(oov_masses)),
        "max_kl": max(kls),
        "mean_kl": float(np.mean(kls)),
        "top1_in_set_rate": top1_hits / n_pos if n_pos else 1.0,
    }
