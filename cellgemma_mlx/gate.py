"""Correctness and parity gate comparing candidate logits/tokens against stock BF16 reference.

Implements the two-reference BF16 parity model:
- Candidate vs same-batch-class stock reference: bit-exact where reduction order matches.
- Class reference vs B=1 golden: calibrated BF16 reorder envelope with bug discriminators
  (top64_max_abs_diff, max_tv, margin-aware top-1, KL drift slope, lane symmetry).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class LogitParityMetrics:
    num_positions: int
    vocab_size: int
    bit_exact: bool
    max_abs_diff: float
    mean_abs_diff: float
    top64_max_abs_diff: float
    max_rel_l2: float
    mean_kl: float
    max_kl: float
    max_tv: float
    kl_drift_slope: float
    top1_agree_rate: float
    high_margin_top1_flips: int
    max_flipped_margin: float
    top64_jaccard_min: float
    top64_exact_set_rate: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class GateThresholds:
    """Lossless BF16 reorder gate thresholds (override with Tier-0 calibrated envelope)."""
    max_abs_diff: float = 0.375
    top64_max_abs_diff: float = 0.25
    mean_abs_diff: float = 0.05
    max_rel_l2: float = 3e-3
    mean_kl: float = 2e-4
    max_kl: float = 1e-3
    max_tv: float = 1e-2
    min_top1_agree: float = 0.995
    max_high_margin_flips: int = 0
    high_margin_cutoff: float = 0.25
    min_top64_jaccard: float = 0.90


BIT_EXACT_THRESHOLDS = GateThresholds(
    max_abs_diff=0.0,
    top64_max_abs_diff=0.0,
    mean_abs_diff=0.0,
    max_rel_l2=0.0,
    mean_kl=0.0,
    max_kl=0.0,
    max_tv=0.0,
    min_top1_agree=1.0,
    max_high_margin_flips=0,
    high_margin_cutoff=0.0,
    min_top64_jaccard=1.0,
)


def _log_softmax_fp32(x: np.ndarray) -> np.ndarray:
    x32 = x.astype(np.float32, copy=False)
    m = np.max(x32, axis=-1, keepdims=True)
    shifted = x32 - m
    lse = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return shifted - lse


def compare_logits(
    ref_logits: np.ndarray,
    cand_logits: np.ndarray,
    high_margin_cutoff: float = 0.25,
) -> LogitParityMetrics:
    """Compare [N, V] reference and candidate logits in FP32."""
    ref = np.asarray(ref_logits)
    cand = np.asarray(cand_logits)
    if ref.shape != cand.shape:
        raise ValueError(f"Shape mismatch: ref={ref.shape} vs cand={cand.shape}")
    if ref.ndim == 1:
        ref = ref[None, :]
        cand = cand[None, :]
    if ref.ndim != 2:
        raise ValueError(f"Expected 1D or 2D logits, got shape {ref.shape}")

    n_pos, vocab = ref.shape
    bit_exact = bool(ref.dtype == cand.dtype and np.array_equal(ref, cand))

    r32 = ref.astype(np.float32, copy=False)
    c32 = cand.astype(np.float32, copy=False)
    if not np.all(np.isfinite(c32)):
        raise ValueError("Candidate logits contain NaN or Inf")

    diff = np.abs(r32 - c32)
    max_abs = float(diff.max()) if diff.size else 0.0
    mean_abs = float(diff.mean()) if diff.size else 0.0

    # Per-position relative L2
    num_l2 = np.linalg.norm(r32 - c32, axis=-1)
    den_l2 = np.maximum(np.linalg.norm(r32, axis=-1), 1e-12)
    max_rel_l2 = float(np.max(num_l2 / den_l2))

    # Per-position KL(ref || cand) and Total Variation 0.5 * L1(p, q)
    log_p = _log_softmax_fp32(r32)
    log_q = _log_softmax_fp32(c32)
    p = np.exp(log_p)
    q = np.exp(log_q)
    kl = np.maximum(np.sum(p * (log_p - log_q), axis=-1), 0.0)
    tv = 0.5 * np.sum(np.abs(p - q), axis=-1)
    mean_kl = float(np.mean(kl))
    max_kl = float(np.max(kl))
    max_tv = float(np.max(tv))

    # Linear drift slope of KL over positions (detects slow KV corruption)
    if n_pos >= 3:
        t = np.arange(n_pos, dtype=np.float64)
        t_c = t - t.mean()
        denom = float(np.dot(t_c, t_c))
        kl_slope = float(np.dot(t_c, kl.astype(np.float64) - float(kl.mean())) / denom) if denom > 0 else 0.0
    else:
        kl_slope = 0.0

    # Margin-aware Top-1 agreement (lowest-ID tie-break matching np.argmax)
    top2_idx = np.argpartition(r32, -2, axis=-1)[:, -2:]
    row_idx = np.arange(n_pos)[:, None]
    top2_vals = r32[row_idx, top2_idx]
    ref_top1 = np.argmax(r32, axis=-1)
    ref_margin = np.abs(top2_vals[:, 0] - top2_vals[:, 1])

    cand_top1 = np.argmax(c32, axis=-1)
    disagree = ref_top1 != cand_top1
    top1_agree = float(np.mean(~disagree))
    flipped_margins = ref_margin[disagree]
    max_flipped_margin = float(flipped_margins.max()) if flipped_margins.size else 0.0
    high_margin_flips = int(np.sum(flipped_margins >= high_margin_cutoff))

    # Top-64 max abs diff and set Jaccard (matches CellGemma top_k=64)
    k = min(64, vocab)
    ref_top_k = np.argpartition(r32, -k, axis=-1)[:, -k:]
    cand_top_k = np.argpartition(c32, -k, axis=-1)[:, -k:]
    top64_diffs = np.abs(r32[row_idx, ref_top_k] - c32[row_idx, ref_top_k])
    top64_max_abs = float(top64_diffs.max()) if top64_diffs.size else 0.0

    jaccards = []
    exact_sets = 0
    for i in range(n_pos):
        s_ref = set(ref_top_k[i].tolist())
        s_cand = set(cand_top_k[i].tolist())
        inter = len(s_ref & s_cand)
        union = len(s_ref | s_cand)
        jaccards.append(inter / union if union else 1.0)
        if s_ref == s_cand:
            exact_sets += 1

    return LogitParityMetrics(
        num_positions=n_pos,
        vocab_size=vocab,
        bit_exact=bit_exact,
        max_abs_diff=max_abs,
        mean_abs_diff=mean_abs,
        top64_max_abs_diff=top64_max_abs,
        max_rel_l2=max_rel_l2,
        mean_kl=mean_kl,
        max_kl=max_kl,
        max_tv=max_tv,
        kl_drift_slope=kl_slope,
        top1_agree_rate=top1_agree,
        high_margin_top1_flips=high_margin_flips,
        max_flipped_margin=max_flipped_margin,
        top64_jaccard_min=float(min(jaccards)) if jaccards else 1.0,
        top64_exact_set_rate=exact_sets / n_pos if n_pos else 1.0,
    )


def compare_greedy_tokens(ref_ids: Sequence[int], cand_ids: Sequence[int]) -> dict:
    """Compare two greedy token ID trajectories."""
    n = min(len(ref_ids), len(cand_ids))
    first_mismatch = None
    for i in range(n):
        if int(ref_ids[i]) != int(cand_ids[i]):
            first_mismatch = i
            break
    exact_match = (len(ref_ids) == len(cand_ids)) and (first_mismatch is None)
    exact_prefix = n if first_mismatch is None else first_mismatch
    return {
        "ref_len": len(ref_ids),
        "cand_len": len(cand_ids),
        "exact_match": exact_match,
        "exact_prefix_tokens": exact_prefix,
        "first_mismatch_pos": first_mismatch,
        "ref_tok_at_mismatch": int(ref_ids[first_mismatch]) if first_mismatch is not None else None,
        "cand_tok_at_mismatch": int(cand_ids[first_mismatch]) if first_mismatch is not None else None,
    }


def check_lane_symmetry(batch_logits: np.ndarray) -> tuple[bool, float]:
    """Verify [B, ...] identical lanes are bit-exact equal to lane 0."""
    arr = np.asarray(batch_logits)
    if arr.shape[0] <= 1:
        return True, 0.0
    max_diff = float(np.max(np.abs(arr.astype(np.float32) - arr[0:1].astype(np.float32))))
    bit_eq = bool(np.all(arr == arr[0:1]))
    return bit_eq, max_diff


def evaluate_gate(
    metrics: LogitParityMetrics,
    thresholds: GateThresholds = GateThresholds(),
) -> tuple[bool, list[str]]:
    """Return (passed, failure_reasons)."""
    failures: list[str] = []
    if metrics.max_abs_diff > thresholds.max_abs_diff:
        failures.append(f"max_abs_diff={metrics.max_abs_diff:.6g} > {thresholds.max_abs_diff}")
    if metrics.top64_max_abs_diff > thresholds.top64_max_abs_diff:
        failures.append(f"top64_max_abs_diff={metrics.top64_max_abs_diff:.6g} > {thresholds.top64_max_abs_diff}")
    if metrics.mean_abs_diff > thresholds.mean_abs_diff:
        failures.append(f"mean_abs_diff={metrics.mean_abs_diff:.6g} > {thresholds.mean_abs_diff}")
    if metrics.max_rel_l2 > thresholds.max_rel_l2:
        failures.append(f"max_rel_l2={metrics.max_rel_l2:.6g} > {thresholds.max_rel_l2}")
    if metrics.mean_kl > thresholds.mean_kl:
        failures.append(f"mean_kl={metrics.mean_kl:.6g} > {thresholds.mean_kl}")
    if metrics.max_kl > thresholds.max_kl:
        failures.append(f"max_kl={metrics.max_kl:.6g} > {thresholds.max_kl}")
    if metrics.max_tv > thresholds.max_tv:
        failures.append(f"max_tv={metrics.max_tv:.6g} > {thresholds.max_tv}")
    if metrics.top1_agree_rate < thresholds.min_top1_agree:
        failures.append(f"top1_agree_rate={metrics.top1_agree_rate:.6g} < {thresholds.min_top1_agree}")
    if metrics.high_margin_top1_flips > thresholds.max_high_margin_flips:
        failures.append(
            f"high_margin_top1_flips={metrics.high_margin_top1_flips} > {thresholds.max_high_margin_flips} "
            f"(max_flipped_margin={metrics.max_flipped_margin:.4g})"
        )
    if metrics.top64_jaccard_min < thresholds.min_top64_jaccard:
        failures.append(f"top64_jaccard_min={metrics.top64_jaccard_min:.6g} < {thresholds.min_top64_jaccard}")
    return (len(failures) == 0), failures
