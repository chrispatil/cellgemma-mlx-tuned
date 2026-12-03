"""Exact lossless L=2 adaptive sign-token speculative decoding for CellGemma (gemma4_text).

Exploits CellGemma's verified 2-token output structure ([sign_token, gene_token], strictly
alternating ' +' (900) and ' -' (753) until one side finishes, then repeating the remaining sign).

Mathematical exactness:
- After a gene/value token y_t, predict a single sign token s* using a 2-state adaptive rule.
- Forward L=2 causal input [y_t, s*] in ONE forward pass (reading 9.39 GB weights ONCE for 2 tokens).
- Sample tok0 from position 0's EXACT full-vocab target distribution p(· | ..., y_t).
  - If tok0 == s* and tok0 not in eos_ids: ACCEPT BOTH! Sample tok1 from position 1's EXACT
    target distribution p(· | ..., y_t, s*), emit [tok0, tok1], keep KV offset +2.
  - Otherwise (sign transition, EOS, or any off-grammar token): rollback all 24 KV caches by
    exactly 1 token (preserving RotatingKVCache window order!), emit [tok0] only.
- Because the draft is deterministic (q = delta(s*)) and tok0 is drawn from exact p0, the joint
  distribution of emitted tokens is 100% mathematically identical to sequential L=1 decoding
  for both greedy (temp=0.0) and stochastic (temp=0.7, top_p=0.95, top_k=64) sampling.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

import mlx.core as mx
from mlx_lm.models.cache import KVCache, RotatingKVCache

from cellgemma_mlx.fused_model import SharedPrefixFullCache

SIGN_PLUS_FIRST = 236862   # '+'
SIGN_MINUS_FIRST = 236772  # '-'
SIGN_PLUS_SPACE = 900      # '▁+'
SIGN_MINUS_SPACE = 753     # '▁-'
SIGN_TOKENS = frozenset({SIGN_PLUS_FIRST, SIGN_MINUS_FIRST, SIGN_PLUS_SPACE, SIGN_MINUS_SPACE})


@dataclass
class SpecStats:
    total_tokens: int = 0
    forward_passes: int = 0
    spec_attempts: int = 0
    spec_accepts: int = 0
    spec_rejects: int = 0

    @property
    def tokens_per_pass(self) -> float:
        return self.total_tokens / self.forward_passes if self.forward_passes else 0.0

    @property
    def accept_rate(self) -> float:
        return self.spec_accepts / self.spec_attempts if self.spec_attempts else 0.0


class AdaptiveSignPredictor:
    """Zero-cost 2-state adaptive predictor for the next sign token after a gene token."""

    def __init__(self):
        self.last_sign: Optional[int] = None
        self.prev_sign: Optional[int] = None
        self.last_was_sign: bool = False

    def observe(self, tok: int) -> None:
        if tok in SIGN_TOKENS:
            self.prev_sign = self.last_sign
            self.last_sign = SIGN_PLUS_SPACE if tok in (SIGN_PLUS_FIRST, SIGN_PLUS_SPACE) else SIGN_MINUS_SPACE
            self.last_was_sign = True
        else:
            self.last_was_sign = False

    def predict_next_sign(self) -> Optional[int]:
        """Return predicted sign token ID when the next position expects a sign, else None."""
        if self.last_was_sign or self.last_sign is None:
            return None
        if self.prev_sign is None:
            # After first pair (+GENE or -GENE), predict the opposite sign
            return SIGN_MINUS_SPACE if self.last_sign == SIGN_PLUS_SPACE else SIGN_PLUS_SPACE
        if self.prev_sign != self.last_sign:
            # Alternating mode: flip sign
            return SIGN_MINUS_SPACE if self.last_sign == SIGN_PLUS_SPACE else SIGN_PLUS_SPACE
        # Single-sign tail mode: repeat current sign
        return self.last_sign


def commit_spec_accept(caches: Sequence[Any]) -> None:
    """After an accepted L=2 step, trim RotatingKVCache from max_size+1 back to max_size."""
    for c in caches:
        if isinstance(c, RotatingKVCache) and c.keys is not None and c.keys.shape[2] > c.max_size:
            excess = c.keys.shape[2] - c.max_size
            c.keys = c.keys[..., excess:, :]
            c.values = c.values[..., excess:, :]
            c._idx = c.keys.shape[2]


def rollback_spec_reject(caches: Sequence[Any]) -> None:
    """After a rejected L=2 step, roll back exactly the 2nd (unaccepted) token from all 24 caches.

    Verified against mlx_lm RotatingKVCache._update_concat:
    - Before L=2: cache holds <= max_size entries.
    - _update_concat(L=2) computes trim_size = len - max_size + 1, dropping at most 1 oldest
      entry and appending [new0, new1] so keys[..., :-1, :] holds the EXACT max_size entries
      for new0 without losing any valid window entry!
    """
    for c in caches:
        if isinstance(c, KVCache):
            c.offset -= 1
        elif isinstance(c, SharedPrefixFullCache):
            c.rollback(1)
        elif isinstance(c, RotatingKVCache):
            if c.keys is not None and c.keys.shape[2] == c._idx:
                c.keys = c.keys[..., :-1, :]
                c.values = c.values[..., :-1, :]
                c.offset -= 1
                c._idx = c.keys.shape[2]
            else:
                c.offset -= 1
                c._idx -= 1


def generate_speculative_b1(
    forward_fn: Callable[[mx.array, list[Any]], mx.array],
    caches: list[Any],
    first_logits: mx.array,
    *,
    eos_ids: set[int],
    max_tokens: int = 8192,
    sample_fn: Optional[Callable[[mx.array], int]] = None,
) -> tuple[list[int], SpecStats]:
    """Run exact lossless L=2 adaptive sign-speculative decode for B=1.

    Args:
        forward_fn: Callable(tokens [1, L], caches) -> logits [1, L, V].
        caches: 24 prefilled KV caches (already advanced through the full prompt including last token).
        first_logits: [1, V] logits produced by the final prompt token.
        eos_ids: Set of stop token IDs ({1, 106}).
        max_tokens: Maximum number of generated tokens.
        sample_fn: Callable(logits_1d [V]) -> int token id. Defaults to greedy argmax.
    """
    if sample_fn is None:
        sample_fn = lambda lg: int(mx.argmax(lg).item())

    predictor = AdaptiveSignPredictor()
    stats = SpecStats()
    out_ids: list[int] = []

    # Emit token 0 from first_logits (already computed by prefill's final token)
    tok = sample_fn(first_logits[0])
    stats.total_tokens += 1
    if tok in eos_ids:
        return out_ids, stats
    out_ids.append(tok)
    predictor.observe(tok)

    while len(out_ids) < max_tokens:
        pred_sign = predictor.predict_next_sign()
        can_spec = (pred_sign is not None) and (len(out_ids) + 1 < max_tokens)

        if can_spec:
            stats.spec_attempts += 1
            stats.forward_passes += 1
            inp = mx.array([[out_ids[-1], pred_sign]], dtype=mx.int32)
            logits = forward_fn(inp, caches)  # [1, 2, V]
            mx.eval(logits)

            tok0 = sample_fn(logits[0, 0])
            if tok0 == pred_sign and tok0 not in eos_ids:
                # Exact hit! Commit both tokens and sample tok1 from position 1's verified logits
                stats.spec_accepts += 1
                commit_spec_accept(caches)
                out_ids.append(tok0)
                predictor.observe(tok0)
                stats.total_tokens += 1

                tok1 = sample_fn(logits[0, 1])
                stats.total_tokens += 1
                if tok1 in eos_ids:
                    break
                out_ids.append(tok1)
                predictor.observe(tok1)
            else:
                # Exact miss (transition or EOS): roll back 1 token from all 24 caches
                stats.spec_rejects += 1
                rollback_spec_reject(caches)
                stats.total_tokens += 1
                if tok0 in eos_ids:
                    break
                out_ids.append(tok0)
                predictor.observe(tok0)
        else:
            stats.forward_passes += 1
            inp = mx.array([[out_ids[-1]]], dtype=mx.int32)
            logits = forward_fn(inp, caches)  # [1, 1, V]
            mx.eval(logits)
            tok0 = sample_fn(logits[0, 0])
            stats.total_tokens += 1
            if tok0 in eos_ids:
                break
            out_ids.append(tok0)
            predictor.observe(tok0)

    return out_ids, stats
