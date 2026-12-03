"""Production Stage-1 inference API for CellGemma (`google/cellgemma-e4b`) on Apple Silicon.

Exposes all three verified workload regimes (defaulting to 100% lossless BF16, with opt-in S1
exact 19,887-token compact LM head):
  - `generate_single(...)`:  B=1 fused weights + L=2 lossless sign-speculative decode + fused Metal sampler
  - `generate_repeats(...)`: Multi-repeat shared-prefill + RingL2Cache + l2_spec_attn + thin_gemm v2 + sampler_metal
  - `generate_screen(...)`:  Workload #2 distinct-prompt fixed-slot continuous batching (FixedSlotKVCache + slot_attn + thin_gemm v2)
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional, Sequence

import mlx.core as mx
import mlx_lm

from cellgemma_mlx.batched_decode import MultiRepeatResult, generate_multi_repeat
from cellgemma_mlx.continuous_batch import CompletedRequest, ScreeningRequest
from cellgemma_mlx.fast_l2_runner import generate_fast_multi_repeat
from cellgemma_mlx.fused_model import FusedGemma4Model
from cellgemma_mlx.sampler_metal import _filtered_logits, fused_greedy_argmax
from cellgemma_mlx.screening_runner import run_screening_batch
from cellgemma_mlx.sign_speculate import SpecStats, generate_speculative_b1
from cellgemma_mlx.thin_gemm import smart_linear
from cellgemma_mlx.vocab_subset import build_compact_vocab
from cellgemma_mlx.prompts import DEFAULT_MODEL_DIR, format_gemma4_turn


class TunedCellGemmaRunner:
    """Verified tuned Stage-1 runner for google/cellgemma-e4b on Apple Silicon."""

    def __init__(self, model_dir: Path | str = DEFAULT_MODEL_DIR, *, set_wired_limit: bool = True):
        """Initialize the tuned Stage-1 runner from a local `google/cellgemma-e4b` directory."""
        self.model_dir = Path(model_dir)
        self._old_wired = None
        if set_wired_limit:
            try:
                info = mx.device_info()
                max_rec = int(info.get("max_recommended_working_set_size", 0))
                if max_rec > 0:
                    self._old_wired = mx.set_wired_limit(max_rec)
            except Exception:
                pass
        stock_model, self.tokenizer = mlx_lm.load(str(self.model_dir))
        self.fused = FusedGemma4Model(stock_model, fuse_weights=True, use_micro_fusions=False)
        self.eot_id = self.tokenizer._tokenizer.convert_tokens_to_ids("<turn|>")
        self.eos_ids = set(self.tokenizer.eos_token_ids) | {self.eot_id}
        self.softcap = float(self.fused.final_logit_softcapping or 30.0)
        self._compact_w: Optional[mx.array] = None
        self._compact_to_full: Optional[list[int]] = None

    def _ensure_compact_head(self) -> tuple[mx.array, list[int]]:
        if self._compact_w is None:
            tbl = build_compact_vocab(self.model_dir)
            c2f = tbl.compact_to_full
            self._compact_w = self.fused.inner.embed_tokens.weight[mx.array(c2f, dtype=mx.int32)]
            mx.eval(self._compact_w)
            self._compact_to_full = c2f.tolist()
        return self._compact_w, self._compact_to_full  # type: ignore[return-value]

    def close(self) -> None:
        if self._old_wired is not None:
            mx.synchronize()
            mx.set_wired_limit(self._old_wired)
            self._old_wired = None

    def encode_prompt(self, prompt: str, *, already_formatted: bool = False) -> list[int]:
        text = prompt if already_formatted else format_gemma4_turn(prompt)
        return self.tokenizer._tokenizer.encode(text, add_special_tokens=False)

    def decode_tokens(self, token_ids: Sequence[int]) -> str:
        return self.tokenizer._tokenizer.decode(list(token_ids), skip_special_tokens=True).strip()

    def generate_single(
        self,
        prompt: str,
        *,
        temperature: float = 0.0,
        top_p: float = 0.95,
        top_k: int = 64,
        max_new_tokens: int = 8192,
        speculate_signs: bool = True,
        compact_vocab: bool = False,
        already_formatted: bool = False,
        seed: int | None = None,
    ) -> tuple[str, list[int], SpecStats]:
        """Single-stream B=1 decode with fused weights, fused Metal sampler, and L=2 lossless sign speculation."""
        if seed is not None:
            mx.random.seed(seed)
        prompt_ids = self.encode_prompt(prompt, already_formatted=already_formatted)
        caches = self.fused.prefill_kv(prompt_ids, prefill_step_size=2048)

        compact_w, c2f = self._ensure_compact_head() if compact_vocab else (None, None)

        def _fwd(inp: mx.array, c_list) -> mx.array:
            if compact_w is None:
                return self.fused.forward_decode(inp, c_list, return_raw_logits=True)
            B, L = inp.shape
            h = self.fused.inner.embed_tokens(inp) * self.fused.inner.embed_scale
            ple = self.fused._ple_inputs(inp, h, max_layers=self.fused.num_layers)
            masks = self.fused._make_masks(h, c_list, self.fused.num_layers)
            inter = [(None, None)] * self.fused.num_layers
            for idx in range(self.fused.num_layers):
                skv, off = inter[self.fused.previous_kvs[idx]]
                h, okv, ooff = self.fused._run_layer(
                    idx, h, masks[idx], c_list[idx] if idx < len(c_list) else None, ple[:, :, idx, :],
                    shared_kv=skv if idx >= self.fused.first_kv_shared else None,
                    offset=off if idx >= self.fused.first_kv_shared else None,
                )
                inter[idx] = (okv, ooff)
            return self.fused.inner.norm(h) @ compact_w.T

        first_raw = _fwd(mx.array([[prompt_ids[-1]]], dtype=mx.int32), caches)[:, -1, :]
        mx.eval(first_raw)

        def _sample_1d(raw_1d: mx.array) -> int:
            raw_2d = raw_1d[None, :]
            if temperature == 0.0:
                tok = fused_greedy_argmax(raw_2d, softcap=self.softcap)
                mx.eval(tok)
                idx_out = int(tok[0].item())
            else:
                ids, filt_lp = _filtered_logits(
                    raw_2d, temp=temperature, top_p=top_p, top_k=top_k, softcap=self.softcap, exact_stock_bf16=True
                )
                choice = mx.random.categorical(filt_lp * (1.0 / temperature))
                tok = ids[0, choice[0]]
                mx.eval(tok)
                idx_out = int(tok.item())
            return c2f[idx_out] if c2f is not None else idx_out

        if speculate_signs:
            tok_ids, stats = generate_speculative_b1(
                _fwd, caches, first_raw, eos_ids=self.eos_ids, max_tokens=max_new_tokens, sample_fn=_sample_1d
            )
        else:
            stats = SpecStats()
            tok_ids = []
            tok = _sample_1d(first_raw[0])
            stats.total_tokens += 1
            while tok not in self.eos_ids and len(tok_ids) < max_new_tokens:
                tok_ids.append(tok)
                if len(tok_ids) >= max_new_tokens:
                    break
                stats.forward_passes += 1
                raw = _fwd(mx.array([[tok]], dtype=mx.int32), caches)[:, -1, :]
                mx.eval(raw)
                tok = _sample_1d(raw[0])
                stats.total_tokens += 1
        return self.decode_tokens(tok_ids), tok_ids, stats

    def generate_repeats(
        self,
        prompt: str,
        *,
        num_repeats: int = 10,
        temperature: float = 0.7,
        top_p: float = 0.95,
        top_k: int = 64,
        max_new_tokens: int = 8192,
        seed: int = 42,
        cache_mode: Literal["ring_l2", "copied", "shared_prefix"] = "ring_l2",
        speculate_signs: bool = True,
        compact_vocab: bool = False,
        already_formatted: bool = False,
    ) -> tuple[list[str], MultiRepeatResult]:
        """Prefill once and batch-decode `num_repeats` independent trajectories.

        Default `cache_mode="ring_l2"` uses our fastest verified path: RingL2Cache + l2_spec_attn
        + thin_gemm v2 + vectorized sampler_metal (~343 e2e / ~363 decode agg tok/s lossless at B=10!).
        """
        prompt_ids = self.encode_prompt(prompt, already_formatted=already_formatted)
        if cache_mode == "ring_l2" and speculate_signs and num_repeats >= 2:
            compact_w, c2f = self._ensure_compact_head() if compact_vocab else (None, None)
            seqs, stats = generate_fast_multi_repeat(
                self.fused,
                prompt_ids,
                num_repeats=num_repeats,
                max_tokens=max_new_tokens,
                eos_ids=self.eos_ids,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                seed=seed,
                use_native_window=True,
                compact_w=compact_w,
                compact_to_full=c2f,
            )
            reasons = ["length" if len(s) >= max_new_tokens else "stop" for s in seqs]
            res = MultiRepeatResult(
                sequences=seqs,
                finish_reasons=reasons,
                batch_size=num_repeats,
                cache_mode="ring_l2",
                speculate_signs=True,
                spec_stats=stats,
                total_generated_tokens=stats.total_tokens,
            )
            return [self.decode_tokens(s) for s in seqs], res

        prev_lfn = self.fused.linear_fn
        self.fused.linear_fn = smart_linear
        try:
            res = generate_multi_repeat(
                self.fused,
                prompt_ids,
                num_repeats=num_repeats,
                max_tokens=max_new_tokens,
                eos_ids=self.eos_ids,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                seed=seed,
                cache_mode="shared_prefix" if cache_mode == "shared_prefix" else "copied",
                speculate_signs=speculate_signs,
                use_fused_sampler=True,
            )
            return [self.decode_tokens(s) for s in res.sequences], res
        finally:
            self.fused.linear_fn = prev_lfn

    def generate_screen(
        self,
        prompts: Sequence[str],
        *,
        B_max: int = 24,
        S_max: int = 8192,
        max_new_tokens: int = 1024,
        temperature: float = 0.7,
        top_p: float = 0.95,
        top_k: int = 64,
        base_seed: int = 42,
        watermark: float = 0.75,
        sort_by_length: bool = True,
        already_formatted: bool = False,
    ) -> tuple[list[str], list[CompletedRequest], object]:
        """Run a virtual screen of many distinct prompts through FixedSlotKVCache + slot_attn + thin_gemm v2."""
        reqs = [
            ScreeningRequest(
                request_id=i,
                prompt_ids=self.encode_prompt(p, already_formatted=already_formatted),
                max_tokens=max_new_tokens,
                seed=base_seed + i,
            )
            for i, p in enumerate(prompts)
        ]
        prev_lfn = self.fused.linear_fn
        self.fused.linear_fn = smart_linear
        try:
            completed, tel = run_screening_batch(
                self.fused,
                reqs,
                B_max=min(B_max, max(1, len(reqs))),
                S_max=S_max,
                watermark=watermark,
                sort_by_length=sort_by_length,
                eos_ids=self.eos_ids,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                use_native_window=True,
            )
        finally:
            self.fused.linear_fn = prev_lfn
        by_id = {c.request_id: c for c in completed}
        ordered = [by_id[i] for i in range(len(prompts))]
        texts = [self.decode_tokens(c.generated_tokens) for c in ordered]
        return texts, ordered, tel
