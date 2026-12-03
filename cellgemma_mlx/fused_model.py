"""Tuned MLX wrapper for gemma4_text BF16 on Apple Silicon.

Lossless optimizations implemented here (all parity-gated against stock mlx-lm BF16):
- Load-time weight concatenation:
  - 42 layers: gate_proj + up_proj -> gate_up_proj [20480, 2560] (frees originals layer-by-layer)
  - 24 producer layers: q_proj + k_proj + v_proj -> qkv_proj (frees originals layer-by-layer)
- Explicit 24-layer prefill_kv():
  - Slices embed_tokens_per_layer & per_layer_model_projection to layers 0..23 (43% less PLE prefill work)
  - Explicitly stops at layer 23 (zero dead layers 24..41 or lm_head graph during prefill chunks)
  - Optional native mlx window_size=512 SDPA toggle
- Compiled elementwise/norm/PLE helpers (mx.compile with shapeless=True)
- Optional raw pre-softcap logit output for single-pass fused Metal sampling
- Optional 6-checkpoint layer-tap probe dict for surgical parity diagnostics
- Clean shared-prefix + private-suffix full-attention path plugging into engine.cascade_attn
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any, Callable, Optional

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.base import create_attention_mask, scaled_dot_product_attention
from mlx_lm.models.cache import KVCache, RotatingKVCache
from mlx_lm.models.gemma4_text import logit_softcap



@partial(mx.compile, shapeless=True)
def _fused_geglu(gate: mx.array, up: mx.array) -> mx.array:
    return nn.gelu_approx(gate) * up


@partial(mx.compile, shapeless=True)
def _fused_ple_gate_act(gate: mx.array, per_layer_input: mx.array) -> mx.array:
    return nn.gelu_approx(gate) * per_layer_input


@partial(mx.compile, shapeless=True)
def _fused_res_scale(residual: mx.array, x: mx.array, layer_scalar: mx.array) -> mx.array:
    return (residual + x) * layer_scalar


@dataclass
class SharedPrefixFullCache:
    """Immutable shared prefix KV ([1, n_kv_heads, S_prefix, head_dim]) + private per-lane suffix."""

    k_prefix: mx.array  # [1, 2, S_prefix, 512]
    v_prefix: mx.array  # [1, 2, S_prefix, 512]
    k_suffix: mx.array  # [B, 2, cap, 512]
    v_suffix: mx.array  # [B, 2, cap, 512]
    prefix_len: int
    suffix_len: int = 0
    step: int = 256

    @property
    def offset(self) -> int:
        return self.prefix_len + self.suffix_len

    def append_suffix(self, keys: mx.array, values: mx.array) -> tuple[mx.array, mx.array, int]:
        """Append [B, n_kv_heads, L, head_dim] to private suffix, growing in `step` chunks."""
        L = keys.shape[2]
        prev = self.suffix_len
        if prev + L > self.k_suffix.shape[2]:
            B, n_kv, _, hd = keys.shape
            grow = ((L + self.step - 1) // self.step) * self.step
            pad_k = mx.zeros((B, n_kv, grow, hd), dtype=keys.dtype)
            pad_v = mx.zeros((B, n_kv, grow, hd), dtype=values.dtype)
            self.k_suffix = mx.concatenate([self.k_suffix, pad_k], axis=2)
            self.v_suffix = mx.concatenate([self.v_suffix, pad_v], axis=2)
        self.k_suffix[..., prev : prev + L, :] = keys
        self.v_suffix[..., prev : prev + L, :] = values
        self.suffix_len = prev + L
        return self.k_suffix, self.v_suffix, self.suffix_len

    def rollback(self, n: int = 1) -> None:
        self.suffix_len = max(0, self.suffix_len - n)


class FusedGemma4Model:
    """Fused-weight, 24-layer-prefill, cascade-ready wrapper around stock mlx_lm gemma4_text.Model."""

    def __init__(self, stock_model, *, fuse_weights: bool = True, use_micro_fusions: bool = False):
        self.stock_model = stock_model
        self.inner = stock_model.model
        self.args = stock_model.args
        self.num_layers = self.args.num_hidden_layers  # 42
        self.first_kv_shared = self.num_layers - self.args.num_kv_shared_layers  # 24
        self.hidden_size = self.args.hidden_size
        self.ple_dim = self.args.hidden_size_per_layer_input
        self.rms_norm_eps = float(self.args.rms_norm_eps)
        self.final_logit_softcapping = stock_model.final_logit_softcapping
        self.tie_word_embeddings = stock_model.tie_word_embeddings
        self.use_micro_fusions = use_micro_fusions
        self.linear_fn: Optional[Callable[[mx.array, mx.array], mx.array]] = None

        self.previous_kvs = list(self.inner.previous_kvs)
        self.layers = self.inner.layers

        # Fused weight tables (built in-place freeing split weights to avoid RAM spikes)
        self.gate_up_weights: list[Optional[mx.array]] = [None] * self.num_layers
        self.qkv_weights: list[Optional[mx.array]] = [None] * self.num_layers
        self.qkv_splits: list[Optional[tuple[int, int]]] = [None] * self.num_layers
        self.weights_fused = False

        if fuse_weights:
            self._fuse_weights_inplace()

    def _fuse_weights_inplace(self) -> None:
        """Concatenate gate+up (all 42 layers) and q+k+v (24 producer layers) layer-by-layer."""
        for idx, layer in enumerate(self.layers):
            mlp = layer.mlp
            gu = mx.concatenate([mlp.gate_proj.weight, mlp.up_proj.weight], axis=0)
            mx.eval(gu)
            self.gate_up_weights[idx] = gu
            # Free original split tensors so unified memory stays flat
            mlp.gate_proj.weight = mx.zeros((0,), dtype=gu.dtype)
            mlp.up_proj.weight = mx.zeros((0,), dtype=gu.dtype)

            attn = layer.self_attn
            if attn.has_kv and not attn.use_k_eq_v:
                q_dim = attn.n_heads * attn.head_dim
                kv_dim = attn.n_kv_heads * attn.head_dim
                qkv = mx.concatenate(
                    [attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight], axis=0
                )
                mx.eval(qkv)
                self.qkv_weights[idx] = qkv
                self.qkv_splits[idx] = (q_dim, q_dim + kv_dim)
                attn.q_proj.weight = mx.zeros((0,), dtype=qkv.dtype)
                attn.k_proj.weight = mx.zeros((0,), dtype=qkv.dtype)
                attn.v_proj.weight = mx.zeros((0,), dtype=qkv.dtype)
        mx.clear_cache()
        self.weights_fused = True

    def make_cache(self) -> list[Any]:
        return self.stock_model.make_cache()

    def _ple_inputs(self, inputs: mx.array, h_scaled: mx.array, max_layers: int) -> mx.array:
        """Compute per-layer inputs for layers 0..max_layers-1 (24 during prefill, 42 during decode)."""
        B, L = inputs.shape
        d = self.ple_dim
        if max_layers == self.num_layers:
            ple_emb = self.inner.embed_tokens_per_layer(inputs)
            ple_proj = self.inner.per_layer_model_projection(h_scaled)
        else:
            cols = max_layers * d
            # Slice only the first max_layers * 256 columns — saves 43% FLOPs & memory during prefill
            ple_emb = self.inner.embed_tokens_per_layer.weight[inputs, :cols]
            ple_proj = h_scaled @ self.inner.per_layer_model_projection.weight[:cols, :].T

        ple_emb = (ple_emb * self.inner.embed_tokens_per_layer_scale).reshape(B, L, max_layers, d)
        ple_proj = (ple_proj * self.inner.per_layer_projection_scale).reshape(B, L, max_layers, d)
        ple_proj = self.inner.per_layer_projection_norm(ple_proj)
        return (ple_proj + ple_emb) * self.inner.per_layer_input_scale

    def _run_layer(
        self,
        idx: int,
        h: mx.array,
        mask: Any,
        cache: Any,
        per_layer_input: mx.array,
        shared_kv: Optional[tuple],
        offset: Any,
        *,
        cascade_fn: Optional[Callable] = None,
        use_native_window: bool = False,
    ) -> tuple[mx.array, Any, Any]:
        layer = self.layers[idx]
        attn = layer.self_attn
        B, L, _ = h.shape

        residual = h
        hn = layer.input_layernorm(h)

        # --- Attention ---
        if shared_kv is not None:
            q = self._mm(hn, attn.q_proj.weight).reshape(B, L, attn.n_heads, attn.head_dim)
            q = attn.q_norm(q).transpose(0, 2, 1, 3)
            q = attn.rope(q, offset=offset)
            if isinstance(shared_kv, SharedPrefixFullCache):
                assert cascade_fn is not None and L == 1
                out = cascade_fn(
                    q,
                    shared_kv.k_prefix,
                    shared_kv.v_prefix,
                    shared_kv.k_suffix,
                    shared_kv.v_suffix,
                    shared_kv.suffix_len,
                    scale=attn.scale,
                )
            else:
                keys, values = shared_kv
                out = scaled_dot_product_attention(
                    q, keys, values, cache=None, scale=attn.scale, mask=mask
                )
            out = out.transpose(0, 2, 1, 3).reshape(B, L, -1)
            attn_out = self._mm(out, attn.o_proj.weight)
            out_kv = shared_kv
        else:
            if self.qkv_weights[idx] is not None:
                w_qkv = self.qkv_weights[idx]
                s1, s2 = self.qkv_splits[idx]
                if L == 1 or self.linear_fn is not None:
                    qkv = self._mm(hn, w_qkv)
                    q = qkv[..., :s1].reshape(B, L, attn.n_heads, attn.head_dim)
                    k = qkv[..., s1:s2].reshape(B, L, attn.n_kv_heads, attn.head_dim)
                    v = qkv[..., s2:].reshape(B, L, attn.n_kv_heads, attn.head_dim)
                else:
                    # Zero-copy row slices preserve exact stock Steel GEMM N-tiling during prefill
                    q = (hn @ w_qkv[:s1].T).reshape(B, L, attn.n_heads, attn.head_dim)
                    k = (hn @ w_qkv[s1:s2].T).reshape(B, L, attn.n_kv_heads, attn.head_dim)
                    v = (hn @ w_qkv[s2:].T).reshape(B, L, attn.n_kv_heads, attn.head_dim)
            else:
                q = attn.q_proj(hn).reshape(B, L, attn.n_heads, attn.head_dim)
                k = attn.k_proj(hn).reshape(B, L, attn.n_kv_heads, attn.head_dim)
                v = k if attn.use_k_eq_v else attn.v_proj(hn).reshape(B, L, attn.n_kv_heads, attn.head_dim)

            offset = mx.array(cache.offset) if cache is not None else 0
            q = attn.q_norm(q).transpose(0, 2, 1, 3)
            k = attn.k_norm(k).transpose(0, 2, 1, 3)
            v = attn.v_norm(v).transpose(0, 2, 1, 3)

            q = attn.rope(q, offset=offset)
            k = attn.rope(k, offset=offset)

            if isinstance(cache, SharedPrefixFullCache):
                assert cascade_fn is not None and L == 1
                k_suf, v_suf, suf_len = cache.append_suffix(k, v)
                out = cascade_fn(
                    q,
                    cache.k_prefix,
                    cache.v_prefix,
                    k_suf,
                    v_suf,
                    suf_len,
                    scale=attn.scale,
                )
                out_kv = cache
            else:
                if cache is not None:
                    k, v = cache.update_and_fetch(k, v)
                if use_native_window and attn.is_sliding and L > 1:
                    out = mx.fast.scaled_dot_product_attention(
                        q, k, v, scale=attn.scale, mask="causal", window_size=self.inner.window_size
                    )
                else:
                    out = scaled_dot_product_attention(
                        q, k, v, cache=cache, scale=attn.scale, mask=mask
                    )
                out_kv = (k, v)
            out = out.transpose(0, 2, 1, 3).reshape(B, L, -1)
            attn_out = self._mm(out, attn.o_proj.weight)

        h = residual + layer.post_attention_layernorm(attn_out)

        # --- MLP ---
        residual = h
        hn = layer.pre_feedforward_layernorm(h)
        if self.gate_up_weights[idx] is not None:
            w_gu = self.gate_up_weights[idx]
            mid = w_gu.shape[0] // 2
            if L == 1 or self.linear_fn is not None:
                gu = self._mm(hn, w_gu)
                mlp_mid = _fused_geglu(gu[..., :mid], gu[..., mid:])
            else:
                mlp_mid = _fused_geglu(hn @ w_gu[:mid].T, hn @ w_gu[mid:].T)
        else:
            mlp_mid = nn.gelu_approx(layer.mlp.gate_proj(hn)) * layer.mlp.up_proj(hn)
        mlp_out = (
            self._mm(mlp_mid, layer.mlp.down_proj.weight)
            if isinstance(layer.mlp.down_proj, nn.Linear)
            else layer.mlp.down_proj(mlp_mid)
        )
        h = residual + layer.post_feedforward_layernorm(mlp_out)

        # --- PLE gating + layer scalar ---
        residual = h
        gate = layer.per_layer_input_gate(h)
        gate = _fused_ple_gate_act(gate, per_layer_input)
        gate = layer.per_layer_projection(gate)
        gate = layer.post_per_layer_input_norm(gate)
        h = _fused_res_scale(residual, gate, layer.layer_scalar)

        return h, out_kv, offset

    def _make_masks(self, h: mx.array, caches: list[Any], num_layers: int) -> list[Any]:
        mask_map: dict[str, Any] = {}
        masks: list[Any] = []
        for idx in range(num_layers):
            lt = self.layers[idx].layer_type
            if lt not in mask_map:
                c = caches[idx] if idx < len(caches) else None
                if isinstance(c, SharedPrefixFullCache):
                    mask_map[lt] = None
                elif lt == "full_attention":
                    mask_map[lt] = create_attention_mask(h, c)
                else:
                    mask_map[lt] = create_attention_mask(h, c, window_size=self.inner.window_size)
            masks.append(mask_map[lt])
        return masks

    def prefill_kv(
        self,
        prompt_ids: list[int] | mx.array,
        *,
        prefill_step_size: int = 2048,
        caches: Optional[list[Any]] = None,
        use_native_window: bool = False,
    ) -> list[Any]:
        """Explicit 24-layer chunked prefill for tokens 0..N-2 (populates the 24 KV caches only)."""
        if caches is None:
            caches = self.make_cache()
        prompt = mx.array(prompt_ids) if not isinstance(prompt_ids, mx.array) else prompt_ids
        total = int(prompt.shape[0])
        pos = 0
        while total - pos > 1:
            remaining = (total - pos) - 1
            step = min(prefill_step_size, remaining)
            chunk = prompt[pos : pos + step][None]  # [1, step]

            h = self.inner.embed_tokens(chunk) * self.inner.embed_scale
            ple = self._ple_inputs(chunk, h, max_layers=self.first_kv_shared)
            masks = self._make_masks(h, caches, self.first_kv_shared)

            for idx in range(self.first_kv_shared):
                h, _, _ = self._run_layer(
                    idx,
                    h,
                    masks[idx],
                    caches[idx],
                    ple[:, :, idx, :],
                    shared_kv=None,
                    offset=None,
                    use_native_window=use_native_window,
                )
            mx.eval([c.state for c in caches])
            pos += step
        return caches

    def _mm(self, x: mx.array, w: mx.array) -> mx.array:
        if self.linear_fn is not None:
            return self.linear_fn(x, w)
        return x @ w.T

    def forward_decode(
        self,
        tokens: mx.array,
        caches: list[Any],
        *,
        cascade_fn: Optional[Callable] = None,
        return_raw_logits: bool = False,
        layer_taps: Optional[dict[str, mx.array]] = None,
    ) -> mx.array:
        """Full 42-layer forward pass for decode (L=1 or L=2 causal speculative, B>=1)."""
        h = self.inner.embed_tokens(tokens) * self.inner.embed_scale
        ple = self._ple_inputs(tokens, h, max_layers=self.num_layers)
        masks = self._make_masks(h, caches, self.num_layers)

        intermediates: list[tuple[Any, Any]] = [(None, None)] * self.num_layers
        for idx in range(self.num_layers):
            prev_idx = self.previous_kvs[idx]
            shared_kv, offset = intermediates[prev_idx]
            c = caches[idx] if idx < len(caches) else None

            h, out_kv, out_offset = self._run_layer(
                idx,
                h,
                masks[idx],
                c,
                ple[:, :, idx, :],
                shared_kv=shared_kv if idx >= self.first_kv_shared else None,
                offset=offset if idx >= self.first_kv_shared else None,
                cascade_fn=cascade_fn,
            )
            intermediates[idx] = (out_kv, out_offset)

            if layer_taps is not None:
                if idx == 0:
                    layer_taps["l0"] = h
                elif idx == 5:
                    layer_taps["l5"] = h
                elif idx == 22:
                    layer_taps["kv_22"] = out_kv
                elif idx == 23:
                    layer_taps["kv_23"] = out_kv
                elif idx == 24:
                    layer_taps["l24"] = h
                elif idx == 29:
                    layer_taps["l29"] = h
                elif idx == 41:
                    layer_taps["l41"] = h

        h = self.inner.norm(h)
        if self.tie_word_embeddings:
            raw_logits = self._mm(h, self.inner.embed_tokens.weight)
        else:
            raw_logits = self.stock_model.lm_head(h)

        if return_raw_logits or self.final_logit_softcapping is None:
            return raw_logits
        return logit_softcap(self.final_logit_softcapping, raw_logits)

    def fork_shared_prefix_caches(
        self,
        b1_caches: list[Any],
        batch_size: int,
        initial_suffix_cap: int = 256,
    ) -> list[Any]:
        """Fork B=1 prefilled caches into B-lane caches with zero-copy shared prefix for full layers."""
        forked: list[Any] = []
        for idx, c in enumerate(b1_caches):
            if self.layers[idx].layer_type == "full_attention":
                k_pre, v_pre = c.keys_and_values()  # [1, 2, S_p, 512]
                B = batch_size
                _, n_kv, S_p, hd = k_pre.shape
                k_suf = mx.zeros((B, n_kv, initial_suffix_cap, hd), dtype=k_pre.dtype)
                v_suf = mx.zeros((B, n_kv, initial_suffix_cap, hd), dtype=v_pre.dtype)
                forked.append(
                    SharedPrefixFullCache(
                        k_prefix=k_pre,
                        v_prefix=v_pre,
                        k_suffix=k_suf,
                        v_suffix=v_suf,
                        prefix_len=S_p,
                        suffix_len=0,
                    )
                )
            else:
                # Sliding window (max 512): cheap to replicate (21 MB total * B)
                rc = RotatingKVCache(max_size=c.max_size, keep=c.keep)
                rc.offset = c.offset
                rc._idx = c._idx
                if c.keys is not None:
                    rc.keys = mx.repeat(c.keys, batch_size, axis=0)
                    rc.values = mx.repeat(c.values, batch_size, axis=0)
                forked.append(rc)
        return forked
