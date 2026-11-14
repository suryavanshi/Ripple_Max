"""Ripple decoder: PeriNorm, head QK RMSNorm, embedding value residual,
clipped SwiGLU, sigmoid attention gate, local RoPE and global NoPE.
BF16 single-GPU only. The 26.7 experimental namespace is ModuleV3.
"""

from __future__ import annotations

import os

import numpy as np
from max.driver import CPU
from max.dtype import DType
from max.experimental import functional as F
from max.experimental.nn import Linear, Module
from max.experimental.nn.common_layers.functional_kernels import (
    flash_attention_ragged,
    rope_split_store_ragged,
)
from max.experimental.nn.common_layers.kv_cache import PagedCacheValues
from max.experimental.nn.common_layers.rotary_embedding import RotaryEmbedding
from max.experimental.nn.embedding import Embedding
from max.experimental.nn.norm import RMSNorm
from max.experimental.nn.sequential import ModuleList
from max.experimental.tensor import Tensor
from max.nn import ReturnLogits
from max.nn.attention import MHAMaskVariant
from max.pipelines.lib import ModuleV3Outputs


class RippleRMSNorm(RMSNorm):
    def forward(self, x):
        # Reference casts the normalized activation BEFORE learned scale.
        f = F.cast(x, DType.float32)
        return (
            F.cast(f * F.rsqrt(F.mean(f * f, axis=-1) + self.eps), x.dtype)
            * self.weight
        )


class RippleMLP(Module):
    def __init__(self, config):
        super().__init__()
        self.gate_proj = Linear(
            config.hidden_size, config.intermediate_size, bias=False
        )
        self.up_proj = Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = Linear(
            config.intermediate_size, config.hidden_size, bias=False
        )
        self.threshold = config.ffn_clamp_threshold

    def forward(self, x):
        gate, up = self.gate_proj(x), self.up_proj(x)
        if self.threshold:
            gate = F.elementwise_min(gate, float(self.threshold))
            up = F.clamp(up, -float(self.threshold), float(self.threshold))
        return self.down_proj(F.silu(gate) * up)


class RippleAttention(Module):
    def __init__(self, config, layer_idx, cache_idx, kv_params, rope):
        super().__init__()
        self.n_heads = config.num_attention_heads
        self.n_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.q_dim = self.n_heads * self.head_dim
        self.kv_dim = self.n_kv_heads * self.head_dim
        self.layer_idx = cache_idx
        self.kv_params = kv_params
        self.local = config.layer_types[layer_idx] == "sliding_attention"
        self.window = config.sliding_window
        self.rope = rope
        self.scale = self.head_dim**-0.5
        self.q_proj = Linear(config.hidden_size, self.q_dim, bias=False)
        self.k_proj = Linear(config.hidden_size, self.kv_dim, bias=False)
        self.v_proj = Linear(config.hidden_size, self.kv_dim, bias=False)
        self.o_proj = Linear(self.q_dim, config.hidden_size, bias=False)
        self.q_norm = RippleRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RippleRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.use_valres = config.use_valres
        self.gated = config.use_gated_attention
        self.gate_full_precision = config.gate_full_precision
        if self.use_valres:
            self.value_res_lambda = Tensor.zeros([1])
        if self.gated:
            self.g_proj = Linear(config.hidden_size, self.q_dim, bias=False)

    def project(self, x, value_residual):
        q, k = self.q_proj(x), self.k_proj(x)
        v_input = x
        if self.use_valres:
            blend = F.sigmoid(self.value_res_lambda)[0]
            # torch.lerp(seed, normalized block input, sigmoid(lambda)).
            seed = F.cast(value_residual, DType.float32)
            current = F.cast(x, DType.float32)
            v_input = F.cast(
                seed + F.cast(blend, DType.float32) * (current - seed), x.dtype
            )
        v = self.v_proj(v_input)
        q = self.q_norm(q.reshape((-1, self.n_heads, self.head_dim))).reshape(
            (-1, self.q_dim)
        )
        k = self.k_norm(k.reshape((-1, self.n_kv_heads, self.head_dim))).reshape(
            (-1, self.kv_dim)
        )
        return q, k, v

    def finish(self, x, attention_output):
        h = attention_output.reshape((-1, self.q_dim))
        if self.gated:
            gate = self.g_proj(x)
            if self.gate_full_precision:
                gate = F.cast(gate, DType.float32)
            h = h * F.cast(F.sigmoid(gate), h.dtype)
        return self.o_proj(h)

    def forward(self, x, value_residual, kv, row_offsets):
        q, k, v = self.project(x, value_residual)
        qkv = F.concat([q, k, v], axis=-1)
        idx = F.constant(self.layer_idx, DType.uint32, device=CPU())
        freqs = F.cast(self.rope.freqs_cis, qkv.dtype).to(qkv.device)
        q = rope_split_store_ragged(
            kv_params=self.kv_params,
            qkv=qkv,
            input_row_offsets=row_offsets,
            freqs_cis=freqs,
            kv_collection=kv,
            layer_idx=idx,
            n_heads=self.n_heads,
            interleaved=False,
        ).rebind_mapping(qkv.mapping)
        q = q.reshape((-1, self.n_heads, self.head_dim))
        h = flash_attention_ragged(
            self.kv_params,
            input=q,
            kv_collection=kv,
            layer_idx=idx,
            input_row_offsets=row_offsets,
            mask_variant=MHAMaskVariant.SLIDING_WINDOW_CAUSAL_MASK
            if self.local
            else MHAMaskVariant.CAUSAL_MASK,
            scale=self.scale,
            local_window_size=self.window,
        ).rebind_mapping(q.mapping)
        return self.finish(x, h)


class RippleBlock(Module):
    def __init__(self, config, attention):
        super().__init__()
        self.self_attn = attention
        self.mlp = RippleMLP(config)
        self.input_layernorm = RippleRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_attention_layernorm = RippleRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.pre_feedforward_layernorm = RippleRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_feedforward_layernorm = RippleRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def forward(self, x, value_residual, kv, offsets):
        h = x + self.post_attention_layernorm(
            self.self_attn(self.input_layernorm(x), value_residual, kv, offsets)
        )
        return h + self.post_feedforward_layernorm(
            self.mlp(self.pre_feedforward_layernorm(h))
        )


class IdentityRotaryEmbedding(RotaryEmbedding):
    @property
    def freqs_cis(self):
        # MAX's storage is [cos0,sin0,cos1,sin1,...] even with split-half rotation.
        if self._freqs_cis is None:
            a = np.tile(
                np.array([1.0, 0.0], dtype=np.float32),
                (self.max_seq_len * 2, self.head_dim // 2),
            )
            self._freqs_cis = F.constant(a, dtype=DType.float32, device=self.device)
        return self._freqs_cis


class RippleTextModel(Module):
    def __init__(self, config):
        super().__init__()
        self.embed_tokens = Embedding(config.vocab_size, dim=config.hidden_size)
        self.embed_scale = config.embed_scale
        self.norm = RippleRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = (
            None
            if config.tie_word_embeddings
            else Linear(config.hidden_size, config.vocab_size, bias=False)
        )
        self.return_logits = config.return_logits
        if self.return_logits == ReturnLogits.VARIABLE:
            raise ValueError(
                "Ripple VARIABLE logits/speculative decoding is not yet supported"
            )
        rotary_args = {
            "dim": config.hidden_size,
            "n_heads": config.num_attention_heads,
            "theta": config.rope_theta,
            "max_seq_len": config.max_position_embeddings,
            "device": config.devices[0].to_device(),
            "head_dim": config.head_dim,
            "interleaved": False,
        }
        local_rope = RotaryEmbedding(**rotary_args)
        global_rope = IdentityRotaryEmbedding(**rotary_args)
        counts = {"sliding_attention": 0, "full_attention": 0}
        self.layer_types = config.layer_types
        blocks = []
        for i, typ in enumerate(config.layer_types):
            attn = RippleAttention(
                config,
                i,
                counts[typ],
                config.kv_params.children[typ],
                local_rope if typ == "sliding_attention" else global_rope,
            )
            counts[typ] += 1
            blocks.append(RippleBlock(config, attn))
        self.layers = ModuleList(blocks)

    def logits(self, h):
        h = self.norm(h)
        return F.cast(
            h @ self.embed_tokens.weight.T if self.lm_head is None else self.lm_head(h),
            DType.float32,
        )

    def forward(self, tokens, sliding, full, return_n_logits, offsets):
        h = self.embed_tokens(tokens)
        if self.embed_scale is not None:
            h = h * float(self.embed_scale)
        value_residual = h
        caches = {"sliding_attention": sliding, "full_attention": full}
        taps = []
        for i, layer in enumerate(self.layers):
            h = layer(h, value_residual, caches[self.layer_types[i]], offsets)
            if os.environ.get("RIPPLE_DUMP_DIR") and i in (0, 3, 4, 39, 79):
                taps.append(F.cast(F.gather(h, offsets[1:] - 1, axis=0), DType.float32))
        last = self.logits(F.gather(h, offsets[1:] - 1, axis=0))
        logits = self.logits(h) if self.return_logits == ReturnLogits.ALL else None
        return ModuleV3Outputs(
            hidden_states=F.stack(taps, axis=0) if taps else None,
            next_token_logits=last,
            logits=logits,
            logit_offsets=offsets if logits is not None else None,
        )


class Ripple(Module):
    def __init__(self, config, kv_params):
        super().__init__()
        self.language_model = RippleTextModel(config)
        self.kv_params = kv_params

    def forward(self, tokens, return_n_logits, input_row_offsets, *variadic_args):
        sliding, full = self.kv_params.unflatten_basic_kv_tree(
            iter(x._graph_value for x in variadic_args)
        )
        sliding = PagedCacheValues.from_upstream(sliding, tokens.mapping)
        full = PagedCacheValues.from_upstream(full, tokens.mapping)
        return self.language_model(
            tokens, sliding, full, return_n_logits, input_row_offsets
        )
