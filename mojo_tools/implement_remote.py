"""Run only on Modal: replace the scaffold with a Ripple ModuleV3 implementation."""
from pathlib import Path
import importlib.util
import inspect
import re

out = Path('/workspace/ripple')
archs = Path(importlib.util.find_spec('max.pipelines.architectures').submodule_search_locations[0])
donor = archs / 'olmo3'
# Retain the installed 26.7 pipeline ABI; copy its glue rather than inherit
# another architecture's compute. Only shared MAX libraries remain dependencies.
for filename in ('arch.py', 'model.py', 'model_config.py', 'batch_processor.py', 'weight_adapters.py'):
    source = (donor / filename).read_text().replace('Olmo3', 'Ripple').replace('olmo3', 'ripple')
    source = source.replace('allenai/Olmo-3-7B-Instruct', 'ricursiveAI/Ripple-65B-Preview')
    source = source.replace('name="RippleForCausalLM"', 'name="RicursiveForCausalLM"')
    source = source.replace('from max.pipelines.architectures.gpt_oss.hybrid_kv_params_util import (', 'from .hybrid_kv_params_util import (')
    source = source.replace('rope_scaling = huggingface_config.rope_scaling', 'rope_scaling = getattr(huggingface_config, "rope_scaling", None)')
    source = source.replace('attention_bias=huggingface_config.attention_bias', 'attention_bias=getattr(huggingface_config, "attention_bias", False)')
    source = source.replace('head_dim=RippleConfig.get_head_dim(huggingface_config)', 'head_dim=cls.get_head_dim(huggingface_config)')
    if filename == 'model_config.py':
        source = source.replace('    @classmethod\n    def construct_kv_params(', '''    use_valres: bool = True
    use_gated_attention: bool = True
    gate_full_precision: bool = True
    ffn_clamp_threshold: float | None = 20.0
    embed_scale: float | None = None

    @classmethod
    def construct_kv_params(''')
        source = source.replace('        self.return_logits = return_logits', '''        self.return_logits = return_logits
        for name in ("use_valres", "use_gated_attention", "gate_full_precision", "ffn_clamp_threshold", "embed_scale"):
            setattr(self, name, getattr(huggingface_config, name, getattr(self, name)))
        if huggingface_config.hidden_act != "silu":
            raise ValueError("Ripple supports SiLU only")
        if len(self.layer_types) != self.num_hidden_layers or set(self.layer_types) - {"sliding_attention", "full_attention"}:
            raise ValueError("Invalid Ripple layer_types")''')
    if filename == 'model.py':
        source = source.replace('    def _create_model_config(self, state_dict: dict[str, Any]) -> Any:', '''    def _prepare_state_dict(self, state_dict, model_config):
        state_dict = super()._prepare_state_dict(state_dict, model_config)
        self._checkpoint_keys = set(state_dict)
        return state_dict

    def _create_model_config(self, state_dict: dict[str, Any]) -> Any:''')
        source = source.replace('        nn_model.to(self.devices[0])\n        return nn_model', '''        nn_model.to(self.devices[0])
        names = {name for name, _ in nn_model.parameters}
        if names != self._checkpoint_keys:
            raise ValueError(f"Ripple weight coverage: missing={sorted(names-self._checkpoint_keys)[:8]}, unused={sorted(self._checkpoint_keys-names)[:8]}")
        logger.info("Ripple state-dict audit: all %s tensors consumed", len(names))
        return nn_model''')
    # Rewrite donor prose; retain upstream license header.
    source = re.sub(r'""".*?"""', '"""Ripple BF16 single-device ModuleV3 integration for MAX 26.7."""', source, flags=re.S)
    (out / filename).write_text(source)
(out / 'hybrid_kv_params_util.py').write_text((archs / 'gpt_oss/hybrid_kv_params_util.py').read_text())
(out / '__init__.py').write_text('from .arch import ripple_arch\nARCHITECTURES = [ripple_arch]\n')
(out / 'ripple.py').write_text('''"""Ripple decoder: PeriNorm, head QK RMSNorm, embedding value residual,
clipped SwiGLU, sigmoid attention gate, local RoPE and global NoPE.
BF16 single-GPU only. The 26.7 experimental namespace is ModuleV3.
"""
from __future__ import annotations
import math
import numpy as np
from max.driver import CPU
from max.dtype import DType
from max.experimental import functional as F
from max.experimental.nn import Module, Linear
from max.experimental.nn.embedding import Embedding
from max.experimental.nn.sequential import ModuleList
from max.experimental.nn.norm import RMSNorm
from max.experimental.nn.common_layers.kv_cache import PagedCacheValues
from max.experimental.nn.common_layers.functional_kernels import rope_split_store_ragged, flash_attention_ragged
from max.experimental.nn.common_layers.rotary_embedding import RotaryEmbedding
from max.experimental.tensor import Tensor
from max.nn.attention import MHAMaskVariant
from max.nn.kv_cache import MultiKVCacheParams
from max.nn import ReturnLogits
from max.pipelines.lib import ModuleV3Outputs

class RippleRMSNorm(RMSNorm):
    def forward(self, x):
        # Reference casts the normalized activation BEFORE learned scale.
        f = F.cast(x, DType.float32)
        return F.cast(f * F.rsqrt(F.mean(f * f, axis=-1) + self.eps), x.dtype) * self.weight

class RippleMLP(Module):
    def __init__(self, config):
        super().__init__()
        self.gate_proj = Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = Linear(config.intermediate_size, config.hidden_size, bias=False)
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
        self.scale = self.head_dim ** -0.5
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
            v_input = F.cast(seed + F.cast(blend, DType.float32) * (current - seed), x.dtype)
        v = self.v_proj(v_input)
        q = self.q_norm(q.reshape((-1, self.n_heads, self.head_dim))).reshape((-1, self.q_dim))
        k = self.k_norm(k.reshape((-1, self.n_kv_heads, self.head_dim))).reshape((-1, self.kv_dim))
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
        q = rope_split_store_ragged(kv_params=self.kv_params, qkv=qkv,
            input_row_offsets=row_offsets, freqs_cis=freqs, kv_collection=kv,
            layer_idx=idx, n_heads=self.n_heads, interleaved=False).rebind_mapping(qkv.mapping)
        q = q.reshape((-1, self.n_heads, self.head_dim))
        h = flash_attention_ragged(self.kv_params, input=q, kv_collection=kv,
            layer_idx=idx, input_row_offsets=row_offsets,
            mask_variant=MHAMaskVariant.SLIDING_WINDOW_CAUSAL_MASK if self.local else MHAMaskVariant.CAUSAL_MASK,
            scale=self.scale, local_window_size=self.window).rebind_mapping(q.mapping)
        return self.finish(x, h)

class RippleBlock(Module):
    def __init__(self, config, attention):
        super().__init__()
        self.self_attn = attention
        self.mlp = RippleMLP(config)
        self.input_layernorm = RippleRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RippleRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.pre_feedforward_layernorm = RippleRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_feedforward_layernorm = RippleRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, x, value_residual, kv, offsets):
        h = x + self.post_attention_layernorm(self.self_attn(self.input_layernorm(x), value_residual, kv, offsets))
        return h + self.post_feedforward_layernorm(self.mlp(self.pre_feedforward_layernorm(h)))

class IdentityRotaryEmbedding(RotaryEmbedding):
    @property
    def freqs_cis(self):
        # MAX's storage is [cos0,sin0,cos1,sin1,...] even with split-half rotation.
        if self._freqs_cis is None:
            a = np.tile(np.array([1., 0.], dtype=np.float32), (self.max_seq_len * 2, self.head_dim // 2))
            self._freqs_cis = F.constant(a, dtype=DType.float32, device=self.device)
        return self._freqs_cis

class RippleTextModel(Module):
    def __init__(self, config):
        super().__init__()
        self.embed_tokens = Embedding(config.vocab_size, dim=config.hidden_size)
        self.embed_scale = config.embed_scale
        self.norm = RippleRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = None if config.tie_word_embeddings else Linear(config.hidden_size, config.vocab_size, bias=False)
        self.return_logits = config.return_logits
        if self.return_logits == ReturnLogits.VARIABLE:
            raise ValueError("Ripple VARIABLE logits/speculative decoding is not yet supported")
        rotary_args = dict(dim=config.hidden_size, n_heads=config.num_attention_heads,
            theta=config.rope_theta, max_seq_len=config.max_position_embeddings,
            device=config.devices[0].to_device(), head_dim=config.head_dim, interleaved=False)
        local_rope = RotaryEmbedding(**rotary_args)
        global_rope = IdentityRotaryEmbedding(**rotary_args)
        counts = {"sliding_attention": 0, "full_attention": 0}
        self.layer_types = config.layer_types
        blocks = []
        for i, typ in enumerate(config.layer_types):
            attn = RippleAttention(config, i, counts[typ], config.kv_params.children[typ],
                local_rope if typ == "sliding_attention" else global_rope)
            counts[typ] += 1
            blocks.append(RippleBlock(config, attn))
        self.layers = ModuleList(blocks)

    def logits(self, h):
        h = self.norm(h)
        return F.cast(h @ self.embed_tokens.weight.T if self.lm_head is None else self.lm_head(h), DType.float32)

    def forward(self, tokens, sliding, full, return_n_logits, offsets):
        h = self.embed_tokens(tokens)
        if self.embed_scale is not None:
            h = h * float(self.embed_scale)
        value_residual = h
        caches = {"sliding_attention": sliding, "full_attention": full}
        for i, layer in enumerate(self.layers):
            h = layer(h, value_residual, caches[self.layer_types[i]], offsets)
        last = self.logits(F.gather(h, offsets[1:] - 1, axis=0))
        logits = self.logits(h) if self.return_logits == ReturnLogits.ALL else None
        return ModuleV3Outputs(next_token_logits=last, logits=logits,
            logit_offsets=offsets if logits is not None else None)

class Ripple(Module):
    def __init__(self, config, kv_params):
        super().__init__()
        self.language_model = RippleTextModel(config)
        self.kv_params = kv_params

    def forward(self, tokens, return_n_logits, input_row_offsets, *variadic_args):
        sliding, full = self.kv_params.unflatten_basic_kv_tree(iter(x._graph_value for x in variadic_args))
        sliding = PagedCacheValues.from_upstream(sliding, tokens.mapping)
        full = PagedCacheValues.from_upstream(full, tokens.mapping)
        return self.language_model(tokens, sliding, full, return_n_logits, input_row_offsets)
''')
# Record exactly what was implemented before any serving attempt.
(out.parent / 'PORT_STATUS.md').write_text('''# Ripple MAX/Mojo port status

Target: ricursiveAI/Ripple-65B-Preview@b172323ffd63e62de9ce1ba3830dfffe493c7671
MAX 26.7 / Mojo 1.2; BF16, single GPU, no speculative decode or quantization.
Runtime compatibility: installed release exposes ModuleV3 in max.experimental
and no role registration; retain installed pipeline ABI rather than invent it.

Implemented deltas vs OLMo3:
- 4 PeriNorms with exact residual placement.
- Per-head QK RMSNorm (128), not projection-width QK norm.
- q projection 80*128 independent of hidden_size=5120.
- V projection of lerp(scaled initial embeddings, block pre-norm input, sigmoid(lambda)).
- Sigmoid attention gate computed in FP32 and cast before multiplication.
- Gate projection upper clamp; up projection symmetric clamp; then SiLU*up.
- Runtime embedding scaling and untied head.
- Sliding-window local RoPE, global NoPE via identity interleaved frequency storage.
- Separate compact sliding/global paged cache groups with per-group indices.
- Strict bidirectional state-dict coverage audit at load.

Pending: CPU synthetic numerical parity, actual-checkpoint weight shape audit,
B200 paged-cache parity including >1024 tokens, full greedy/logit parity,
OpenAI-compatible serving and comparable vLLM speed measurements.
Do not claim validated support until these gates pass.
''')
import subprocess
subprocess.run(['ruff', 'format', str(out)], check=True)
print('IMPLEMENTED', sorted(p.name for p in out.glob('*.py')))
