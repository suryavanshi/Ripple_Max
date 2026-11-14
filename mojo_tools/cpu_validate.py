"""Modal CPU gates: independent pinned HF math and exact checkpoint coverage."""
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from max.driver import CPU
from max.dtype import DType
from max.graph import TensorType, DeviceRef
from max.experimental import functional as F
from max.experimental.nn import Module
from max.experimental.tensor import Tensor, default_dtype, default_device
sys.path.insert(0, '/workspace')
sys.path.insert(0, os.environ['RIPPLE_MODEL'])
import types
package=types.ModuleType('ripple_reference')
package.__path__=[os.environ['RIPPLE_MODEL']]
sys.modules['ripple_reference']=package
from ripple_reference.configuration_ricursive import RicursiveConfig
from ripple_reference.modeling_ricursive import RicursiveModel
from ripple.ripple import RippleTextModel, RippleAttention, RippleBlock

# Dense attention only in the CPU comparator. Production project/norm, gating,
# MLP, residual wiring, embedding and head are exercised without GPU-only KV ops.
class DenseAttention(RippleAttention):
    def forward(self, x, seed, kv, offsets):
        q, k, v = self.project(x, seed)
        n = int(x.shape[0])
        q = q.reshape((n, self.n_heads, self.head_dim))
        k = k.reshape((n, self.n_kv_heads, self.head_dim))
        v = v.reshape((n, self.n_kv_heads, self.head_dim))
        if self.local:
            freq = np.outer(np.arange(n, dtype=np.float32), 1. / (10000. ** (np.arange(0,self.head_dim,2,dtype=np.float32)/self.head_dim)))
            cos = F.constant(np.cos(np.concatenate([freq,freq],axis=-1))[:,None,:], dtype=DType.float32, device=x.device)
            sin = F.constant(np.sin(np.concatenate([freq,freq],axis=-1))[:,None,:], dtype=DType.float32, device=x.device)
            # Reference rounds cos/sin to activation dtype before FP32 rotation.
            cos = F.cast(F.cast(cos, q.dtype), DType.float32)
            sin = F.cast(F.cast(sin, q.dtype), DType.float32)
            def rotate(t):
                f = F.cast(t, DType.float32)
                half = self.head_dim // 2
                r = F.concat([-f[...,half:], f[...,:half]], axis=-1)
                return F.cast(f*cos + r*sin, t.dtype)
            q, k = rotate(q), rotate(k)
        k = F.repeat_interleave(k, self.n_heads // self.n_kv_heads, axis=1)
        v = F.repeat_interleave(v, self.n_heads // self.n_kv_heads, axis=1)
        q = q.transpose(0,1)
        k = k.transpose(0,1)
        v = v.transpose(0,1)
        pos = np.arange(n)
        allowed = pos[None,:] <= pos[:,None]
        if self.local:
            allowed &= pos[None,:] >= pos[:,None] - (self.window-1)
        mask = F.constant(np.where(allowed,0.,-np.inf).astype(np.float32)[None,:,:], dtype=DType.float32, device=x.device)
        score = (F.cast(q,DType.float32) @ F.cast(k,DType.float32).transpose(1,2)) * self.scale + mask
        h = (F.softmax(score, axis=-1) @ F.cast(v,DType.float32)).transpose(0,1)
        return self.finish(x, F.cast(h,x.dtype))

class DenseRoot(Module):
    def __init__(self, config):
        super().__init__()
        self.language_model = RippleTextModel(config)
        for i, block in enumerate(self.language_model.layers):
            a = DenseAttention(config,i,i,None,None)
            self.language_model.layers[i] = RippleBlock(config,a)
    def forward(self, tokens):
        lm = self.language_model
        h = lm.embed_tokens(tokens)
        if lm.embed_scale is not None:
            h = h * float(lm.embed_scale)
        seed = h
        offsets = F.constant([0,int(tokens.shape[0])],dtype=DType.uint32,device=tokens.device)
        taps = [h]
        for block in lm.layers:
            h = block(h,seed,None,offsets)
            taps.append(h)
        return tuple(taps + [lm.logits(h)])

from max.nn import ReturnLogits

def config_from(hf):
    from max.nn.kv_cache import MultiKVCacheParams
    cfg = SimpleNamespace(**hf.to_dict())
    cfg.return_logits = ReturnLogits.ALL
    cfg.devices = [DeviceRef.CPU()]
    cfg.kv_params = SimpleNamespace(children={'sliding_attention':None,'full_attention':None})
    return cfg

reports=[]
for use_valres, gated, clamp in [(True,True,0.1),(False,False,None)]:
    hf = RicursiveConfig(vocab_size=128, hidden_size=64,intermediate_size=128,
        num_hidden_layers=5,num_attention_heads=4,num_key_value_heads=2,head_dim=16,
        sliding_window=8, embed_scale=8.,use_valres=use_valres,
        use_gated_attention=gated,ffn_clamp_threshold=clamp)
    torch.manual_seed(42)
    reference = RicursiveModel(hf).eval().float()
    # Force nontrivial learned norm scales and value blends.
    with torch.no_grad():
        for name,p in reference.named_parameters():
            if 'layernorm' in name or name == 'norm.weight' or '_norm.weight' in name:
                p.uniform_(0.7,1.3)
            if 'value_res_lambda' in name:
                p.fill_(0.37)
    head = torch.nn.Linear(64,128,bias=False).eval()
    state = {'language_model.'+k:v.detach() for k,v in reference.state_dict().items()}
    state['language_model.lm_head.weight'] = head.weight.detach()
    cfg = config_from(hf)
    with F.lazy(), default_dtype(DType.float32), default_device(CPU()):
        model = DenseRoot(cfg)
    params = dict(model.parameters)
    assert set(state)==set(params), (set(state)-set(params),set(params)-set(state))
    for name in state:
        assert tuple(state[name].shape)==tuple(int(d) for d in params[name].shape),name
    for n in (1,7,9,17):
        tokens=torch.arange(n,dtype=torch.long).remainder(128)
        with torch.no_grad():
            ref=reference(tokens[None],use_cache=False,output_hidden_states=True)
            expected=list(ref.hidden_states[:-1])
            # hidden_states[-1] is after the final norm; capture unnormalized last block separately.
            captured=[]
            handle=reference.layers[-1].register_forward_hook(lambda m,a,o:captured.append(o[0]))
            reference(tokens[None],use_cache=False)
            handle.remove()
            expected.append(captured[0])
            expected.append(head(ref.last_hidden_state))
        compiled=model.compile(TensorType(DType.int64,[n],device=DeviceRef.CPU()), weights=state)
        actual=compiled(Tensor.from_dlpack(tokens))
        metrics=[]
        for i,(got,want) in enumerate(zip(actual,expected)):
            got=got.to_numpy().reshape(-1)
            want=want.numpy().reshape(-1)
            err=float(np.max(np.abs(got-want)))
            cosine=float(np.dot(got,want)/(np.linalg.norm(got)*np.linalg.norm(want)))
            metrics.append({'tap':i,'max_abs':err,'cosine':cosine})
            assert cosine>0.99999 and np.allclose(got,want,atol=0.00015,rtol=0.00015),(n,use_valres,i,err,cosine)
        report={'tokens':n,'use_valres':use_valres,'gated':gated,'clamp':clamp,'metrics':metrics}
        reports.append(report)
        print('CPU_PARITY_PASS',json.dumps(report),flush=True)

# Audit the real 65B graph with lazy parameters, no tensor payload loading.
from max.nn.kv_cache import KVCacheParams
metadata=json.loads(Path('/workspace/checkpoint-metadata.json').read_text())
hf=RicursiveConfig.from_pretrained(os.environ['RIPPLE_MODEL'],local_files_only=True,trust_remote_code=True)
cfg=config_from(hf)
# Attention __init__ only stores params; no KV operators execute in this audit.
with F.lazy(), default_dtype(DType.bfloat16), default_device(CPU()):
    model=Module()
    model.language_model=RippleTextModel(cfg)
params=dict(model.parameters)
actual={'language_model.'+k.removeprefix('model.') if k.startswith('model.') else 'language_model.'+k:v for k,v in metadata.items()}
assert set(params)==set(actual),(set(params)-set(actual),set(actual)-set(params))
for name,p in params.items():
    assert tuple(int(d) for d in p.shape)==tuple(actual[name]['shape']),name
report={'status':'passed','synthetic_cases':reports,'checkpoint_tensors':len(actual),
        'missing':[],'unused':[],'shape_mismatches':[], 'scope':'CPU FP32 dense comparator; paged GPU attention and BF16 full model not yet validated'}
Path('/workspace/cpu-gates.json').write_text(json.dumps(report,indent=2))
print('CPU_GATES_PASSED',len(actual),flush=True)
