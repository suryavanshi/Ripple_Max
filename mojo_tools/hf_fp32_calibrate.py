"""B300 only: quantify BF16 error against FP32 for the flagged prompt/layer."""
import os,json,time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM
root=Path('/workspace')
report=json.loads((root/'full-gpu-gates.json').read_text())
# Preserve exact success/failure data. Only investigate failures, not a general
# threshold relaxation. FP32 uses the same stored BF16 checkpoint values.
indices=[r['index'] for r in report['results'] if any(l['cosine']<=0.99 for l in r['layers'])]
assert indices,'No layer calibration is needed'
t0=time.perf_counter()
model=AutoModelForCausalLM.from_pretrained(os.environ['RIPPLE_MODEL'],trust_remote_code=True,
    local_files_only=True,dtype=torch.float32,device_map='cuda',low_cpu_mem_usage=True).eval()
print('FP32_LOADED',time.perf_counter()-t0,flush=True)
results=[]
prompts=json.loads((root/'parity-prompts.json').read_text())
files=sorted((root/'full-max-dumps').glob('tokens-*.npy'))
for i in indices:
    ids=prompts[i]
    start=next(j for j,p in enumerate(files) if np.array_equal(np.load(p).reshape(-1),ids))
    max_layers=np.load(files[start].with_name(files[start].name.replace('tokens-','layers-')))[:,0]
    taps={};hooks=[]
    for k in (0,3,4,39,79):
        def save(m,a,o,k=k):taps[k]=o[0][0,-1].detach().float().cpu().numpy()
        hooks.append(model.model.layers[k].register_forward_hook(save))
    with torch.inference_mode():
        out=model(torch.tensor([ids],device='cuda'),use_cache=False,logits_to_keep=1)
        logits=out.logits[0,-1].float().cpu().numpy()
    for h in hooks:h.remove()
    rows=[]
    for j,k in enumerate((0,3,4,39,79)):
        fp=taps[k]
        hf=np.load(root/f'hf-full/layer-{k}-{i}.npy')[-1]
        mx=max_layers[j]
        def cosine(a,b):return float(np.dot(a.astype(np.float64),b)/(np.linalg.norm(a.astype(np.float64))*np.linalg.norm(b)))
        row={'layer':k,'max_hf_bf16_cosine':cosine(mx,hf),'hf_bf16_fp32_cosine':cosine(hf,fp),
            'max_bf16_fp32_cosine':cosine(mx,fp),'hf_fp32_l2_error':float(np.linalg.norm(hf-fp)),
            'max_fp32_l2_error':float(np.linalg.norm(mx-fp)), 'fp32_l2_norm':float(np.linalg.norm(fp))}
        rows.append(row)
        np.save(root/f'fp32-layer-{k}-{i}.npy',fp)
    np.save(root/f'fp32-logits-{i}.npy',logits)
    entry={'index':i,'layers':rows,'fp32_argmax':int(logits.argmax())}
    results.append(entry)
    print('FP32_CALIBRATION',json.dumps(entry),flush=True)
(root/'fp32-calibration.json').write_text(json.dumps(results,indent=2))
import hashlib
(root/'fp32-calibration-context.json').write_text(json.dumps({
    'model_path':os.environ['RIPPLE_MODEL'],
    'prompts_sha256':hashlib.sha256((root/'parity-prompts.json').read_bytes()).hexdigest()},indent=2))
print('FP32_CALIBRATION_SAVED' ,torch.cuda.max_memory_allocated(),flush=True)
