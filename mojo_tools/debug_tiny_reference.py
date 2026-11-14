"""Modal CUDA reference vs saved MAX tensors, including teacher-forced decode."""
import json,os
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM
root=Path('/workspace')
model=AutoModelForCausalLM.from_pretrained(root/'Ripple-tiny',trust_remote_code=True,
    local_files_only=True,dtype=torch.bfloat16,device_map='cuda').eval()
prompts=json.loads((root/'parity-prompts.json').read_text())
max_report=json.loads((root/'tiny-gpu-gates.json').read_text())
dump=root/'tiny-max-dumps'
files=sorted(dump.glob('tokens-*.npy'))
reports=[]
for i,ids in enumerate(prompts):
    start=next(j for j,p in enumerate(files) if np.array_equal(np.load(p).reshape(-1),ids))
    generated=max_report['results'][i]['generated_ids']
    with torch.inference_mode():
        gpu_ids=model.generate(torch.tensor([ids],device='cuda'),max_new_tokens=8,
            do_sample=False,eos_token_id=None,pad_token_id=100277)[0,len(ids):].tolist()
    metrics=[]
    past=None
    for step in range(9):
        incoming=ids if step==0 else [generated[step-1]]
        max_logits=np.load(files[start+step].with_name(files[start+step].name.replace('tokens-','logits-')))[0]
        max_layers=np.load(files[start+step].with_name(files[start+step].name.replace('tokens-','layers-')))[:,0]
        taps={}
        hooks=[]
        for k in (0,3,4):
            def save(m,a,o,k=k):taps[k]=o[0][0,-1].detach().float().cpu().numpy()
            hooks.append(model.model.layers[k].register_forward_hook(save))
        with torch.inference_mode():
            out=model(torch.tensor([incoming],device='cuda'),past_key_values=past,use_cache=True,logits_to_keep=1)
            past=out.past_key_values
            ref=out.logits[0,-1].float().cpu().numpy()
        for h in hooks:h.remove()
        mx_arg=int(max_logits.argmax());hf_arg=int(ref.argmax())
        c=float(np.dot(max_logits,ref)/(np.linalg.norm(max_logits)*np.linalg.norm(ref)))
        top=np.argsort(ref)[-3:][::-1]
        row={'step':step,'cosine':c,'max_abs':float(np.abs(max_logits-ref).max()),
             'max_argmax':mx_arg,'hf_argmax':hf_arg,'argmax_match':mx_arg==hf_arg,
             'hf_top_ids':top.tolist(),'hf_top_values':ref[top].tolist(),
             'max_at_hf_top':max_logits[top].tolist(),'layers':[]}
        for j,k in enumerate((0,3,4)):
            a,b=max_layers[j],taps[k]
            row['layers'].append({'layer':k,'cosine':float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b))),
                                 'max_abs':float(np.max(np.abs(a-b)))})
        metrics.append(row)
    report={'index':i,'prompt_tokens':len(ids),'gpu_hf_ids':gpu_ids,'max_ids':generated,
        'gpu_greedy_match':gpu_ids==generated,'teacher_forced':metrics}
    reports.append(report)
    print('TINY_DEBUG',json.dumps(report),flush=True)
(root/'tiny-gpu-debug.json').write_text(json.dumps(reports,indent=2))
print('GPU_REFERENCE_MATCHES',sum(r['gpu_greedy_match'] for r in reports),len(reports),flush=True)
