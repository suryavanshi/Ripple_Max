"""Run on Modal B200 in CUDA PyTorch image; dump full BF16 reference sequentially."""
import json,os,time,subprocess
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
root=os.environ['RIPPLE_MODEL']
out=Path('/workspace/hf-full'); out.mkdir(exist_ok=True)
assert json.loads(Path('/workspace/cpu-gates.json').read_text())['status']=='passed'
subprocess.run(['nvidia-smi'])
t0=time.perf_counter()
model=AutoModelForCausalLM.from_pretrained(root,trust_remote_code=True,local_files_only=True,
    dtype=torch.bfloat16,device_map='cuda',low_cpu_mem_usage=True).eval()
load_s=time.perf_counter()-t0
prompts=json.loads(Path('/workspace/parity-prompts.json').read_text())
reports=[]
for i,ids in enumerate(prompts):
    x=torch.tensor([ids],device='cuda')
    taps={}
    handles=[]
    for layer_idx in [0,3,4,39,79]:
        def capture(m,a,result,idx=layer_idx):
            taps[f'layer-{idx}']=result[0][0].detach().float().cpu().numpy()
        handles.append(model.model.layers[layer_idx].register_forward_hook(capture))
    with torch.inference_mode():
        result=model(x,use_cache=False,logits_to_keep=1)
        logits=result.logits[0,-1].float().cpu().numpy()
    for h in handles:h.remove()
    np.save(out/f'logits-{i}.npy',logits)
    for name,tensor in taps.items():np.save(out/f'{name}-{i}.npy',tensor)
    with torch.inference_mode():
        generated=model.generate(x,max_new_tokens=32,do_sample=False,eos_token_id=None,pad_token_id=100277)
    ids_out=generated[0,len(ids):].tolist()
    report={'index':i,'prompt_ids':ids,'generated_ids':ids_out,'prefill_argmax':int(logits.argmax())}
    (out/f'prompt-{i}.json').write_text(json.dumps(report))
    reports.append(report)
    print('HF_FULL_REFERENCE',i,len(ids),ids_out,flush=True)
report={'status':'passed','load_seconds':load_s,'torch':torch.__version__,
    'transformers':__import__('transformers').__version__,'gpu':torch.cuda.get_device_name(),
    'peak_memory_bytes':torch.cuda.max_memory_allocated(),'prompts':reports,
    'scope':'BF16 pinned HF reference, no MAX comparison implied'}
(out/'reference.json').write_text(json.dumps(report,indent=2))
print('HF_FULL_REFERENCE_SAVED',json.dumps({k:v for k,v in report.items() if k!='prompts'}),flush=True)
