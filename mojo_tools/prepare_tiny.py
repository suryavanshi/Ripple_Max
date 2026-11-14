"""Create the GPU integration checkpoint on Modal without downloading weights."""
import os,sys,types,json,shutil
from pathlib import Path
import torch
from transformers import AutoTokenizer
root=Path(os.environ['RIPPLE_MODEL'])
package=types.ModuleType('ripple_reference'); package.__path__=[str(root)]
sys.modules['ripple_reference']=package
from ripple_reference.configuration_ricursive import RicursiveConfig
from ripple_reference.modeling_ricursive import RicursiveForCausalLM
config=RicursiveConfig(vocab_size=100352,hidden_size=128,intermediate_size=256,
    num_hidden_layers=5,num_attention_heads=8,num_key_value_heads=2,head_dim=128,
    sliding_window=1024,max_position_embeddings=2048,use_valres=True,
    use_gated_attention=True,gate_full_precision=True,ffn_clamp_threshold=0.1,
    embed_scale=128**0.5,bos_token_id=100257,eos_token_id=[100265,100257],pad_token_id=100277)
torch.manual_seed(42)
model=RicursiveForCausalLM(config).eval().to(torch.bfloat16)
with torch.no_grad():
    for name,p in model.named_parameters():
        if 'value_res_lambda' in name:
            p.fill_(0.37)
tiny=Path('/workspace/Ripple-tiny'); tiny.mkdir(exist_ok=True)
model.save_pretrained(tiny)
for name in ('modeling_ricursive.py','configuration_ricursive.py','tokenizer.json','tokenizer_config.json','special_tokens_map.json','chat_template.jinja'):
    shutil.copyfile(root/name,tiny/name)
tokenizer=AutoTokenizer.from_pretrained(root,local_files_only=True,trust_remote_code=True)
prompts=[]
for text in ['What is 7 + 8? Answer briefly.','Write a Python function that reverses a linked list.']:
    prompts.append(tokenizer.apply_chat_template([{'role':'user','content':text}],add_generation_prompt=True,tokenize=True,return_dict=False))
long=tokenizer.encode('A red apple is on the wooden table. '*200,add_special_tokens=False)
prompts += [long[:1023],long[:1025],long[:1152]]
Path('/workspace/parity-prompts.json').write_text(json.dumps(prompts))
for i,ids in enumerate(prompts):
    x=torch.tensor([ids])
    with torch.inference_mode():
        result=model(x,use_cache=False,logits_to_keep=1)
        import numpy as np
        np.save(f'/workspace/tiny-hf-logits-{i}.npy',result.logits[0,-1].float().numpy())
        generated=model.generate(x,max_new_tokens=8,do_sample=False,eos_token_id=None,pad_token_id=100277)
    report={'prompt_ids':ids,'generated_ids':generated[0,len(ids):].tolist()}
    Path(f'/workspace/tiny-hf-{i}.json').write_text(json.dumps(report))
    print('TINY_REFERENCE',i,len(ids),report['generated_ids'],flush=True)
print('TINY_PREPARED',str(tiny),flush=True)
