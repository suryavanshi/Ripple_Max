"""Modal B200: compile and exercise real paged local/global cache paths."""
import json,os,sys,time,subprocess,threading,shutil
from pathlib import Path
import numpy as np
import requests
from transformers import AutoTokenizer
assert json.loads(Path('/workspace/cpu-gates.json').read_text())['status']=='passed'
subprocess.run(['nvidia-smi'])
root=Path('/workspace/ripple')
# Opt-in tensor dumps are excluded from benchmark runs.
p=root/'model.py'
s=p.read_text()
old='        return self._to_model_outputs(model_outputs)'
if 'RIPPLE_DUMP_DIR' not in s:
    s=s.replace(old,'''        import os
        if os.environ.get("RIPPLE_DUMP_DIR"):
            from pathlib import Path
            from max.pipelines.lib import ModuleV3Outputs
            dump = Path(os.environ["RIPPLE_DUMP_DIR"])
            dump.mkdir(parents=True, exist_ok=True)
            index = getattr(self, "_dump_index", 0)
            self._dump_index = index + 1
            np.save(dump / f"logits-{index:05d}.npy", model_outputs.next_token_logits.to_numpy())
            np.save(dump / f"tokens-{index:05d}.npy", model_inputs.tokens.to_numpy())
            if model_outputs.hidden_states is not None:
                np.save(dump / f"layers-{index:05d}.npy", model_outputs.hidden_states.to_numpy())
            model_outputs = ModuleV3Outputs(next_token_logits=model_outputs.next_token_logits,
                logits=model_outputs.logits, logit_offsets=model_outputs.logit_offsets)
        return self._to_model_outputs(model_outputs)''')
    p.write_text(s)
p=root/'ripple.py'
s=p.read_text()
if 'RIPPLE_DUMP_DIR' not in s:
    s=s.replace('import math','import math\nimport os')
    s=s.replace('        for i, layer in enumerate(self.layers):\n            h = layer(', '        taps = []\n        for i, layer in enumerate(self.layers):\n            h = layer(')
    target='        last = self.logits(F.gather(h, offsets[1:] - 1, axis=0))'
    s=s.replace(target,'''            if os.environ.get("RIPPLE_DUMP_DIR") and i in (0, 3, 4, 39, 79):
                taps.append(F.cast(F.gather(h, offsets[1:] - 1, axis=0), DType.float32))
'''+target)
    s=s.replace('            next_token_logits=last,','            hidden_states=F.stack(taps, axis=0) if taps else None,\n            next_token_logits=last,')
    p.write_text(s)
dump=Path('/workspace/tiny-max-dumps')
shutil.rmtree(dump,ignore_errors=True);dump.mkdir()
log_path=Path('/workspace/tiny-max-server.log')
command=['max','serve','--model-path','/workspace/Ripple-tiny','--custom-architectures','/workspace/ripple',
    '--trust-remote-code','--served-model-name','ripple','--max-length','2048',
    '--max-batch-size','8','--device-memory-utilization','0.8','--no-enable-prefix-caching',
    '--no-device-graph-capture','--port','8000','--export-mefs','/workspace/mefs/tiny']
env=dict(os.environ,RIPPLE_DUMP_DIR=str(dump),OMP_NUM_THREADS='8')
start=time.perf_counter()
with log_path.open('w') as log:
    server=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,env=env,start_new_session=True)
    def drain():
        for line in server.stdout:
            log.write(line);log.flush();print(line[:2000],end='',flush=True)
    thread=threading.Thread(target=drain,daemon=True);thread.start()
    try:
        deadline=time.monotonic()+1800
        while time.monotonic()<deadline:
            if server.poll() is not None:raise RuntimeError(f'MAX server exited {server.returncode}')
            try:
                r=requests.get('http://127.0.0.1:8000/v1/models',timeout=3)
                if r.status_code==200:break
            except requests.RequestException:pass
            time.sleep(3)
        else:raise TimeoutError('MAX tiny startup exceeded 30 minutes')
        print('MAX_TINY_READY',time.perf_counter()-start,flush=True)
        tokenizer=AutoTokenizer.from_pretrained(os.environ['RIPPLE_MODEL'],local_files_only=True,trust_remote_code=True)
        prompts=json.loads(Path('/workspace/parity-prompts.json').read_text())
        results=[]
        for i,ids in enumerate(prompts):
            before=len(list(dump.glob('logits-*.npy')))
            r=requests.post('http://127.0.0.1:8000/v1/completions',json={
                'model':'ripple','prompt':ids,'temperature':0,'max_tokens':9,
                'ignore_eos':True},timeout=180)
            r.raise_for_status();body=r.json()
            text=body['choices'][0]['text']
            token_files=sorted(dump.glob('tokens-*.npy'))
            generated=np.concatenate([np.load(f).reshape(-1) for f in token_files[before+1:before+9]]).tolist()
            expected=json.loads(Path(f'/workspace/tiny-hf-{i}.json').read_text())['generated_ids']
            files=sorted(dump.glob('logits-*.npy'))
            # Warmup is complete before /v1/models becomes available.
            first=files[before]
            logits=np.load(first)[0]
            ref=np.load(f'/workspace/tiny-hf-logits-{i}.npy')
            cosine=float(np.dot(logits,ref)/(np.linalg.norm(logits)*np.linalg.norm(ref)))
            max_abs=float(np.max(np.abs(logits-ref)))
            report={'index':i,'prompt_tokens':len(ids),'generated_ids':generated,'hf_ids':expected,
                'greedy_match':generated==expected,'cosine':cosine,'max_abs':max_abs,
                'argmax_match':int(logits.argmax())==int(ref.argmax()),'response':body}
            results.append(report)
            print('TINY_GPU_PARITY',json.dumps(report),flush=True)
        report={'status':'passed' if all(x['greedy_match'] and x['cosine']>0.999 for x in results) else 'failed',
            'startup_seconds':time.perf_counter()-start,'results':results}
        Path('/workspace/tiny-gpu-gates.json').write_text(json.dumps(report,indent=2))
        assert report['status']=='passed', 'Tiny BF16 paged-cache parity did not pass'
    finally:
        import signal
        os.killpg(server.pid,signal.SIGTERM)
        try:server.wait(timeout=30)
        except subprocess.TimeoutExpired:os.killpg(server.pid,signal.SIGKILL)
        thread.join(timeout=5)
