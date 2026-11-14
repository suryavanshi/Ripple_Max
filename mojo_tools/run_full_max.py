"""Modal B200 full-model correctness or benchmark. Pass --benchmark explicitly."""
import json,os,sys,time,signal,subprocess,threading,shutil
from pathlib import Path
import numpy as np
import requests
from transformers import AutoTokenizer
assert json.loads(Path('/workspace/cpu-gates.json').read_text())['status']=='passed'
assert json.loads(Path('/workspace/tiny-gpu-gates.json').read_text())['status']=='passed'
benchmark_mode='--benchmark' in sys.argv
if benchmark_mode:
    assert json.loads(Path('/workspace/full-gpu-gates.json').read_text())['status']=='passed'
mode='benchmark' if benchmark_mode else 'parity'
dump=Path('/workspace/full-max-dumps')
env=dict(os.environ,OMP_NUM_THREADS='8')
if benchmark_mode:env.pop('RIPPLE_DUMP_DIR',None)
else:
    shutil.rmtree(dump,ignore_errors=True);dump.mkdir()
    env['RIPPLE_DUMP_DIR']=str(dump)
command=['max','serve','--model-path',os.environ['RIPPLE_MODEL'],
    '--custom-architectures','/workspace/ripple','--trust-remote-code',
    '--served-model-name','ripple','--max-length','2048','--max-batch-size','8',
    '--device-memory-utilization','0.85','--no-enable-prefix-caching',
    '--no-device-graph-capture','--port','8000']
start=time.perf_counter()
log_path=Path(f'/workspace/full-max-{mode}.log')
with log_path.open('w') as log:
    server=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
        text=True,env=env,start_new_session=True)
    def drain():
        for line in server.stdout:
            log.write(line);log.flush();print(line[:2000],end='',flush=True)
    thread=threading.Thread(target=drain,daemon=True);thread.start()
    try:
        deadline=time.monotonic()+3600
        while time.monotonic()<deadline:
            if server.poll() is not None:raise RuntimeError(f'MAX server exited {server.returncode}')
            try:
                r=requests.get('http://127.0.0.1:8000/v1/models',timeout=3)
                if r.status_code==200:break
            except requests.RequestException:pass
            time.sleep(3)
        else:raise TimeoutError('Full MAX startup exceeded 60 minutes')
        startup=time.perf_counter()-start
        print('MAX_FULL_READY',startup,flush=True)
        if benchmark_mode:
            sys.path.insert(0,'/opt/ripple-tools')
            from benchmark_server import benchmark
            import concurrent.futures
            tok=AutoTokenizer.from_pretrained(os.environ['RIPPLE_MODEL'],local_files_only=True,trust_remote_code=True)
            batch_ids=[1,2,3,4]*2
            def batch_check(i):
                expected=json.loads(Path(f'/workspace/hf-full/prompt-{i}.json').read_text())
                response=requests.post('http://127.0.0.1:8000/v1/completions',json={
                    'model':'ripple','prompt':expected['prompt_ids'],'temperature':0,
                    'max_tokens':32,'ignore_eos':True},timeout=600)
                response.raise_for_status()
                text=response.json()['choices'][0]['text']
                want=tok.decode(expected['generated_ids'],skip_special_tokens=True,clean_up_tokenization_spaces=False)
                return {'index':i,'match':text==want,'text':text,'hf_text':want}
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
                batch_parity=list(pool.map(batch_check,batch_ids))
            Path('/workspace/max-batch8-parity.json').write_text(json.dumps(batch_parity,indent=2))
            print('MAX_BATCH8_PARITY',sum(x['match'] for x in batch_parity),len(batch_parity),flush=True)
            assert all(x['match'] for x in batch_parity),'MAX batch-8 generation mismatch'
            report=benchmark('max')
            report['startup_seconds']=startup
            Path('/workspace/benchmark-max.json').write_text(json.dumps(report,indent=2))
        else:
            tokenizer=AutoTokenizer.from_pretrained(os.environ['RIPPLE_MODEL'],local_files_only=True,trust_remote_code=True)
            prompts=json.loads(Path('/workspace/parity-prompts.json').read_text())
            results=[]
            for i,ids in enumerate(prompts):
                expected=json.loads(Path(f'/workspace/hf-full/prompt-{i}.json').read_text())
                before=len(list(dump.glob('logits-*.npy')))
                r=requests.post('http://127.0.0.1:8000/v1/completions',json={
                    'model':'ripple','prompt':ids,'temperature':0,'max_tokens':33,
                    'ignore_eos':True},timeout=600)
                r.raise_for_status();body=r.json()
                token_files=sorted(dump.glob('tokens-*.npy'))
                generated=np.concatenate([np.load(f).reshape(-1) for f in token_files[before+1:before+33]]).tolist()
                first=sorted(dump.glob('logits-*.npy'))[before]
                logits=np.load(first)[0]
                ref=np.load(f'/workspace/hf-full/logits-{i}.npy')
                cosine=float(np.dot(logits,ref)/(np.linalg.norm(logits)*np.linalg.norm(ref)))
                layer_path=first.with_name(first.name.replace('logits-','layers-'))
                layers=np.load(layer_path)[:,0]
                layer_metrics=[]
                for j,layer_idx in enumerate((0,3,4,39,79)):
                    hf=np.load(f'/workspace/hf-full/layer-{layer_idx}-{i}.npy')[-1]
                    mx=layers[j]
                    c=float(np.dot(mx,hf)/(np.linalg.norm(mx)*np.linalg.norm(hf)))
                    metric={'layer':layer_idx,'cosine':c,'max_abs':float(np.max(np.abs(mx-hf)))}
                    if c<=0.99:
                        import hashlib
                        context=json.loads(Path('/workspace/fp32-calibration-context.json').read_text())
                        assert context['model_path']==os.environ['RIPPLE_MODEL']
                        assert context['prompts_sha256']==hashlib.sha256(Path('/workspace/parity-prompts.json').read_bytes()).hexdigest()
                        fp=np.load(f'/workspace/fp32-layer-{layer_idx}-{i}.npy')
                        max_error=float(np.linalg.norm(mx-fp))
                        hf_error=float(np.linalg.norm(hf-fp))
                        fp_cos=float(np.dot(mx.astype(np.float64),fp)/(np.linalg.norm(mx.astype(np.float64))*np.linalg.norm(fp)))
                        metric['fp32_calibration']={'max_bf16_fp32_cosine':fp_cos,
                            'max_fp32_l2_error':max_error,'hf_fp32_l2_error':hf_error}
                        metric['accepted_via_fp32']=fp_cos>0.99 and max_error<hf_error
                    layer_metrics.append(metric)
                result={'index':i,'prompt_tokens':len(ids),'generated_ids':generated,
                    'hf_ids':expected['generated_ids'],'greedy_match':generated==expected['generated_ids'],
                    'logit_cosine':cosine,'max_abs':float(np.max(np.abs(logits-ref))),
                    'argmax_match':int(logits.argmax())==int(ref.argmax()),'layers':layer_metrics,
                    'response':body}
                results.append(result)
                print('FULL_GPU_PARITY',json.dumps(result),flush=True)
            report={'status':'passed' if all(r['greedy_match'] and r['logit_cosine']>0.99 and all(l['cosine']>0.99 or l.get('accepted_via_fp32',False) for l in r['layers']) for r in results) else 'failed',
                'startup_seconds':startup,'results':results}
            Path('/workspace/full-gpu-gates.json').write_text(json.dumps(report,indent=2))
            assert report['status']=='passed','Full-model BF16 parity gates did not pass'
    finally:
        if server.poll() is None:
            os.killpg(server.pid,signal.SIGTERM)
            try:server.wait(timeout=30)
            except subprocess.TimeoutExpired:os.killpg(server.pid,signal.SIGKILL)
        thread.join(timeout=5)
