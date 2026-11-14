"""Modal B200 vLLM BF16 parity and SSE benchmark with matching workloads."""
import json,os,sys,time,signal,subprocess,threading
from pathlib import Path
import requests
from transformers import AutoTokenizer
assert json.loads(Path('/workspace/cpu-gates.json').read_text())['status']=='passed'
command=['vllm','serve',os.environ['RIPPLE_MODEL'],'--trust-remote-code',
    '--served-model-name','ripple','--dtype','bfloat16','--tensor-parallel-size','1',
    '--max-model-len','2048','--max-num-seqs','8','--gpu-memory-utilization','0.85',
    '--no-enable-prefix-caching','--port','8000']
start=time.perf_counter()
with Path('/workspace/full-vllm-server.log').open('w') as log:
    server=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,start_new_session=True)
    def drain():
        for line in server.stdout:
            log.write(line);log.flush();print(line[:2000],end='',flush=True)
    thread=threading.Thread(target=drain,daemon=True);thread.start()
    try:
        deadline=time.monotonic()+3600
        while time.monotonic()<deadline:
            if server.poll() is not None:raise RuntimeError(f'vLLM server exited {server.returncode}')
            try:
                r=requests.get('http://127.0.0.1:8000/v1/models',timeout=3)
                if r.status_code==200:break
            except requests.RequestException:pass
            time.sleep(3)
        else:raise TimeoutError('vLLM startup exceeded 60 minutes')
        startup=time.perf_counter()-start
        print('VLLM_FULL_READY',startup,flush=True)
        sys.path.insert(0,'/opt/ripple-tools')
        from benchmark_server import benchmark,request
        tok=AutoTokenizer.from_pretrained(os.environ['RIPPLE_MODEL'],local_files_only=True,trust_remote_code=True)
        prompts=json.loads(Path('/workspace/parity-prompts.json').read_text())
        parity=[]
        for i,ids in enumerate(prompts):
            response=request(ids,32,stream=False)['body']
            got=response['choices'][0]['token_ids']
            want=json.loads(Path(f'/workspace/hf-full/prompt-{i}.json').read_text())['generated_ids']
            row={'index':i,'prompt_tokens':len(ids),'generated_ids':got,'hf_ids':want,'match':got==want}
            parity.append(row)
            print('VLLM_PARITY',json.dumps(row),flush=True)
        Path('/workspace/vllm-parity.json').write_text(json.dumps(parity,indent=2))
        if not all(p['match'] for p in parity):
            raise RuntimeError('vLLM greedy output did not match pinned HF reference')
        report=benchmark('vllm')
        report['startup_seconds']=startup
        Path('/workspace/benchmark-vllm.json').write_text(json.dumps(report,indent=2))
    finally:
        if server.poll() is None:
            os.killpg(server.pid,signal.SIGTERM)
            try:server.wait(timeout=30)
            except subprocess.TimeoutExpired:os.killpg(server.pid,signal.SIGKILL)
        thread.join(timeout=5)
