"""Run on Modal. Identical SSE workloads for MAX and vLLM; startup excluded."""
import concurrent.futures
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import statistics
import subprocess
import time
import urllib.request

BASE='http://127.0.0.1:8000'

def request(ids, output_len=128, stream=True):
    body={'model':'ripple','prompt':ids,'temperature':0,'max_tokens':output_len,
          'ignore_eos':True,'stream':stream}
    if stream:body['stream_options']={'include_usage':True}
    else:body['return_token_ids']=True
    req=urllib.request.Request(BASE+'/v1/completions',data=json.dumps(body).encode(),
        headers={'Content-Type':'application/json'})
    begin=time.perf_counter(); first=None; chunks=[]; usage=None
    with urllib.request.urlopen(req,timeout=600) as response:
        if not stream:
            data=json.load(response)
            return {'seconds':time.perf_counter()-begin,'body':data}
        for raw in response:
            line=raw.decode().strip()
            if not line.startswith('data: '):continue
            line=line[6:]
            if line=='[DONE]':break
            data=json.loads(line)
            if data.get('usage'):usage=data['usage']
            for choice in data.get('choices',[]):
                text=choice.get('text','')
                if text:
                    if first is None:first=time.perf_counter()
                    chunks.append(text)
    end=time.perf_counter()
    if usage is None or not usage.get('completion_tokens'):
        raise RuntimeError('Server omitted completion token usage; refusing incomparable rate')
    count=usage['completion_tokens']
    if count != output_len: raise RuntimeError(f'Expected {output_len} output tokens, received {count}')
    duration=end-begin
    return {'seconds':duration,'ttft_seconds':first-begin if first else None,
            'output_tokens':count,'prompt_tokens':usage['prompt_tokens'],
            'decode_tokens_per_second':(count-1)/(end-first) if count>1 and first else None,
            'end_to_end_tokens_per_second':count/duration,
            'text':''.join(chunks)}

def benchmark(engine):
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(os.environ['RIPPLE_MODEL'],local_files_only=True,trust_remote_code=True)
    base=tok.encode('A small program processes a sequence of numbers and reports a result. '*200,
                    add_special_tokens=False)
    rows=[]
    # A unique prefix per request avoids sharing cached work even if a runtime
    # changes its default. Both servers explicitly disable prefix caching.
    for input_len,concurrency in [(128,1),(512,1),(1152,1),(512,8)]:
        inputs=[]
        for i in range(concurrency):
            prefix=tok.encode(f'Request {i}: ',add_special_tokens=False)
            inputs.append((prefix+base)[:input_len])
        # Untimed warmup for this shape.
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            list(pool.map(lambda p:request(p,16),inputs))
        for repeat in range(3):
            begin=time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
                requests=list(pool.map(lambda p:request(p,128),inputs))
            elapsed=time.perf_counter()-begin
            row={'input_tokens':input_len,'requested_output_tokens':128,'concurrency':concurrency,
                 'repeat':repeat,'wall_seconds':elapsed,
                 'aggregate_output_tokens_per_second':sum(r['output_tokens'] for r in requests)/elapsed,
                 'median_ttft_ms':1000*statistics.median(r['ttft_seconds'] for r in requests),
                 'median_decode_tokens_per_second':statistics.median(r['decode_tokens_per_second'] for r in requests),
                 'requests':requests}
            rows.append(row)
            print('BENCHMARK_ROW',json.dumps({k:v for k,v in row.items() if k!='requests'}),flush=True)
    versions={}
    for pkg in ('max','max-core','modular','torch','transformers','vllm'):
        try:versions[pkg]=importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:pass
    report={'engine':engine,'model_revision':'b172323ffd63e62de9ce1ba3830dfffe493c7671',
            'dtype':'bfloat16','tensor_parallel_size':1,'prefix_caching':False,
            'speculative_decoding':False,'versions':versions,'rows':rows,
            'gpu':subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],text=True).strip()}
    Path(f'/workspace/benchmark-{engine}.json').write_text(json.dumps(report,indent=2))
    return report

if __name__=='__main__':
    benchmark(os.environ['RIPPLE_ENGINE'])
