"""BF16 Ripple reference and vLLM baseline, exclusively on Modal."""
from pathlib import Path
import json
import os
import subprocess
import modal

app = modal.App('ripple-vllm-baseline')
workspace = modal.Volume.from_name('ripple-max-workspace', create_if_missing=True, version=2)
weights = modal.Volume.from_name('shared-model-weights')
VLLM_IMAGE = os.environ.get('RIPPLE_VLLM_IMAGE', 'vllm/vllm-openai@sha256:58193a63802aaab39ed85badb914a8cff3ccc5220f0ae8c17e275a439bee630e')
image = (modal.Image.from_registry(VLLM_IMAGE,
         setup_dockerfile_commands=['RUN ln -sf /usr/bin/python3 /usr/local/bin/python'])
         # Restore vLLM's dependencies after the account's legacy Modal builder
         # injects its older Pydantic-1 web stack.
         .pip_install('pydantic==2.14.3', 'fastapi[standard]>=0.133.0,<0.137.0',
                      'starlette>=1.0.1,<1.1', 'aiohttp==3.14.5', 'typer==0.29.1',
                      'rich==15.0.0', 'cloudpickle==3.1.2', 'importlib-metadata==10.1.0')
         .entrypoint([])
         .env({'HF_HOME':'/workspace/hf', 'TOKENIZERS_PARALLELISM':'false',
               'PYTHONUNBUFFERED':'1', 'RIPPLE_MODEL':'/models/ricursiveAI/Ripple-65B-Preview/b172323ffd63e62de9ce1ba3830dfffe493c7671'})
         .add_local_dir(Path(__file__).resolve().parent / 'mojo_tools', '/opt/ripple-tools', ignore=['__pycache__']))

def execute(script):
    path=Path('/workspace/vllm-task.py')
    path.write_text(script)
    result=subprocess.run(['python',str(path)])
    workspace.commit()
    return {'exit_code':result.returncode}

@app.function(image=image,cpu=4,memory=16384,timeout=1800,
              volumes={'/workspace':workspace,'/models':weights})
def preflight(script):
    return execute(script)

@app.function(image=image,gpu=os.environ.get('RIPPLE_GPU','B200'),cpu=8,memory=131072,timeout=10800,scaledown_window=2,
              volumes={'/workspace':workspace,'/models':weights})
def gpu(script):
    return execute(script)

@app.local_entrypoint()
def main(script_path:str='',cpu_only:bool=False):
    script=(Path(script_path).read_text() if script_path else
            'import torch,transformers,vllm; print(torch.__version__,transformers.__version__,vllm.__version__); '
            'from vllm.model_executor.models import ModelRegistry; '
            'assert "RicursiveForCausalLM" in ModelRegistry.get_supported_archs(); '
            'print("Ripple native architecture registered")')
    result=(preflight if cpu_only else gpu).remote(script)
    print(json.dumps(result))
    if result['exit_code']:
        raise RuntimeError(result)
