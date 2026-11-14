"""Run on Modal: inventory installed MAX and cached checkpoint; retain donors."""
import importlib.util
import json
import os
import shutil
import struct
import subprocess
from pathlib import Path

root = Path(os.environ['RIPPLE_MODEL'])
config = json.loads((root / 'config.json').read_text())
print('PINNED_CONFIG', json.dumps(config))
index = json.loads((root / 'model.safetensors.index.json').read_text())
metadata = {}
for shard in sorted(set(index['weight_map'].values())):
    with (root / shard).open('rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        metadata.update(json.loads(f.read(n)))
metadata.pop('__metadata__', None)
Path('/workspace/checkpoint-metadata.json').write_text(json.dumps(metadata, indent=2))
print('CHECKPOINT', len(metadata), index['metadata'])
print('LAYER0_KEYS', json.dumps({k:v for k,v in metadata.items() if '.layers.0.' in k}))
for args in [['list-archs', '--match', 'RicursiveForCausalLM'], ['list-archs', '--donors'], ['check-walls', 'ricursiveAI/Ripple-65B-Preview'], ['inspect', 'ricursiveAI/Ripple-65B-Preview']]:
    p = subprocess.run(['python', 'scripts/import_model.py', *args], text=True)
    print('SKILL_EXIT', args, p.returncode, flush=True)
archs = Path(importlib.util.find_spec('max.pipelines.architectures').submodule_search_locations[0])
for name in ('olmo3', 'gemma3_modulev3', 'llama3_modulev3'):
    shutil.copytree(archs / name, Path('/workspace/donors') / name, dirs_exist_ok=True)
print('ARCHS_PATH', archs)
for name in ('arch.py', 'model_config.py', 'olmo3.py', 'layers/attention.py'):
    p = archs / 'olmo3' / name
    if p.exists():
        print('SOURCE_FILE', name, '\n', p.read_text())
shutil.copy('/opt/modular-skills/import-model/pixi.lock', '/workspace/pixi.lock')
subprocess.run(['python', '-c', 'import max,torch,transformers; print("VERSIONS",max.__version__,torch.__version__,transformers.__version__)'])
