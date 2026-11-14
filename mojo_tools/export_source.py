"""On Modal: assemble the validated source, evidence, and unpublished Git snapshot."""
from pathlib import Path
import hashlib,json,shutil,statistics,subprocess,tarfile
root=Path('/workspace')
reports={name:json.loads((root/f'benchmark-{name}.json').read_text()) for name in ('max','vllm')}
assert json.loads((root/'full-gpu-gates.json').read_text())['status']=='passed'
assert all(x['match'] for x in json.loads((root/'max-batch8-parity.json').read_text()))
for report in reports.values():
    assert len(report['rows'])==12
    assert all(q['output_tokens']==128 for row in report['rows'] for q in row['requests'])
assert reports['max']['gpu']==reports['vllm']['gpu'],reports['max']['gpu']
subprocess.run(['python','/opt/ripple-tools/write_status.py'],check=True)
source=root/'ripple-max-source'
source.mkdir(exist_ok=True)
shutil.copytree(root/'ripple',source/'ripple',dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
shutil.copytree('/opt/ripple-tools',source/'mojo_tools',dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
for filename in ('modal_mojo_ripple.py','modal_ripple_vllm.py'):
    shutil.copyfile(Path('/opt/ripple-client')/filename,source/filename)
(source/'research/mojo').mkdir(parents=True,exist_ok=True)
for filename in ('cpu-gates.json','tiny-gpu-gates.json','tiny-gpu-debug.json','full-gpu-gates.json',
                 'full-gpu-gates-bf16-threshold.json','fp32-calibration.json','fp32-calibration-context.json',
                 'max-batch8-parity.json','vllm-parity.json','benchmark-max.json','benchmark-vllm.json','pixi.lock',
                 'parity-prompts.json','skill-inspection.txt'):
    shutil.copyfile(root/filename,source/'research/mojo'/filename)
shutil.copyfile(root/'hf-full/reference.json',source/'research/mojo/hf-reference.json')
shutil.copyfile(root/'PORT_STATUS.md',source/'PORT_STATUS.md')
mojo=subprocess.check_output(['mojo','--version'],text=True).strip()
manifest={'model_revision':'b172323ffd63e62de9ce1ba3830dfffe493c7671','gpu':reports['max']['gpu'],
          'mojo':mojo,'pixi_lock_sha256':hashlib.sha256((root/'pixi.lock').read_bytes()).hexdigest(),
          'source_sha256':{str(p.relative_to(source)):hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in (source/'ripple').glob('*.py')}}
(source/'MANIFEST.json').write_text(json.dumps(manifest,indent=2))
(source/'.gitignore').write_text('__pycache__/\n.pixi/\n*.npy\n*.safetensors\n')
(source/'README.md').write_text('''# Ripple-65B on MAX/Mojo, developed on Modal

The port defines a MAX ModuleV3 graph in Python, executed with Modular's Mojo GPU kernels.
Tested: BF16, one NVIDIA B300, 2048-token serving limit and batch sizes through 8.
See [PORT_STATUS.md](PORT_STATUS.md) for measured speed, numerical gates and limits.

## Source and artifacts

- `ripple/`: decoder graph, custom architecture registration, config, exact checkpoint adapter and hybrid paged KV integration.
- `modal_mojo_ripple.py`: cloud-only MAX development and benchmark runner.
- `modal_ripple_vllm.py`: pinned native vLLM baseline and CUDA HF reference runner.
- `mojo_tools/`: CPU tests, HF references, GPU comparisons, cache tests, common SSE benchmark and report tools.
- `research/mojo/`: measured reports, original failed-threshold evidence, FP32 explanation and exact Pixi lock.
- `MANIFEST.json`: source hashes, runtime lock hash and GPU identity.

Canonical cloud source: `/workspace/ripple` on Modal volume `ripple-max-workspace`.
The existing checkpoint is read from `shared-model-weights` at
`/models/ricursiveAI/Ripple-65B-Preview/b172323ffd63e62de9ce1ba3830dfffe493c7671`.
Builds, installs, compilation, model loading, tests and benchmarks execute on Modal.
The local files are the client, source snapshot and downloaded evidence.

## Repeat the timed comparison in the existing workspace

Use the existing authenticated Modal CLI and local Modular skills checkout.
The runner copies `research/mojo/pixi.lock` into the remote image and installs frozen dependencies there.
Set `MODULAR_SKILLS` if your checkout is at a different path.

```bash
MODULAR_SKILLS=/Users/kb/Documents/proj/git_projs/modular/skills RIPPLE_GPU=B300 \\
  modal run --detach modal_mojo_ripple.py --use-gpu \\
  --command 'python /opt/ripple-tools/run_full_max.py --benchmark'
RIPPLE_GPU=B300 modal run --detach modal_ripple_vllm.py \\
  --script-path mojo_tools/run_vllm_benchmark.py
```

Both use the pinned BF16 checkpoint, TP=1, maximum sequence length 2048,
maximum batch size 8, disabled prefix caching and no speculative decoder.
Workloads: 128/512/1152 input tokens at concurrency 1 and 512 inputs at concurrency 8;
128 generated tokens, shape warmup, three timed repeats. Startup is excluded.
Token counts come from server usage; shortened generations fail the harness.
MAX's supported pipeline uses host graph launches; vLLM uses its default compiled/CUDA-graph path.
The measured comparison covers these implementations and configurations.

```bash
modal volume get --force ripple-max-workspace benchmark-max.json research/mojo/benchmark-max.json
modal volume get --force ripple-max-workspace benchmark-vllm.json research/mojo/benchmark-vllm.json
```

To serve inside a Modal GPU container with this environment:

```bash
cd /opt/modular-skills/import-model
pixi run max serve --model-path "$RIPPLE_MODEL" --trust-remote-code \\
  --custom-architectures /workspace/ripple --max-length 2048 --max-batch-size 8 \\
  --no-enable-prefix-caching --no-device-graph-capture
```

## Correctness evidence

Eight FP32 synthetic cases compare every block and logits against the pinned HF code.
All 1,203 checkpoint names and shapes match, and the runtime coverage audit consumes every tensor.
Tiny BF16 comparisons include teacher-forced tensors and cached-versus-fresh prefixes crossing 1024 tokens.
Random-checkpoint near-tie greedy differences remain documented in those reports.
The real 65B model matches all 32 greedy tokens on all five prompts (160/160),
with selected hidden-state taps at layers 0, 3, 4, 39 and 79.
A BF16 comparison outlier at layer 39 is checked against full FP32:
MAX/FP32 cosine 0.99876 vs HF-BF16/FP32 0.98849, and MAX has lower L2 error.
The original fixed-threshold failure is retained alongside this evidence.
Mixed eight-request generation is checked before timing MAX.

MAX 26.7 exposes ModuleV3 through `max.experimental` and uses a custom pipeline;
this is the API shipped with the exact locked environment. Newer role registration is a separate migration.
Quantization, TP, speculative decoding and the advertised 2M context remain outside this validation.

Official workflows used: [import-model](https://github.com/modular/skills/tree/main/import-model),
[debug-model](https://github.com/modular/skills/tree/main/debug-model),
[benchmark-model](https://github.com/modular/skills/tree/main/benchmark-model).
''')
sha='included in project repository'
with tarfile.open(root/'ripple-max-source.tar.gz','w:gz') as archive:
    archive.add(source,arcname='ripple_max',filter=lambda info: None if '__pycache__' in info.name else info)
print('SOURCE_EXPORTED',sha,str(root/'ripple-max-source.tar.gz'),json.dumps(manifest),flush=True)
