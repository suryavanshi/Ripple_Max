"""Update durable progress using measured artifacts, never inferred success."""
from pathlib import Path
import json,statistics
root=Path('/workspace')
def read(name):
    p=root/name
    return json.loads(p.read_text()) if p.exists() else None
cpu=read('cpu-gates.json'); tiny=read('tiny-gpu-gates.json'); full=read('full-gpu-gates.json')
vllm=read('benchmark-vllm.json'); maximum=read('benchmark-max.json')
lines=['# Ripple MAX/Mojo port status','',
       'Checkpoint: `ricursiveAI/Ripple-65B-Preview@b172323ffd63e62de9ce1ba3830dfffe493c7671`.',
       'Weights are mounted from the existing `shared-model-weights` volume; no checkpoint was downloaded for this port.',
       '', '## Validation', '',
       f'- CPU synthetic gates: **{cpu["status"] if cpu else "pending"}** (8 cases, every block and logits).',
       f'- Actual checkpoint names and shapes: **{cpu["checkpoint_tensors"] if cpu else 0} tensors**, zero missing or unused.',
       f'- Tiny BF16 teacher-forced/cache gates: **{tiny["status"] if tiny else "pending"}**.',
       '- Tiny random BF16 greedy sequences have near-tie differences. They are retained in the reports, not counted as exact greedy parity.',
       f'- Full 65B BF16 selected-layer/logit and 32-token greedy gates: **{full["status"] if full else "pending"}**.',
       '', '## Runtime scope', '',
       'MAX 26.7 / Mojo 1.2, custom ModuleV3 architecture in `ripple/`.',
       'The installed 26.7 API is `max.experimental`; it lacks the newer role-registration API, so this port uses the release-matched custom pipeline ABI.',
       'Single GPU, BF16, max serving length 2048 and max batch size 8 in this validation.',
       'Quantization, tensor parallelism, speculative decoding and the advertised 2M context are not validated.',
       '', '## Speed comparison', '',
       'One NVIDIA B300 per engine; identical BF16 checkpoint, prompts and 128 output tokens; prefix caching and speculative decoding disabled.',
       'Warmups and startup/compilation excluded. Three repeats per workload. Streaming HTTP uses returned token counts.',
       '', '| Input tokens | Concurrency | MAX output tok/s | vLLM output tok/s | MAX TTFT ms | vLLM TTFT ms |',
       '|---:|---:|---:|---:|---:|---:|']
for shape in [(128,1),(512,1),(1152,1),(512,8)]:
    row=[str(shape[0]),str(shape[1])]
    summaries=[]
    for report in (maximum,vllm):
        values=[r for r in report['rows'] if (r['input_tokens'],r['concurrency'])==shape] if report else []
        summaries.append((statistics.median(r['aggregate_output_tokens_per_second'] for r in values),
                          statistics.median(r['median_ttft_ms'] for r in values)) if values else None)
    row += [f'{s[0]:.2f}' if s else 'pending' for s in summaries]
    row += [f'{s[1]:.2f}' if s else 'pending' for s in summaries]
    lines.append('| '+' | '.join(row)+' |')
lines += ['', '## Implemented architecture differences', '',
          '- Four PeriNorms, head-sized Q/K RMSNorm, separate query and hidden widths.',
          '- Value projection from a learned blend of scaled initial embeddings and normalized block input.',
          '- FP32 sigmoid attention gate; upper-only gate clipping and symmetric up clipping before SwiGLU.',
          '- Runtime embedding scaling, untied head, local split-half RoPE and global NoPE.',
          '- Separate compact local/global paged-cache groups with per-group layer indices.',
          '- Strict bidirectional checkpoint coverage audit at actual model load.',
          '', '## Evidence', '',
          '`cpu-gates.json`, `tiny-gpu-gates.json`, `tiny-gpu-debug.json`, `hf-full/reference.json`,',
          '`full-gpu-gates.json`, `max-batch8-parity.json`, `vllm-parity.json`, and `benchmark-{max,vllm}.json`.',
          'All evidence and source reside on Modal volume `ripple-max-workspace`.', '']
(root/'PORT_STATUS.md').write_text('\n'.join(lines))
print('\n'.join(lines),flush=True)
