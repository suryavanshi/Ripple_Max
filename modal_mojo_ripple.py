"""Cloud-only MAX/Mojo bring-up. Local client launches Modal and saves artifacts.

modal run --detach modal_mojo_ripple.py --command '...'
Commands run inside the Modular import-model Pixi environment on Modal.
"""
import json
import os
import subprocess
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent
SKILLS = Path(os.environ.get("MODULAR_SKILLS", ROOT.parent / "modular" / "skills"))
if not SKILLS.exists():
    SKILLS = ROOT.parent.parent / "modular" / "skills"
MODEL = "/models/ricursiveAI/Ripple-65B-Preview/b172323ffd63e62de9ce1ba3830dfffe493c7671"
app = modal.App("ripple-max-mojo")
workspace = modal.Volume.from_name("ripple-max-workspace", create_if_missing=True, version=2)
weights = modal.Volume.from_name("shared-model-weights")
image = (
    modal.Image.from_registry("ubuntu:24.04", add_python="3.12")
    .run_commands("apt-get update && apt-get install -y curl git build-essential")
    .run_commands("curl -fsSL https://pixi.sh/install.sh | PIXI_VERSION=v0.65.0 bash")
    .env({"PATH": "/root/.pixi/bin:/usr/local/bin:/usr/bin:/bin",
          "HF_HOME": "/workspace/hf", "TOKENIZERS_PARALLELISM": "false",
          "PYTHONUNBUFFERED": "1"})
    .add_local_dir(SKILLS, "/opt/modular-skills", copy=True,
                   ignore=[".git", ".pixi", "__pycache__"])
)
lock = ROOT / "research" / "mojo" / "pixi.lock"
if lock.exists():
    image = image.add_local_file(lock, "/opt/modular-skills/import-model/pixi.lock", copy=True)
image = image.run_commands("cd /opt/modular-skills/import-model && pixi install --frozen" if lock.exists()
                           else "cd /opt/modular-skills/import-model && pixi install")
image = image.add_local_dir(ROOT / "mojo_tools", "/opt/ripple-tools", ignore=["__pycache__"])
image = image.add_local_file(ROOT / "modal_mojo_ripple.py", "/opt/ripple-client/modal_mojo_ripple.py")
image = image.add_local_file(ROOT / "modal_ripple_vllm.py", "/opt/ripple-client/modal_ripple_vllm.py")


def execute(command: str, script: str = ""):
    import os
    os.environ["RIPPLE_MODEL"] = MODEL
    Path("/workspace/logs").mkdir(parents=True, exist_ok=True)
    if script:
        Path("/workspace/task.py").write_text(script)
        command = "python /workspace/task.py"
    # No local MAX, torch, compilation, or checkpoint download.
    with Path("/workspace/logs/latest.log").open("w") as log:
        p = subprocess.Popen(["pixi", "run", "bash", "-c", command],
                             cwd="/opt/modular-skills/import-model",
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, bufsize=1)
        for line in p.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        code = p.wait()
    workspace.commit()
    return {"exit_code": code, "log": "/workspace/logs/latest.log"}


@app.function(image=image, cpu=8, memory=32768, timeout=7200,
              volumes={"/workspace": workspace, "/models": weights})
def cpu(command: str, script: str = ""):
    return execute(command, script)


@app.function(image=image, gpu=os.environ.get("RIPPLE_GPU", "B200"), cpu=8, memory=196608, timeout=10800, scaledown_window=2,
              volumes={"/workspace": workspace, "/models": weights})
def gpu(command: str, script: str = ""):
    return execute(command, script)


@app.function(image=image, gpu=os.environ.get("RIPPLE_GPU", "B200"), cpu=8, memory=32768, timeout=3600, scaledown_window=2,
              volumes={"/workspace": workspace, "/models": weights})
def gpu_small(command: str, script: str = ""):
    return execute(command, script)


@app.local_entrypoint()
def main(command: str = "python scripts/import_model.py list-archs --donors", use_gpu: bool = False,
         script_path: str = "", small_gpu: bool = False):
    script = Path(script_path).read_text() if script_path else ""
    target = (gpu_small if small_gpu else gpu) if use_gpu else cpu
    result = target.remote(command, script)
    print(json.dumps(result))
    if result["exit_code"]:
        raise RuntimeError(f"Remote command failed: {result}")
