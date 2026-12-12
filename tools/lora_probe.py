"""Build a Kaggle 4x L4 kernel that checks whether the scorer's vLLM stack loads an E4B LoRA adapter.

Usage:
  .venv/Scripts/python tools/lora_probe.py [--model gemma-4-e4b-it-qat-w4a16-ct] [--kaggle-user USER]
  .venv/Scripts/kaggle.exe kernels push -p dist/lora-probe -t 1500

The kernel reads the attached QAT checkpoint's weight_shape tensors, writes no-op adapters (lora_B all
zeros, so outputs must equal the base model) for the language-model projections only (vision and audio
towers left out), in two tensor-name layouts, and serves them with the scorer's vLLM settings (TP=4,
gemma4 parsers, enable_lora). It then sends one fixed prompt at temperature 0 to the base model and to
each adapter and logs whether each adapter loaded and whether its answer matches the base answer.
Results: /kaggle/working/run.log and probe.json. GPU quota: about 10 min of 4x L4 (charged at 2x).
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

from package import KAGGLE_USER

ROOT = Path(__file__).resolve().parent.parent
OFFICIAL_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"

TEMPLATE = r'''
import glob, json, os, pathlib, re, subprocess, sys, time, urllib.request
T0 = time.time()
MODEL_NAME = __MODEL_NAME__
LOG = open("/kaggle/working/run.log", "a", buffering=1)
def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n")
def sh(cmd, timeout=None, check=False):
    log("$", cmd[:200]); r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    out = (r.stdout[-2000:] + ("\n" + r.stderr[-2000:] if r.stderr.strip() else "")).strip()
    if out: log(out)
    if check and r.returncode != 0: raise SystemExit(f"failed rc={r.returncode}: {cmd[:120]}")
    return r
def first(pattern):
    hits = sorted(glob.glob(pattern, recursive=True)); return hits[0] if hits else None

sh("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader")
ngpu = int(subprocess.run("nvidia-smi -L | wc -l", shell=True, capture_output=True, text=True).stdout.strip() or 0)
if ngpu < 4:
    log(f"FATAL: {ngpu} GPUs, not the 4x L4 scorer shape"); sys.exit(0)
WHEELHOUSE = pathlib.Path(first("/kaggle/input/**/swegemma-*.whl")).parent
cfg = [p for p in glob.glob("/kaggle/input/**/config.json", recursive=True) if MODEL_NAME in p.lower()]
assert cfg, f"{MODEL_NAME} weights not attached"
MODEL_PATH = str(pathlib.Path(sorted(cfg)[0]).parent)
log("MODEL", MODEL_PATH)
for k, v in {"TRANSFORMERS_NO_TF": "1", "VLLM_WORKER_MULTIPROC_METHOD": "spawn", "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS": "1",
             "VLLM_ENGINE_READY_TIMEOUT_S": "1200", "VLLM_NO_USAGE_STATS": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}.items():
    os.environ[k] = v
tv = subprocess.run([sys.executable, "-c", "import torch; print(torch.__version__)"], capture_output=True, text=True).stdout.strip()
if not tv.startswith("2.10.0"):
    log(f"FATAL: image has torch {tv}, the wheelhouse vLLM needs 2.10.0"); sys.exit(0)
for pth in glob.glob("/usr/local/lib/python*/dist-packages/*cutlass*.pth"):
    try: os.unlink(pth)
    except OSError: pass
tmp = pathlib.Path("/tmp/wheelhouse"); tmp.mkdir(exist_ok=True)
for w in WHEELHOUSE.glob("*.whl"):
    if "cutlass" in w.name.lower(): continue
    name = w.name.replace("cu128", "+cu128") if ("cu128" in w.name and "+" not in w.name) else w.name
    if not (tmp / name).exists(): os.symlink(w, tmp / name)
sh(f"{sys.executable} -m pip install -q --no-deps --force-reinstall {' '.join(sorted(str(w) for w in tmp.glob('*.whl')))}", timeout=3600, check=True)

# 1. Language-model projection shapes from the QAT checkpoint.
import torch
from safetensors import safe_open
from safetensors.torch import save_file
PAT = re.compile(r"^model\.language_model\.layers\.(\d+)\.(self_attn|mlp)\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)\.weight_shape$")
shapes = {}
for f in sorted(glob.glob(MODEL_PATH + "/*.safetensors")):
    with safe_open(f, framework="pt") as st:
        for key in st.keys():
            m = PAT.match(key)
            if m:
                out_dim, in_dim = [int(x) for x in st.get_tensor(key).tolist()]
                shapes[key[: -len(".weight_shape")]] = (out_dim, in_dim)
log(f"found {len(shapes)} language-model projections; examples:", list(shapes.items())[:3])
others = set()
for f in sorted(glob.glob(MODEL_PATH + "/*.safetensors")):
    with safe_open(f, framework="pt") as st:
        others |= {k.split(".")[1] for k in st.keys() if k.startswith("model.") and ".language_model." not in k}
log("non-language-model groups in checkpoint:", sorted(others))

# 2. No-op adapters (lora_B = 0), two name layouts.
R = 8
HF = lambda mod: "base_model.model." + mod
LEGACY = lambda mod: "base_model.model." + mod.replace("model.language_model.", "language_model.model.", 1)
# name -> (tensor-name layout, lora_B scale). noop_* must match the base answer; loud_* must differ from
# it if vLLM really applies that layout's weights (a silently ignored adapter would still match).
LAYOUTS = {"noop_hf": (HF, 0.0), "noop_legacy": (LEGACY, 0.0), "loud_hf": (HF, 0.05), "loud_legacy": (LEGACY, 0.05)}
ADIR = pathlib.Path("/kaggle/working/adapters")
for name, (rename, b_scale) in LAYOUTS.items():
    tensors = {}
    for mod, (out_dim, in_dim) in shapes.items():
        tensors[rename(mod) + ".lora_A.weight"] = (torch.randn(R, in_dim) * 0.05).to(torch.bfloat16)
        tensors[rename(mod) + ".lora_B.weight"] = (torch.randn(out_dim, R) * b_scale).to(torch.bfloat16)
    d = ADIR / name; d.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(d / "adapter_model.safetensors"))
    (d / "adapter_config.json").write_text(json.dumps({
        "peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": MODEL_PATH, "r": R, "lora_alpha": R,
        "lora_dropout": 0.0, "bias": "none", "fan_in_fan_out": False, "inference_mode": True,
        "target_modules": sorted({m.rsplit(".", 1)[1] for m in shapes}),
    }, indent=1))
    log(f"wrote {name}: {len(tensors)} tensors, {sum(t.numel() for t in tensors.values()) / 1e6:.1f}M params")

# 3. Serve with the scorer's settings plus the adapters, as adk_submission does.
from adk_submission import VllmConfig, VllmServer, discover_adapters
from swegemma.config import ALLOWED_ADAPTER_EXTENSIONS
manifest = discover_adapters("/kaggle/working", adapter_extensions=ALLOWED_ADAPTER_EXTENSIONS)
log("adapter manifest:", manifest)
server = VllmServer(VllmConfig(
    model=MODEL_PATH, port=8000, host="127.0.0.1", tool_call_parser="gemma4", reasoning_parser="gemma4",
    default_chat_template_kwargs={"enable_thinking": True}, max_model_len=32768,
    dtype="bfloat16" if torch.cuda.is_bf16_supported() else "auto", gpu_memory_utilization=0.90,
    enable_auto_tool_choice=True, enable_lora=True, max_loras=4, max_lora_rank=max(R, 8),
    tensor_parallel_size=4, startup_timeout=60 * 20), adapter_manifest=manifest)
result = {"projections": len(shapes)}
try:
    ts = time.time(); server.start(); log(f"vLLM up after {time.time() - ts:.0f}s")
    result["server_started"] = True
except Exception as e:
    log(f"SERVER_FAILED {type(e).__name__}: {e}"); result["server_started"] = False; result["error"] = str(e)[:2000]
    json.dump(result, open("/kaggle/working/probe.json", "w"), indent=1); sys.exit(0)

def get(path):
    return json.load(urllib.request.urlopen("http://127.0.0.1:8000" + path, timeout=60))
def chat(model):
    body = json.dumps({"model": model, "temperature": 0, "max_tokens": 80, "messages": [
        {"role": "user", "content": "Write a Python function that returns the sum of a list. Reply with code only."}],
        "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    try:
        return json.load(urllib.request.urlopen(req, timeout=300))["choices"][0]["message"]["content"]
    except urllib.error.HTTPError as e:
        return "HTTP_ERROR " + str(e.code) + " " + e.read().decode()[:800]
    except Exception as e:
        return "ERROR " + type(e).__name__ + " " + str(e)[:800]
served = [m["id"] for m in get("/v1/models")["data"]]
log("served models:", served)
base = next((m for m in served if m not in LAYOUTS), served[0])
answers = {m: chat(m) for m in [base] + [m for m in served if m in LAYOUTS]}
for m, a in answers.items():
    log(f"ANSWER {m}: {a[:300]!r}")
result.update({"served": served, "base": base, "answers": answers,
               "matches_base": {m: answers[m] == answers[base] for m in answers if m != base}})
log("RESULT", json.dumps(result["matches_base"]))
json.dump(result, open("/kaggle/working/probe.json", "w"), indent=1)
log(f"ALL_DONE after {(time.time() - T0) / 60:.1f} min")
'''


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gemma-4-e4b-it-qat-w4a16-ct")
    ap.add_argument("--kaggle-user", default=KAGGLE_USER)
    args = ap.parse_args()
    if "e4b" not in args.model and "e2b" not in args.model:
        raise SystemExit("GPU quota is for small models only (E4B/E2B)")
    code = TEMPLATE.replace("__MODEL_NAME__", json.dumps(args.model))
    out = ROOT / "dist" / "lora-probe"
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.py").write_text(code, encoding="utf-8")
    cell = "\n".join([
        "import base64, subprocess, sys",
        f"open('/kaggle/working/run.py', 'wb').write(base64.b64decode('{base64.b64encode(code.encode()).decode()}'))",
        "p = subprocess.Popen([sys.executable, '-u', '/kaggle/working/run.py'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)",
        "for line in p.stdout:",
        "    print(line, end='')",
        "print('exit code', p.wait())",
    ])
    nb = {"cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": cell}],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
          "nbformat": 4, "nbformat_minor": 5}
    (out / "run.ipynb").write_text(json.dumps(nb), encoding="utf-8")
    meta = {"id": f"{args.kaggle_user}/gemma4-lora-probe", "title": "gemma4-lora-probe", "code_file": "run.ipynb",
            "language": "python", "kernel_type": "notebook", "machine_shape": "NvidiaL4", "is_private": True,
            "enable_gpu": True, "enable_tpu": False, "enable_internet": False, "docker_image": OFFICIAL_IMAGE,
            "dataset_sources": ["metric/gemma-4-developer-agent-wheelhouse"], "competition_sources": ["gemma-4-developer-agent"],
            "kernel_sources": [], "model_sources": [f"google/gemma-4/Other/{args.model}/2"]}
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
