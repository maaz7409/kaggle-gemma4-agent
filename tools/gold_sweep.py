"""Build a CPU-only Kaggle kernel that grades each task's gold patch in the GPU rig's environment.

Usage:
  .venv/Scripts/python tools/gold_sweep.py NAME [--tasks-file FILE] [--concurrency 4]
  .venv/Scripts/kaggle.exe kernels push -p dist/goldsweep-NAME

Why: tools/gpu_eval.py grades with the competition's public wheel cache (DATA/wheels), which lacks test
dependencies the scorer's private cache has (inline_snapshot, dirty_equals, typing_inspection, ...). Tasks
whose tests import them can never pass in the rig, whatever the patch. The local rig adds them
(tools/build_sandbox.sh); a private Kaggle dataset (EXTRA_DATASET in gpu_eval.py) holds the same wheels for Kaggle.

The kernel installs the official wheelhouse, then grades with the subprocess sandbox, as gpu_eval does,
once per arm: the gold patch as gpu_eval graded before 2026-11-09 ("gold-public"), then with the extra
test packages installed into the kernel's Python ("gold-fixed"), and the unpatched repo with them
("null-fixed"). No model is served and no GPU is attached, so it costs no GPU quota.
Results: /kaggle/working/results/<arm>/ (task_results.jsonl, test_outputs/) and results.tgz.
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

from gpu_eval import EXTRA_DATASET, KAGGLE_USER, OFFICIAL_IMAGE

ROOT = Path(__file__).resolve().parent.parent
SUBMISSION = "submissions/v5-e4b"  # the harness wants a submission dir; with the agent replaced it is never run
# The subprocess sandbox inherits this interpreter's packages and never installs test dependencies from the
# wheel folder, so "fixed" means the extra test packages pip-installed into the kernel's Python (as gpu_eval
# does), after the "public" arm has run.
ARMS = [("gold-public", "public", "gold"), ("gold-fixed", "fixed", "gold"), ("null-fixed", "fixed", "null")]
EXTRA_PKGS = "annotated_doc asttokens attrs dirty_equals executing inline_snapshot python_multipart typing_inspection orjson ujson"

TEMPLATE = r'''
import asyncio, base64, glob, json, os, pathlib, shutil, subprocess, sys, tempfile, time
T0 = time.time()
TASK_IDS = __TASK_IDS__
EXTRA_PKGS = __EXTRA_PKGS__
ARMS = __ARMS__
CONCURRENCY = __CONCURRENCY__
SUB = __SUB__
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

sh("nproc; free -g | head -2; python3 --version")
tasks = first("/kaggle/input/**/tasks.jsonl"); assert tasks, "competition data not attached"
DATA = pathlib.Path(tasks).parent
WHEELHOUSE = pathlib.Path(first("/kaggle/input/**/swegemma-*.whl")).parent
EXTRA = pathlib.Path(first("/kaggle/input/**/dirty_equals-*.whl")).parent
log("DATA", DATA, "WHEELHOUSE", WHEELHOUSE, "EXTRA", EXTRA, sorted(p.name for p in EXTRA.glob("*.whl")))
for k, v in {"LITELLM_LOCAL_MODEL_COST_MAP": "True", "TRANSFORMERS_NO_TF": "1", "OTEL_SDK_DISABLED": "true"}.items():
    os.environ[k] = v
for pth in glob.glob("/usr/local/lib/python*/dist-packages/*cutlass*.pth") + glob.glob("/usr/local/lib/python*/site-packages/*cutlass*.pth"):
    try: os.unlink(pth)
    except OSError: pass
tmp = pathlib.Path("/tmp/wheelhouse"); tmp.mkdir(exist_ok=True)
for w in WHEELHOUSE.glob("*.whl"):
    if "cutlass" in w.name.lower(): continue
    name = w.name.replace("cu128", "+cu128") if ("cu128" in w.name and "+" not in w.name) else w.name
    if not (tmp / name).exists(): os.symlink(w, tmp / name)
sh(f"{sys.executable} -m pip install -q --no-deps --force-reinstall {' '.join(sorted(str(w) for w in tmp.glob('*.whl')))}", timeout=3600, check=True)
sh(f"{sys.executable} -c 'import swegemma, google.adk; print(google.adk.__version__)'", check=True)

subdir = pathlib.Path("/kaggle/working/sub")
for rel, b64 in SUB.items():
    p = subdir / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(base64.b64decode(b64))

installed = False
def wheelset(kind):
    global installed
    if kind != "public" and not installed:
        sh(f"{sys.executable} -m pip install -q --no-index --no-deps --find-links {EXTRA} {EXTRA_PKGS}", timeout=600)
        sh(f"{sys.executable} -c 'import inline_snapshot, dirty_equals, typing_inspection; print(1)'")
        installed = True
    return DATA / "wheels"

import swegemma.evaluate as sev
from swegemma.config import EvalConfig, build_submission_limits
from swegemma.evaluate import Evaluator
from adk_submission import ModelRegistry

async def gold(self, task, *a, **kw):
    return task.patch, None, sev.SessionTrace()
Evaluator._run_agent_sandbox = gold

summary = {}
for arm, kind, mode in ARMS:
    for c in glob.glob(os.path.join(tempfile.gettempdir(), "swegemma_sp_cache*")):  # unpacked-wheel cache, per wheel set
        shutil.rmtree(c, ignore_errors=True)
    out = pathlib.Path(f"/kaggle/working/results/{arm}")
    limits, gen = build_submission_limits()
    cfg = EvalConfig(tasks_path=pathlib.Path(tasks), snapshots_dir=DATA / "snapshots", results_dir=out,
                     submission_dir=subdir, models=ModelRegistry(), sandbox="subprocess", wheels_dir=wheelset(kind),
                     graph_dir=str(DATA / "graphs"), embeddings_dir=str(DATA / "embeddings"), limits=limits,
                     generation_constraints=gen, skip_agent_patch=(mode == "null"), task_ids=TASK_IDS,
                     concurrency=CONCURRENCY, display_mode="quiet", verbose=False)
    t = time.time(); log(f"ARM {arm}: wheels={cfg.wheels_dir} mode={mode} tasks={len(TASK_IDS) if TASK_IDS else 'all'}")
    try:
        res = asyncio.run(Evaluator(cfg).run())
        log(f"ARM_DONE {arm}: resolved {res.resolved}/{res.total} in {(time.time() - t) / 60:.1f} min")
    except Exception as e:
        log(f"ARM_FAILED {arm}: {type(e).__name__}: {e}")
    rows = [json.loads(l) for f in out.rglob("task_results.jsonl") for l in open(f)]
    summary[arm] = sorted(r["instance_id"] for r in rows if r.get("resolved"))
    json.dump(summary, open("/kaggle/working/summary.json", "w"), indent=1)
    sh("cd /kaggle/working && tar -czf results.tgz results summary.json")
log(f"ALL_DONE after {(time.time() - T0) / 60:.1f} min", {a: len(v) for a, v in summary.items()})
'''


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--tasks-file", type=Path, default=None, help="default: every task in tasks.jsonl")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--kaggle-user", default=KAGGLE_USER)
    args = ap.parse_args()

    sub = ROOT / SUBMISSION
    files = {f.relative_to(sub).as_posix(): base64.b64encode(f.read_bytes()).decode()
             for f in sorted(sub.rglob("*")) if f.is_file() and "__pycache__" not in f.parts
             and f.relative_to(sub).parts[0] != "adapters"}
    task_ids = None
    if args.tasks_file:
        task_ids = [t.strip() for t in (ROOT / args.tasks_file).read_text().split() if t.strip()]
    code = (TEMPLATE.replace("__TASK_IDS__", repr(task_ids)).replace("__ARMS__", json.dumps(ARMS))
            .replace("__CONCURRENCY__", str(args.concurrency)).replace("__EXTRA_PKGS__", repr(EXTRA_PKGS)).replace("__SUB__", json.dumps(files)))
    out = ROOT / "dist" / f"goldsweep-{args.name}"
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
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 4}
    (out / "run.ipynb").write_text(json.dumps(nb), encoding="utf-8")
    meta = {
        "id": f"{args.kaggle_user}/gemma4-goldsweep-{args.name}",
        "title": f"gemma4-goldsweep-{args.name}",
        "code_file": "run.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": False,
        "docker_image": OFFICIAL_IMAGE,
        "dataset_sources": ["metric/gemma-4-developer-agent-wheelhouse", EXTRA_DATASET],
        "competition_sources": ["gemma-4-developer-agent"],
    }
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"wrote {out}: {len(ARMS)} arms x {len(task_ids) if task_ids else 'all'} tasks, CPU only")


if __name__ == "__main__":
    main()
