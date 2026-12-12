"""Build a Kaggle GPU kernel that evaluates submission dirs on the scorer's stack.

Usage:
  .venv/Scripts/python tools/gpu_eval.py NAME --tasks-file evals/dev36.txt submissions/v1 submissions/v1-nothink
  .venv/Scripts/kaggle.exe kernels push -p dist/gpueval-NAME -t <session cap s>

Do not pass --accelerator: a script kernel pushed with --accelerator NvidiaL4X4 ran on T4 x2
(2026-11-08). Like the competitors' working 4x L4 kernels, this one is a notebook with
machine_shape NvidiaL4 in its metadata. The notebook cell writes run.py and runs it in a subprocess,
so asyncio.run works outside Jupyter's event loop.

The kernel installs the official wheelhouse (vLLM 0.19.1, swegemma 0.2.11, ADK 1.36.1), serves the
model the submissions declare (all must declare the same one; the matching Kaggle model is attached)
on vLLM with TP=4, and runs each submission sequentially on the listed tasks under its own
eval_config.yaml with the subprocess sandbox, as the scorer does. Submissions are embedded as base64,
so nothing from this repo is published. The kernel is private, uses the official getting-started
notebook's pinned Kaggle image (which ships torch 2.10.0) and has internet off, as that notebook does.
Tasks run in chunks, every submission on a chunk before the next chunk starts, so a run cut short by
--budget-min still gives paired results. Always also pass push -t: a session that hits the weekly
quota is killed and its output lost.
Results: /kaggle/working/results/<sub>/c<k>/ and results.tgz, plus run.log and requests.jsonl.gz (every
chat request and response, through a logging proxy, for exact training data).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path

from package import KAGGLE_USER, declared_model

ROOT = Path(__file__).resolve().parent.parent
OFFICIAL_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"
# A private Kaggle dataset you create yourself, holding the test wheels the public cache lacks
# (the list in tools/build_sandbox.sh). Only its name is used with --kaggle-user; skip it with --public-wheels-only.
EXTRA_DATASET = f"{KAGGLE_USER}/gemma4-test-wheels"

TEMPLATE = r'''
import asyncio, base64, glob, json, os, pathlib, subprocess, sys, time
T0 = time.time()
SUBMISSIONS = __SUBMISSIONS__
TASK_IDS = __TASK_IDS__
MODEL_NAME = __MODEL_NAME__
BUDGET_MIN = __BUDGET_MIN__
CONCURRENCY = __CONCURRENCY__
REF_TOKS = __REF_TOKS__  # scorer's single-stream decode speed; None = no time scaling
FIXED_SCALE = __FIXED_SCALE__  # overrides the measured scale when set
CHUNK = __CHUNK__
PARALLEL_ARMS = __PARALLEL_ARMS__
ATTACH = __ATTACH__  # submission -> adapter folder (relative path) in an attached kernel output
EXTRA_WHEELS = __EXTRA_WHEELS__  # add the test wheels the public cache lacks (tools/gold_sweep.py)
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

sh("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; nproc; free -g | head -2")
ngpu = int(subprocess.run("nvidia-smi -L | wc -l", shell=True, capture_output=True, text=True).stdout.strip() or 0)
if ngpu < 4:
    log(f"FATAL: {ngpu} GPUs, not the 4x L4 scorer shape"); sys.exit(0)

tasks = first("/kaggle/input/**/tasks.jsonl"); assert tasks, "competition data not attached"
DATA = pathlib.Path(tasks).parent
WHEELHOUSE = pathlib.Path(first("/kaggle/input/**/swegemma-*.whl")).parent
cfg = [p for p in glob.glob("/kaggle/input/**/config.json", recursive=True) if MODEL_NAME in p.lower()]
assert cfg, f"{MODEL_NAME} weights not attached"
MODEL_PATH = str(pathlib.Path(sorted(cfg)[0]).parent)
log("DATA", DATA, "WHEELHOUSE", WHEELHOUSE, "MODEL", MODEL_PATH)
WHEELS = DATA / "wheels"

for k, v in {"LITELLM_LOCAL_MODEL_COST_MAP": "True", "TRANSFORMERS_NO_TF": "1", "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
             "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS": "1", "VLLM_ENGINE_READY_TIMEOUT_S": "1200", "VLLM_NO_USAGE_STATS": "1",
             "OTEL_SDK_DISABLED": "true", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}.items():
    os.environ[k] = v
tv = subprocess.run([sys.executable, "-c", "import torch; print(torch.__version__)"], capture_output=True, text=True).stdout.strip()
log("preinstalled torch", tv)
if not tv.startswith("2.10.0"):
    log(f"FATAL: image has torch {tv}, the wheelhouse vLLM needs 2.10.0 and internet is off"); sys.exit(0)
for pth in glob.glob("/usr/local/lib/python*/dist-packages/*cutlass*.pth") + glob.glob("/usr/local/lib/python*/site-packages/*cutlass*.pth"):
    try: os.unlink(pth)
    except OSError: pass
tmp = pathlib.Path("/tmp/wheelhouse"); tmp.mkdir(exist_ok=True)
for w in WHEELHOUSE.glob("*.whl"):
    if "cutlass" in w.name.lower(): continue
    name = w.name.replace("cu128", "+cu128") if ("cu128" in w.name and "+" not in w.name) else w.name
    if not (tmp / name).exists(): os.symlink(w, tmp / name)
sh(f"{sys.executable} -m pip install -q --no-deps --force-reinstall {' '.join(sorted(str(w) for w in tmp.glob('*.whl')))}", timeout=3600, check=True)
sh(f"{sys.executable} -c 'import torch, vllm, swegemma, google.adk; print(torch.__version__, vllm.__version__, google.adk.__version__)'", check=True)
# The subprocess sandbox never installs test dependencies from the wheel folder (install_test_dependencies returns
# early for it); its venv inherits this interpreter's packages (system_site_packages). So the test packages the
# public cache lacks go into this interpreter. --no-deps and no --upgrade: nothing the stack uses is replaced.
EXTRA_PKGS = "annotated_doc asttokens attrs dirty_equals executing inline_snapshot python_multipart typing_inspection orjson ujson"
if EXTRA_WHEELS:
    extra = pathlib.Path(first("/kaggle/input/**/dirty_equals-*.whl")).parent
    sh(f"{sys.executable} -m pip install -q --no-index --no-deps --find-links {extra} {EXTRA_PKGS}", timeout=600)
    sh(f"{sys.executable} -c 'import inline_snapshot, dirty_equals, typing_inspection; print(\"test extras importable\")'")

SUBROOT = pathlib.Path("/kaggle/working/subs")
for name, files in SUBMISSIONS.items():
    for rel, b64 in files.items():
        p = SUBROOT / name / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(base64.b64decode(b64))
import shutil
for sub, rel in ATTACH.items():  # adapters too big for the notebook come from an attached kernel's output
    hits = sorted(glob.glob(f"/kaggle/input/**/{rel}/adapter_config.json", recursive=True))
    assert hits, f"attached adapter {rel} not found under /kaggle/input"
    src = pathlib.Path(hits[0]).parent; dst = SUBROOT / sub / "adapters" / src.name
    shutil.copytree(src, dst); log("ADAPTER", sub, "<-", src, sorted(f.name for f in dst.iterdir()))

import litellm, torch, yaml
litellm.drop_params = True
from adk_submission import VllmConfig, VllmServer, discover_adapters
from swegemma.config import ALLOWED_ADAPTER_EXTENSIONS, EvalConfig, build_submission_limits
from swegemma.evaluate import Evaluator
from adk_submission.discovery import discover_declared_models
from google.adk.agents.context_cache_config import ContextCacheConfig
from google.adk.apps._configs import EventsCompactionConfig

if EXTRA_WHEELS:  # grade three gold patches first, to confirm the test extras took
    import shutil, tempfile
    import swegemma.evaluate as sev
    from adk_submission import ModelRegistry
    CHECK = ["fastapi_14512", "fastapi_12942", "rich_3067"]  # needs inline_snapshot, needs dirty_equals, plain
    orig_agent = Evaluator._run_agent_sandbox
    async def _gold(self, task, *a, **kw):
        return task.patch, None, sev.SessionTrace()
    Evaluator._run_agent_sandbox = _gold
    lim, gc = build_submission_limits()
    try:
        r = asyncio.run(Evaluator(EvalConfig(
            tasks_path=pathlib.Path(tasks), snapshots_dir=DATA / "snapshots", results_dir=pathlib.Path("/kaggle/working/wheelcheck"),
            submission_dir=SUBROOT / next(iter(SUBMISSIONS)), models=ModelRegistry(), sandbox="subprocess", wheels_dir=WHEELS,
            graph_dir=str(DATA / "graphs"), embeddings_dir=str(DATA / "embeddings"), limits=lim, generation_constraints=gc,
            task_ids=CHECK, concurrency=3, display_mode="quiet", verbose=False)).run())
        ok = r.resolved
    except Exception as e:
        log("WHEELCHECK error", type(e).__name__, e); ok = 0
    Evaluator._run_agent_sandbox = orig_agent
    if ok >= 2:  # rich_3067 alone passing means the extra wheels did not help; 0 means they broke the set
        log(f"WHEELCHECK ok: {ok}/{len(CHECK)} gold patches pass with {WHEELS}")
    else:
        log(f"WHEELCHECK FAILED: {ok}/{len(CHECK)} gold patches pass; the test extras did not take, so tasks that need them stay ungradable")

# The scorer passes this architecture override when serving the 12B model (getting-started notebook).
MODEL_VLLM_EXTRA_ARGS = {"gemma-4-12b-it-qat-w4a16-ct": ["--hf-overrides", '{"architectures": ["Gemma4ForCausalLM"], "model_type": "gemma4"}']}
from adk_submission.discovery import AdapterManifest
MANIFEST = AdapterManifest(adapters={})
for name in SUBMISSIONS:  # one vLLM serves every arm: the union of the submissions' adapters
    for an, info in discover_adapters(str(SUBROOT / name), adapter_extensions=ALLOWED_ADAPTER_EXTENSIONS).adapters.items():
        assert an not in MANIFEST.adapters or MANIFEST.adapters[an].size_bytes == info.size_bytes, f"adapter name clash: {an}"
        MANIFEST.adapters.setdefault(an, info)
log("served adapters:", sorted(MANIFEST.adapters))
server = VllmServer(VllmConfig(
    model=MODEL_PATH, port=8000, host="127.0.0.1", tool_call_parser="gemma4", reasoning_parser="gemma4",
    default_chat_template_kwargs={"enable_thinking": True}, max_model_len=32768,
    dtype="bfloat16" if torch.cuda.is_bf16_supported() else "auto", gpu_memory_utilization=0.90,
    enable_auto_tool_choice=True, enable_lora=True, max_loras=8, max_lora_rank=128,
    tensor_parallel_size=4, startup_timeout=60 * 20, extra_args=list(MODEL_VLLM_EXTRA_ARGS.get(MODEL_NAME, []))),
    adapter_manifest=MANIFEST)
ts = time.time(); server.start(); log(f"vLLM up after {time.time() - ts:.0f}s")

import threading, urllib.request
METRIC_KEYS = ("num_requests_running", "num_requests_waiting", "kv_cache_usage_perc", "gpu_cache_usage_perc",
               "prefix_cache_hits_total", "prefix_cache_queries_total", "generation_tokens_total", "prompt_tokens_total")
def vllm_metrics():
    """Log vLLM load once a minute, so the next run can pick its concurrency from evidence."""
    prev = {}
    while True:
        time.sleep(60)
        try:
            text = urllib.request.urlopen("http://127.0.0.1:8000/metrics", timeout=10).read().decode()
        except Exception as e:
            log(f"METRICS unavailable: {e}"); continue
        vals = {}
        for line in text.splitlines():
            if line.startswith("#"):
                continue
            for key in METRIC_KEYS:
                if line.startswith("vllm:" + key):
                    try:
                        vals[key] = vals.get(key, 0.0) + float(line.rsplit(" ", 1)[1])
                    except ValueError:
                        pass
        rate = {k: vals[k] - prev.get(k, vals[k]) for k in ("generation_tokens_total", "prompt_tokens_total",
                                                            "prefix_cache_hits_total", "prefix_cache_queries_total") if k in vals}
        hit = rate.get("prefix_cache_hits_total", 0) / max(1.0, rate.get("prefix_cache_queries_total", 0))
        kv = vals.get("kv_cache_usage_perc", vals.get("gpu_cache_usage_perc", -1))
        log(f"METRICS running={vals.get('num_requests_running', -1):.0f} waiting={vals.get('num_requests_waiting', -1):.0f} "
            f"kv={kv:.2f} gen_tok/min={rate.get('generation_tokens_total', 0):.0f} "
            f"prompt_tok/min={rate.get('prompt_tokens_total', 0):.0f} prefix_hit={hit:.2f}")
        prev = vals
threading.Thread(target=vllm_metrics, daemon=True).start()

# Logging proxy on :8001 in front of vLLM: every chat request and its response, exactly as sent and returned
# (including compaction-summary calls), so any eval run doubles as exact training data.
import gzip, http.server, urllib.error
REQLOG = gzip.open("/kaggle/working/requests.jsonl.gz", "at", encoding="utf-8"); REQLOCK = threading.Lock()
class LogProxy(http.server.BaseHTTPRequestHandler):
    def _forward(self, body=None):
        hdrs = {k: v for k, v in self.headers.items() if k.lower() in ("content-type", "authorization", "accept")}
        req = urllib.request.Request("http://127.0.0.1:8000" + self.path, data=body, headers=hdrs, method=self.command)
        try:
            resp = urllib.request.urlopen(req, timeout=3600); code, ctype = resp.status, resp.headers.get("Content-Type", "")
        except urllib.error.HTTPError as e:
            resp, code, ctype = e, e.code, e.headers.get("Content-Type", "")
        self.send_response(code); self.send_header("Content-Type", ctype or "application/json"); self.send_header("Connection", "close")
        self.end_headers()
        out = b""
        while True:
            chunk = resp.read(65536)
            if not chunk: break
            self.wfile.write(chunk); self.wfile.flush(); out += chunk
        return code, out
    def do_GET(self):
        self._forward()
    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        t = time.time(); code, out = self._forward(body)
        if self.path.endswith("/chat/completions"):
            try:
                rec = {"t": t, "s": round(time.time() - t, 2), "code": code, "req": json.loads(body)}
                try: rec["resp"] = json.loads(out)
                except ValueError: rec["resp_text"] = out.decode("utf-8", "replace")
                with REQLOCK: REQLOG.write(json.dumps(rec, ensure_ascii=False) + "\n"); REQLOG.flush()
            except Exception as e:
                log("REQLOG error", e)
    def log_message(self, *a):
        pass
class ThreadingServer(http.server.ThreadingHTTPServer):
    daemon_threads = True
threading.Thread(target=ThreadingServer(("127.0.0.1", 8001), LogProxy).serve_forever, daemon=True).start()
log("request log proxy on :8001 -> vLLM :8000")

def bench(n, ctx_words=5000):
    """Per-stream decode speed with n requests in flight, each over a long context (about 10k tokens, as agent
    calls carry), straight to vLLM. Each stream first caches its own prompt, then the timed call reuses that
    prefix, as agent turns do (prefix-cache hit rate 0.9 in the 31B run). Short prompts overstated the speed
    1.8x on 2026-11-09 (31 tok/s benchmarked, 17 tok/s measured during the eval)."""
    import concurrent.futures
    mid = json.loads(urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=60).read())["data"][0]["id"]
    def req(i, max_tokens):
        text = f"Stream {i}. " + " ".join(str((i * 7919 + j * 104729) % 100003) for j in range(ctx_words))
        body = json.dumps({"model": mid, "max_tokens": max_tokens, "temperature": 0, "ignore_eos": True,
                           "chat_template_kwargs": {"enable_thinking": False},
                           "messages": [{"role": "user", "content": text + "\nNow write the numbers from 1 to 1000."}]}).encode()
        t = time.time()
        r = json.loads(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions", body,
                                              {"Content-Type": "application/json"}), timeout=900).read())
        return r["usage"]["completion_tokens"] / (time.time() - t), r["usage"]["prompt_tokens"]
    with concurrent.futures.ThreadPoolExecutor(n) as ex:
        list(ex.map(lambda i: req(i, 1), range(n)))  # cache each stream's prefix
        res = list(ex.map(lambda i: req(i, 400), range(n)))
    speeds = sorted(r[0] for r in res)
    log(f"bench: {n} streams, prompt {res[0][1]} tokens, per-stream {speeds[0]:.1f}-{speeds[-1]:.1f} tok/s")
    return speeds[len(speeds) // 2]
SCALE = 1.0
if FIXED_SCALE:
    SCALE = FIXED_SCALE
    log(f"TIME_SCALE {SCALE:.2f}: fixed by --time-scale")
elif REF_TOKS:
    inflight = CONCURRENCY * (len(SUBMISSIONS) if PARALLEL_ARMS else 1)
    try:
        toks = bench(inflight)
        SCALE = max(1.0, REF_TOKS / toks)
        log(f"TIME_SCALE {SCALE:.2f}: {toks:.1f} tok/s per stream with {inflight} in flight, scorer reference {REF_TOKS} tok/s")
    except Exception as e:
        SCALE = 1.5
        log(f"TIME_SCALE {SCALE:.2f}: benchmark failed ({type(e).__name__}: {e}), using a fixed scale")

def make_config(name, chunk_ids, k):
    sub = SUBROOT / name
    ev = yaml.safe_load((sub / "eval_config.yaml").read_text()); ev = ev.get("evaluation", ev)
    declared = set(discover_declared_models(str(sub)))  # compared verbatim: the compiler looks the name up as written
    assert declared == {MODEL_NAME}, f"{name} declares {sorted(declared)}; this kernel serves {MODEL_NAME}"
    port0 = server.config.port; object.__setattr__(server.config, "port", 8001)  # clients go through the log proxy
    try:
        models = server.create_model_registry(aliases=[MODEL_NAME], model_prefix="openai/", api_key="EMPTY")
    finally:
        object.__setattr__(server.config, "port", port0)
    limits, gen = build_submission_limits()
    turns = ev.get("max_turns", ev.get("max_llm_calls"))
    out = pathlib.Path(f"/kaggle/working/results/{name}/c{k}")
    cfg = EvalConfig(
        tasks_path=pathlib.Path(tasks), snapshots_dir=DATA / "snapshots", results_dir=out,
        submission_dir=sub, models=models, sandbox="subprocess",
        timeout_seconds=ev.get("timeout_seconds"), max_time_minutes=ev["max_time_minutes"] * SCALE if ev.get("max_time_minutes") else None,
        max_tool_calls=ev.get("max_tool_calls"), max_turns=int(turns) if turns is not None else None,
        limits=limits, generation_constraints=gen,
        adapter_manifest=discover_adapters(str(sub), adapter_extensions=ALLOWED_ADAPTER_EXTENSIONS),
        context_cache_config=ContextCacheConfig(min_tokens=2048, ttl_seconds=1800, cache_intervals=10),
        events_compaction_config=EventsCompactionConfig(compaction_interval=15, overlap_size=2, token_threshold=14336, event_retention_size=5),
        graph_dir=str(DATA / "graphs"), embeddings_dir=str(DATA / "embeddings"), wheels_dir=WHEELS,
        task_ids=chunk_ids, concurrency=CONCURRENCY, display_mode="quiet", verbose=False)
    log(f"RUN {name} c{k}: eval={ev} tasks={len(chunk_ids)} concurrency={CONCURRENCY}")
    return cfg

async def run_one(name, chunk_ids, k, timeout_s):
    t = time.time()
    try:
        res = await asyncio.wait_for(Evaluator(make_config(name, chunk_ids, k)).run(), timeout=timeout_s)
        log(f"RUN_DONE {name} c{k}: resolved {res.resolved}/{res.total} in {(time.time() - t) / 60:.1f} min")
    except Exception as e:
        log(f"RUN_FAILED {name} c{k}: {type(e).__name__}: {e}")

async def run_chunk(chunk_ids, k, timeout_s):
    if PARALLEL_ARMS:  # every arm at once, each with CONCURRENCY tasks in flight
        await asyncio.gather(*(run_one(n, chunk_ids, k, timeout_s) for n in SUBMISSIONS))
    else:
        for n in SUBMISSIONS:
            await run_one(n, chunk_ids, k, max(60, (BUDGET_MIN - (time.time() - T0) / 60) * 60))

chunks = [TASK_IDS[i:i + CHUNK] for i in range(0, len(TASK_IDS), CHUNK)]
pair_min = []
for k, chunk_ids in enumerate(chunks):
    left = BUDGET_MIN - (time.time() - T0) / 60
    need = 1.25 * max(pair_min) if pair_min else 0
    if left < need or left < 3:
        log(f"STOP before chunk {k}: {left:.0f} min left, a chunk took up to {max(pair_min or [0]):.0f} min"); break
    t = time.time()
    asyncio.run(run_chunk(chunk_ids, k, max(60, left * 60)))
    pair_min.append((time.time() - t) / 60)
    sh("cd /kaggle/working && tar -czf results.tgz results")
with REQLOCK: REQLOG.close()  # finish the gzip stream (records were flushed one by one)
log(f"ALL_DONE after {(time.time() - T0) / 60:.1f} min, {len(pair_min)} of {len(chunks)} chunks")
'''


# --tasks-kernel: the out-of-distribution tasks built by tools/ood_build.py. Applied to the generated code only
# when the option is given, so the default kernel stays byte-identical. The packages those repositories need were
# installed on a CPU kernel with every existing package pinned; here they go into this interpreter from the
# attached wheels with --no-deps, which the subprocess sandbox then inherits (as the extra test wheels do).
OOD_SETUP = r'''
OOD_TASKS = first("/kaggle/input/**/ood/tasks.jsonl"); assert OOD_TASKS, "tasks kernel output (ood/tasks.jsonl) not attached"
DATA = pathlib.Path(OOD_TASKS).parent; tasks = OOD_TASKS
log("OOD tasks", tasks, sum(1 for _ in open(tasks)), "snapshots", len(list((DATA / "snapshots").glob("*.tgz"))))
import re
# pip -r is all or nothing: one pin without a wheel (nasbench==1.0 in build-v1) silently dropped every package.
norm = lambda s: re.sub(r"[-_.]+", "_", s).lower()
have = {(norm(w.name.split("-")[0]), w.name.split("-")[1]) for w in (DATA / "wheels").glob("*.whl")}
want = [l.strip() for l in (DATA / "added_packages.txt").read_text().splitlines() if "==" in l]
ok = [r for r in want if (norm(r.split("==")[0]), r.split("==")[1]) in have]
log("OOD extra packages:", len(ok), "of", len(want), "have wheels; no wheel:", sorted(set(want) - set(ok)))
if ok:
    pathlib.Path("/tmp/ood_req.txt").write_text("\n".join(ok) + "\n")
    sh(f"{sys.executable} -m pip install -q --no-index --no-deps --find-links {DATA / 'wheels'} -r /tmp/ood_req.txt", timeout=1800, check=True)
sh(f"{sys.executable} -c 'import torch, vllm, swegemma, google.adk; print(\"stack still imports\", torch.__version__, vllm.__version__)'", check=True)
'''
OOD_ANCHOR = "\nSUBROOT = pathlib.Path(\"/kaggle/working/subs\")\n"
OOD_WHEELCHECK = "if EXTRA_WHEELS:  # grade three gold patches first, to confirm the test extras took\n"


def apply_ood(code: str) -> str:
    """Point the kernel at the attached OOD tasks and skip the competition-only wheel check."""
    assert code.count(OOD_ANCHOR) == 1 and code.count(OOD_WHEELCHECK) == 1, "gpu_eval template changed; update apply_ood"
    code = code.replace(OOD_ANCHOR, "\n" + OOD_SETUP.strip("\n") + "\n" + OOD_ANCHOR.lstrip("\n"))
    return code.replace(OOD_WHEELCHECK, "if False:  # competition-only wheel check, skipped for --tasks-kernel tasks\n")


def adapter_digest(sub: Path) -> dict[str, str]:
    """Adapter files of a submission (path -> sha1). The kernel's vLLM server mounts one set for all."""
    root = sub / "adapters"
    if not root.is_dir():
        return {}
    return {f.relative_to(sub).as_posix(): hashlib.sha1(f.read_bytes()).hexdigest()
            for f in sorted(root.rglob("*")) if f.is_file()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("submissions", nargs="+", type=Path)
    ap.add_argument("--tasks-file", type=Path, required=True)
    ap.add_argument("--concurrency", type=int, default=1,
                    help="tasks in parallel; the scorer uses 1, so more changes per-task timing")
    ap.add_argument("--chunk", type=int, default=8, help="tasks per chunk (all submissions run each chunk)")
    ap.add_argument("--budget-min", type=float, default=600,
                    help="minutes from kernel start after which no new chunk starts")
    ap.add_argument("--shuffle", type=int, default=None, help="shuffle the task order with this seed")
    ap.add_argument("--kaggle-user", default=KAGGLE_USER,
                    help="Kaggle username that pushes the kernel (each teammate uses their own quota)")
    ap.add_argument("--attach-adapter", action="append", default=[], metavar="SUB=OWNER/KERNEL:DIR",
                    help="copy adapter folder DIR (e.g. adapters/e4b-sft-v1) from kernel OWNER/KERNEL's output into "
                         "submission SUB's adapters/ at run time (adapters exceed the 1 MB kernel source cap)")
    ap.add_argument("--scorer-toks", type=float, default=None, metavar="TOK_S",
                    help="stretch max_time_minutes by TOK_S / the per-stream decode speed measured at the eval's own "
                         "concurrency, so the per-task cap bites as on the scorer (one task at a time); e.g. 30 for 31B")
    ap.add_argument("--time-scale", type=float, default=None,
                    help="stretch max_time_minutes by this fixed factor (overrides --scorer-toks)")
    ap.add_argument("--public-wheels-only", action="store_true",
                    help="grade with the public wheel cache alone, as runs before 2026-11-09 did (some tasks cannot pass)")
    ap.add_argument("--parallel-arms", action="store_true",
                    help="run every submission on a chunk at the same time (each with --concurrency tasks)")
    ap.add_argument("--tasks-kernel", default=None, metavar="OWNER/KERNEL",
                    help="take tasks.jsonl, snapshots and dependency wheels from that kernel's ood/ output "
                         "(tools/ood_build.py) instead of the competition data; the competition stays attached")
    args = ap.parse_args()

    dirs = [(ROOT / d).resolve() if not d.is_absolute() else d for d in args.submissions]
    if len({d.name for d in dirs}) != len(dirs):
        raise SystemExit("submission folder names must be unique (they name the results)")
    # Check before encoding anything, so a mismatch fails fast.
    models = {declared_model(d) for d in dirs}
    if len(models) != 1:
        raise SystemExit(f"one kernel serves one model; these submissions declare {sorted(models)}")
    model = models.pop()
    names = {}
    for d in dirs:  # one vLLM serves the union of all adapters, so a name must mean the same files everywhere
        for rel, digest in adapter_digest(d).items():
            if names.setdefault(rel, digest) != digest:
                raise SystemExit(f"{rel} differs between submissions")
    attach, kernels = {}, []
    for spec in args.attach_adapter:
        sub, _, ref = spec.partition("=")
        kernel, _, rel = ref.partition(":")
        if sub not in {d.name for d in dirs} or kernel.count("/") != 1 or not rel:
            raise SystemExit(f"bad --attach-adapter {spec!r}")
        attach[sub] = rel.strip("/")
        kernels.append(kernel)
    # An attached submission's adapter comes from the kernel output at run time; a local copy (kept for
    # package.py's hashes) must not be embedded.
    subs = {
        d.name: {f.relative_to(d).as_posix(): base64.b64encode(f.read_bytes()).decode()
                 for f in sorted(d.rglob("*")) if f.is_file() and "__pycache__" not in f.parts
                 and not (d.name in attach and f.relative_to(d).parts[0] == "adapters")}
        for d in dirs
    }
    task_ids = [t.strip() for t in (ROOT / args.tasks_file).read_text().split() if t.strip()]
    if args.shuffle is not None:
        import random
        random.Random(args.shuffle).shuffle(task_ids)
    code = (TEMPLATE.replace("__SUBMISSIONS__", json.dumps(subs)).replace("__TASK_IDS__", json.dumps(task_ids))
            .replace("__MODEL_NAME__", json.dumps(model)).replace("__CONCURRENCY__", str(args.concurrency))
            .replace("__CHUNK__", str(args.chunk)).replace("__BUDGET_MIN__", str(args.budget_min))
            .replace("__PARALLEL_ARMS__", str(bool(args.parallel_arms))).replace("__ATTACH__", json.dumps(attach))
            .replace("__EXTRA_WHEELS__", str(not args.public_wheels_only))
            .replace("__REF_TOKS__", repr(args.scorer_toks)).replace("__FIXED_SCALE__", repr(args.time_scale)))

    if args.tasks_kernel:
        if args.tasks_kernel.count("/") != 1:
            raise SystemExit(f"bad --tasks-kernel {args.tasks_kernel!r}")
        kernels.append(args.tasks_kernel)
        code = apply_ood(code)

    if len(code) > 450_000:  # the notebook holds it base64-encoded; Kaggle caps kernel source at 1 MB
        raise SystemExit(f"kernel source too large ({len(code) / 1e6:.1f} MB): attach adapters with --attach-adapter")
    out = ROOT / "dist" / f"gpueval-{args.name}"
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
        "id": f"{args.kaggle_user}/gemma4-gpueval-{args.name}",
        "title": f"gemma4-gpueval-{args.name}",
        "code_file": "run.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "machine_shape": "NvidiaL4",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        # The getting-started notebook's pinned image; it ships the torch 2.10.0 the wheelhouse vLLM needs.
        "docker_image": OFFICIAL_IMAGE,
        "dataset_sources": ["metric/gemma-4-developer-agent-wheelhouse"]
                           # each account holds its own private copy of the test wheels (same slug, so same mount)
                           + ([] if args.public_wheels_only else [f"{args.kaggle_user}/{EXTRA_DATASET.split('/')[1]}"]),
        "competition_sources": ["gemma-4-developer-agent"],
        "kernel_sources": sorted(set(kernels)),
        "model_sources": [f"google/gemma-4/Other/{model}/2"],
    }
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"wrote {out}: {len(subs)} submissions x {len(task_ids)} tasks on {model}")


if __name__ == "__main__":
    main()
