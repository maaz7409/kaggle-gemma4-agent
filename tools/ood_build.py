"""Build a CPU-only Kaggle kernel that turns mined out-of-distribution candidates into validated rig tasks.

Usage:
  .venv/Scripts/python -X utf8 tools/ood_build.py select [--per-repo 16] [--out runs/ood/ds/ood_candidates.jsonl]
  (cd runs/ood/ds && ../../../.venv/Scripts/kaggle datasets create -p .)   # or "datasets version -p . -m ..."
  .venv/Scripts/python -X utf8 tools/ood_build.py notebook NAME
  (cd dist/ood-build-NAME && ../../.venv/Scripts/kaggle kernels push -p .)

Why: the hidden test tasks come from private, Google-internal-looking repositories, so the fastapi/rich tasks in
the competition data do not predict the board (docs/STATUS.md, "Research sweep, 2026-11-10"). tools/ood_mine.py
mines candidate tasks from public Google-exported repositories (runs/ood/candidates.jsonl). This kernel (CPU,
internet on, the GPU rig's pinned image, no GPU quota) makes them usable by tools/gpu_eval.py:

  1. installs the official wheelhouse and the extra test wheels exactly as gpu_eval does, so the Python
     environment matches the GPU rig;
  2. per repository: clones it from GitHub and installs its runtime and test requirements into this interpreter
     with every already-installed package pinned (pip -c freeze), so nothing the vLLM / ADK stack uses changes;
     the repository's own distribution is uninstalled again (the workspace copy must be the one imported);
  3. per candidate: builds a snapshot in the competition's format (a tar rooted at "./" holding a git repo on
     branch main at base_commit, no remote, history up to the base commit only; the fix commit must be absent);
  4. grades every candidate with the harness's own Evaluator in the subprocess sandbox, as gpu_eval does: the
     gold patch twice and the unpatched tree once. A task is valid when gold passes both times and the
     unpatched tree fails;
  5. downloads a wheel for every package step 2 added, so the internet-off GPU kernel can install the same set.

Output (/kaggle/working/ood/): tasks.jsonl (valid tasks, the training file's fields), snapshots/<id>.tgz (valid
only), wheels/ + added_packages.txt, validation_report.json, deps_log.txt; plus results/ (raw arms) and run.log.
"""

from __future__ import annotations

import argparse
import base64
import collections
import json
from pathlib import Path

from gpu_eval import EXTRA_DATASET, KAGGLE_USER, OFFICIAL_IMAGE

ROOT = Path(__file__).resolve().parent.parent
SUBMISSION = "submissions/v10"  # the harness wants a submission dir; with the agent replaced it is never run
CANDS_DATASET = "gemma4-ood-candidates"
# Repositories left out of selection: secops-wrapper's new tests look like credentialed integration tests;
# earthengine-api and differential-privacy keep the package under python/, which the subprocess sandbox's
# PYTHONPATH (workspace root only) cannot import.
SKIP_REPOS = {"google/secops-wrapper", "google/earthengine-api", "google/differential-privacy"}
TASK_FIELDS = ["instance_id", "repo", "base_commit", "patch", "test_patch", "problem_statement", "hints_text", "created_at"]

TEMPLATE = r'''
import asyncio, base64, collections, glob, json, os, pathlib, re, shutil, subprocess, sys, tempfile, time
T0 = time.time()
SUB = __SUB__
EXTRA_PKGS = __EXTRA_PKGS__
TASK_FIELDS = __TASK_FIELDS__
CONCURRENCY = 4
W = pathlib.Path("/kaggle/working"); OUT = W / "ood"; (OUT / "snapshots").mkdir(parents=True, exist_ok=True)
(OUT / "wheels").mkdir(exist_ok=True)
LOG = open(W / "run.log", "a", buffering=1); DEPLOG = open(OUT / "deps_log.txt", "a", buffering=1)
def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n")
def sh(cmd, timeout=None, check=False, quiet=False):
    if not quiet: log("$", cmd[:240])
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        log("TIMEOUT", cmd[:160]); return subprocess.CompletedProcess(cmd, 124, "", "timeout")
    out = (r.stdout[-1500:] + ("\n" + r.stderr[-1500:] if r.stderr.strip() else "")).strip()
    if out and not quiet: log(out)
    if check and r.returncode != 0: raise SystemExit(f"failed rc={r.returncode}: {cmd[:120]}")
    return r
def first(pattern):
    hits = sorted(glob.glob(pattern, recursive=True)); return hits[0] if hits else None

sh("nproc; free -g | head -2; python3 --version; git --version")
cand_path = first("/kaggle/input/**/ood_candidates.jsonl"); assert cand_path, "candidates dataset not attached"
CANDS = [json.loads(l) for l in open(cand_path, encoding="utf-8") if l.strip()]
log("candidates", len(CANDS), "repos", len({c["repo"] for c in CANDS}))

# 1. the GPU rig's environment (same steps as tools/gpu_eval.py, minus the GPU checks and vLLM)
WHEELHOUSE = pathlib.Path(first("/kaggle/input/**/swegemma-*.whl")).parent
for k, v in {"LITELLM_LOCAL_MODEL_COST_MAP": "True", "TRANSFORMERS_NO_TF": "1", "OTEL_SDK_DISABLED": "true"}.items():
    os.environ[k] = v
for pth in glob.glob("/usr/local/lib/python*/dist-packages/*cutlass*.pth") + glob.glob("/usr/local/lib/python*/site-packages/*cutlass*.pth"):
    try: os.unlink(pth)
    except OSError: pass
tmpw = pathlib.Path("/tmp/wheelhouse"); tmpw.mkdir(exist_ok=True)
for w in WHEELHOUSE.glob("*.whl"):
    if "cutlass" in w.name.lower(): continue
    name = w.name.replace("cu128", "+cu128") if ("cu128" in w.name and "+" not in w.name) else w.name
    if not (tmpw / name).exists(): os.symlink(w, tmpw / name)
sh(f"{sys.executable} -m pip install -q --no-deps --force-reinstall {' '.join(sorted(str(w) for w in tmpw.glob('*.whl')))}", timeout=3600, check=True)
extra = pathlib.Path(first("/kaggle/input/**/dirty_equals-*.whl")).parent
sh(f"{sys.executable} -m pip install -q --no-index --no-deps --find-links {extra} {EXTRA_PKGS}", timeout=600)
sh(f"{sys.executable} -c 'import swegemma, google.adk; print(google.adk.__version__)'", check=True)

def freeze():
    r = subprocess.run([sys.executable, "-m", "pip", "list", "--format=json"], capture_output=True, text=True)
    return {d["name"].lower().replace("_", "-"): d["version"] for d in json.loads(r.stdout)}
BASE = freeze()
CONSTRAINTS = W / "constraints.txt"
CONSTRAINTS.write_text("".join(f"{n}=={v}\n" for n, v in sorted(BASE.items())))
(OUT / "base_pip_list.json").write_text(json.dumps(BASE, indent=0, sort_keys=True))
log("base packages", len(BASE))

# 2. clones and requirements
by_repo = collections.defaultdict(list)
for c in CANDS: by_repo[c["repo"]].append(c)
CLONES = pathlib.Path("/tmp/clones"); CLONES.mkdir(exist_ok=True)
repo_ok = {}
PIP = f"{sys.executable} -m pip install -q --disable-pip-version-check -c {CONSTRAINTS}"
for repo, cs in sorted(by_repo.items()):
    slug = repo.replace("/", "__"); d = CLONES / slug
    if not d.exists():
        r = sh(f"git clone -q https://github.com/{repo}.git {d}", timeout=1800)
        if r.returncode != 0: repo_ok[repo] = "clone failed"; continue
    sh(f"git -C {d} config uploadpack.allowAnySHA1InWant true", quiet=True)
    newest = max(cs, key=lambda c: c["created_at"])
    wt = pathlib.Path(f"/tmp/wt/{slug}"); shutil.rmtree(wt, ignore_errors=True); wt.parent.mkdir(exist_ok=True)
    sh(f"git -C {d} worktree prune; git -C {d} worktree add -q --detach {wt} {newest['base_commit']}", timeout=600)
    before = freeze(); DEPLOG.write(f"\n=== {repo} at {newest['base_commit'][:10]}\n")
    report = W / f"report_{slug}.json"
    tried = []
    if (wt / "pyproject.toml").exists() or (wt / "setup.py").exists() or (wt / "setup.cfg").exists():
        for spec in (f"'{wt}[test,tests,testing,dev]'", f"'{wt}'"):
            r = sh(f"{PIP} --report {report} {spec}", timeout=1800); tried.append((spec, r.returncode))
            DEPLOG.write(f"{spec}: rc={r.returncode}\n{(r.stdout + r.stderr)[-3000:]}\n")
            if r.returncode == 0: break
    for req in sorted(set(glob.glob(str(wt / "requirements*.txt")) + glob.glob(str(wt / "*requirements*.txt")))):
        r = sh(f"{PIP} -r {req}", timeout=1800); tried.append((pathlib.Path(req).name, r.returncode))
        DEPLOG.write(f"-r {req}: rc={r.returncode}\n{(r.stdout + r.stderr)[-3000:]}\n")
    own = []  # the repo's own distribution must not be importable from site-packages (it would shadow nothing, but
    try:      # a newer installed copy is readable code the agent could crib from)
        for item in json.load(open(report)).get("install", []):
            url = (item.get("download_info") or {}).get("url", "")
            if url.startswith("file://"): own.append(item["metadata"]["name"])
    except Exception: pass
    for name in own:
        sh(f"{sys.executable} -m pip uninstall -y -q {name}", timeout=300)
    after = freeze()
    changed = {n: (before[n], v) for n, v in after.items() if n in before and before[n] != v}
    if changed: log("WARNING version changes despite constraints", repo, changed)
    repo_ok[repo] = f"ok; tried {tried}; own {own}; added {len(set(after) - set(before))}"
    log("DEPS", repo, repo_ok[repo])
    sh(f"git -C {d} worktree remove --force {wt}", quiet=True)

# 3. snapshots in the competition format
def make_snapshot(c):
    slug = c["repo"].replace("/", "__"); src = CLONES / slug
    d = pathlib.Path("/tmp/snap") / c["instance_id"]; shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
    g = f"git -C {d}"
    for cmd in (f"git init -q -b main {d}", f"{g} fetch -q --depth 300 file://{src} {c['base_commit']}",
                f"{g} checkout -q -B main FETCH_HEAD", f"{g} config user.email agent@eval", f"{g} config user.name Agent"):
        r = sh(cmd, timeout=900, quiet=True)
        if r.returncode != 0: return f"snapshot failed: {cmd[:80]}: {(r.stderr or '')[-300:]}"
    for f in ("FETCH_HEAD", "ORIG_HEAD"):
        try: (d / ".git" / f).unlink()
        except FileNotFoundError: pass
    sh(f"{g} reflog expire --expire=now --all && {g} gc -q --prune=now", timeout=900, quiet=True)
    head = sh(f"{g} rev-parse HEAD", quiet=True).stdout.strip()
    if head != c["base_commit"]: return f"HEAD {head[:10]} != base"
    if sh(f"{g} cat-file -e {c['merge_commit']}^{{commit}}", quiet=True).returncode == 0: return "fix commit leaked into snapshot"
    r = sh(f"tar -czf {OUT / 'snapshots' / (c['instance_id'] + '.tgz')} -C {d} .", timeout=900, quiet=True)
    shutil.rmtree(d, ignore_errors=True)
    return "ok" if r.returncode == 0 else "tar failed"
snap = {}
for c in CANDS:
    if not repo_ok.get(c["repo"], "").startswith("ok"): snap[c["instance_id"]] = "repo " + repo_ok.get(c["repo"], "missing"); continue
    snap[c["instance_id"]] = make_snapshot(c)
log("SNAPSHOTS", collections.Counter(v if v == "ok" else v.split(":")[0] for v in snap.values()))
good = [c for c in CANDS if snap[c["instance_id"]] == "ok"]
TASKS = OUT / "all_tasks.jsonl"
with open(TASKS, "w", encoding="utf-8") as f:
    for c in good: f.write(json.dumps({k: c.get(k, "") for k in TASK_FIELDS}) + "\n")

# 4. grade with the harness, as tools/gold_sweep.py and tools/gpu_eval.py do
subdir = W / "sub"
for rel, b64 in SUB.items():
    p = subdir / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(base64.b64decode(b64))
import swegemma.evaluate as sev
from swegemma.config import EvalConfig, build_submission_limits
from swegemma.evaluate import Evaluator
from adk_submission import ModelRegistry
async def gold(self, task, *a, **kw):
    return task.patch, None, sev.SessionTrace()
Evaluator._run_agent_sandbox = gold
EMPTY = pathlib.Path("/tmp/nowheels"); EMPTY.mkdir(exist_ok=True)
arms = {}
for arm, mode in (("gold1", "gold"), ("null", "null"), ("gold2", "gold")):
    out = W / "results" / arm
    lim, gc = build_submission_limits()
    cfg = EvalConfig(tasks_path=TASKS, snapshots_dir=OUT / "snapshots", results_dir=out, submission_dir=subdir,
                     models=ModelRegistry(), sandbox="subprocess", wheels_dir=EMPTY, limits=lim,
                     generation_constraints=gc, skip_agent_patch=(mode == "null"), concurrency=CONCURRENCY,
                     display_mode="quiet", verbose=False)
    t = time.time(); log(f"ARM {arm}: {len(good)} tasks")
    try:
        res = asyncio.run(Evaluator(cfg).run()); log(f"ARM_DONE {arm}: resolved {res.resolved}/{res.total} in {(time.time() - t) / 60:.1f} min")
    except Exception as e:
        log(f"ARM_FAILED {arm}: {type(e).__name__}: {e}")
    rows = {}
    for f in out.rglob("task_results.jsonl"):
        for l in open(f):
            r = json.loads(l); rows[r["instance_id"]] = r
    arms[arm] = rows

# 5. report, valid set, wheels for the added packages
def tail(arm, iid):
    hits = list((W / "results" / arm).rglob(f"test_outputs/{iid}.log"))
    if not hits: return ""
    txt = hits[0].read_text(errors="replace")
    keep = [l for l in txt.splitlines() if re.match(r"(E |FAILED|ERROR|.*Error|.*passed|.*failed)", l)]
    return "\n".join(keep[-12:])[-1500:]
report, valid = {}, []
for c in CANDS:
    iid = c["instance_id"]; st = {"repo": c["repo"], "snapshot": snap[iid]}
    if snap[iid] == "ok":
        g1, g2, nu = (arms.get(a, {}).get(iid, {}) for a in ("gold1", "gold2", "null"))
        st.update(gold1=bool(g1.get("resolved")), gold2=bool(g2.get("resolved")), null=bool(nu.get("resolved")),
                  gold_seconds=g1.get("duration_seconds"), gold_error=g1.get("error"))
        if st["gold1"] and st["gold2"] and not st["null"]: st["status"] = "valid"; valid.append(c)
        elif not st["gold1"] or not st["gold2"]: st["status"] = "gold fails" if not (st["gold1"] or st["gold2"]) else "gold flaky"; st["gold_log"] = tail("gold1", iid)
        else: st["status"] = "passes unpatched"
    else:
        st["status"] = "no snapshot"
    report[iid] = st
json.dump(report, open(OUT / "validation_report.json", "w"), indent=1)
with open(OUT / "tasks.jsonl", "w", encoding="utf-8") as f:
    for c in valid: f.write(json.dumps({k: c.get(k, "") for k in TASK_FIELDS}) + "\n")
keep = {c["instance_id"] for c in valid}
for p in (OUT / "snapshots").glob("*.tgz"):
    if p.stem not in keep: p.unlink()
FINAL = freeze()
added = sorted(n for n in FINAL if n not in BASE)
(OUT / "added_packages.txt").write_text("".join(f"{n}=={FINAL[n]}\n" for n in added))
for n in added:
    spec = f"{n}=={FINAL[n]}"
    r = sh(f"{sys.executable} -m pip download -q --no-deps --only-binary=:all: -d {OUT / 'wheels'} '{spec}'", timeout=600, quiet=True)
    if r.returncode != 0:
        r = sh(f"{sys.executable} -m pip wheel -q --no-deps -w {OUT / 'wheels'} '{spec}'", timeout=900, quiet=True)
    if r.returncode != 0: log("NO WHEEL", spec)
by = collections.defaultdict(collections.Counter)
for st in report.values(): by[st["repo"]][st["status"]] += 1
for repo in sorted(by): log("YIELD", repo, dict(by[repo]))
log(f"ALL_DONE after {(time.time() - T0) / 60:.1f} min: {len(valid)} valid of {len(CANDS)}; {len(added)} added packages")
sh(f"cd {W} && tar -czf results.tgz results run.log ood/validation_report.json ood/deps_log.txt", quiet=True)
'''


def select(args: argparse.Namespace) -> None:
    """Pick up to --per-repo candidates per repository: tests beside the source and named interfaces first,
    then smaller patches, spread over the whole time window."""
    cands = [json.loads(l) for l in open(ROOT / "runs/ood/candidates.jsonl", encoding="utf-8")]
    unnamed = set()
    audit = ROOT / "runs/ood/mine_audit.tsv"
    if audit.exists():
        for line in audit.read_text(encoding="utf-8").splitlines()[1:]:
            parts = line.split("\t")
            if len(parts) >= 4 and "unnamed=" in parts[3]:
                unnamed.add(parts[1])
    by = collections.defaultdict(list)
    for c in cands:
        if c["repo"] not in SKIP_REPOS:
            by[c["repo"]].append(c)
    picked = []
    for repo, cs in sorted(by.items()):
        cs.sort(key=lambda c: (c["merge_commit"] in unnamed, c["meta"]["n_source_lines"] > 60, c["meta"]["n_source_lines"], c["instance_id"]))
        picked += cs[:args.per_repo]
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for c in picked:
            f.write(json.dumps(c) + "\n")
    meta = {"title": CANDS_DATASET, "id": f"{args.kaggle_user}/{CANDS_DATASET}", "licenses": [{"name": "other"}]}
    (out.parent / "dataset-metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    cnt = collections.Counter(c["repo"] for c in picked)
    print(f"wrote {out}: {len(picked)} candidates from {len(cnt)} repos")
    for r, n in cnt.most_common():
        print(f"  {r}: {n}")


def notebook(args: argparse.Namespace) -> None:
    sub = ROOT / SUBMISSION
    files = {f.relative_to(sub).as_posix(): base64.b64encode(f.read_bytes()).decode()
             for f in sorted(sub.rglob("*")) if f.is_file() and "__pycache__" not in f.parts}
    from gold_sweep import EXTRA_PKGS
    code = (TEMPLATE.replace("__SUB__", json.dumps(files)).replace("__EXTRA_PKGS__", repr(EXTRA_PKGS))
            .replace("__TASK_FIELDS__", json.dumps(TASK_FIELDS)))
    compile(code, "ood_build_template", "exec")
    out = ROOT / "dist" / f"ood-build-{args.name}"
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
        "id": f"{args.kaggle_user}/gemma4-ood-build-{args.name}",
        "title": f"gemma4-ood-build-{args.name}",
        "code_file": "run.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": True,
        "docker_image": OFFICIAL_IMAGE,
        "dataset_sources": ["metric/gemma-4-developer-agent-wheelhouse",
                            f"{args.kaggle_user}/{EXTRA_DATASET.split('/')[1]}",
                            f"{args.kaggle_user}/{CANDS_DATASET}"],
        "competition_sources": [],
    }
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"wrote {out}: CPU only, internet on")


def main() -> None:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("select")
    a.add_argument("--per-repo", type=int, default=16)
    a.add_argument("--out", default="runs/ood/ds/ood_candidates.jsonl")
    a.add_argument("--kaggle-user", default=KAGGLE_USER)
    b = sp.add_parser("notebook")
    b.add_argument("name")
    b.add_argument("--kaggle-user", default=KAGGLE_USER)
    args = ap.parse_args()
    {"select": select, "notebook": notebook}[args.cmd](args)


if __name__ == "__main__":
    main()
