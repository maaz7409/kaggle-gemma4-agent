"""Where does an arm lose tasks? One report per gpu_eval arm directory (results/<sub>/ with c0, c1, ...).

  .venv/Scripts/python -X utf8 tools/diagnose.py runs/RUN/results/SUB [...] [--tasks FILE] [--scale X]

For every run: resolved or not, then for the unresolved ones the first applicable reason:
  empty patch          no change landed
  wrong files          the patch touches none of the source files the gold patch changes
  partial files        it touches some of the gold source files, not all
  breaks import        the right files, but the hidden test files cannot even be collected
  crashes              the right files; tests fail with an exception other than AssertionError
  wrong behaviour      the right files; tests run and fail on assertions
  (plus "env" when a test dependency is missing from the rig, which no patch can fix)
Also: the agent's error field (timeouts), and time per task divided by --scale (the TIME_SCALE gpu_eval
logged; read from the run's run.log when not given) to estimate the scorer's sequential total for 129.
"""
from __future__ import annotations

import collections
import glob
import json
import os
import re
import statistics
import sys
from pathlib import Path

DATA = Path.home() / "Downloads" / "gemma-4-developer-agent"
TESTISH = re.compile(r"(^|/)(tests?|testing|docs_src)/|(^|/)test_[^/]*\.py$|_test\.py$|conftest\.py$")
ENV = re.compile(r"No module named '(inline_snapshot|dirty_equals|typing_inspection)")


def files(patch: str) -> set[str]:
    return set(re.findall(r"^diff --git a/(\S+) b/", patch or "", re.M)) | set(re.findall(r"^\+\+\+ b/(\S+)", patch or "", re.M))


def source(fs: set[str]) -> set[str]:
    return {f for f in fs if f.endswith(".py") and not TESTISH.search(f)}


def reason(res, patch, gold, log):
    if res.get("resolved"):
        return "resolved"
    if log and ENV.search(log):
        return "env (missing test dependency)"
    if not patch.strip():
        return "empty patch"
    g, a = source(files(gold)), source(files(patch))
    if g and not (g & a):
        return "wrong files"
    if g and not g <= a:
        return "partial files"
    if log is None:
        return "no test log"
    if res.get("test_exit_code") == 2 or re.search(r"ERROR collecting|errors? during collection", log):
        return "breaks import"
    exc = collections.Counter(re.findall(r"^E\s+(\w+(?:Error|Exception))\b", log, re.M))
    if exc and exc.most_common(1)[0][0] != "AssertionError":
        return "crashes"
    return "wrong behaviour"


def main() -> None:
    argv = sys.argv[1:]
    keep, scale = None, None
    if "--tasks" in argv:
        i = argv.index("--tasks"); keep = set(Path(argv[i + 1]).read_text(encoding="utf-8").split()); del argv[i:i + 2]
    if "--scale" in argv:
        i = argv.index("--scale"); scale = float(argv[i + 1]); del argv[i:i + 2]
    gold = {}
    for line in open(DATA / "tasks.jsonl", encoding="utf-8"):
        t = json.loads(line)
        gold[t["instance_id"]] = t.get("patch") or ""
    for arm in argv:
        s = scale
        if s is None:
            for log in glob.glob(str(Path(arm).parent.parent / "**" / "run.log"), recursive=True):
                m = re.findall(r"TIME_SCALE ([0-9.]+)", open(log, encoding="utf-8", errors="replace").read())
                if m:
                    s = float(m[-1])
        s = s or 1.0
        c, errs, dur = collections.Counter(), collections.Counter(), []
        for tr in sorted(glob.glob(os.path.join(arm, "c*", "task_results.jsonl"))):
            chunk = os.path.dirname(tr)
            for line in open(tr, encoding="utf-8"):
                r = json.loads(line)
                t = r["instance_id"]
                if keep is not None and t not in keep:
                    continue
                pp = os.path.join(chunk, "patches", t + ".patch")
                lp = os.path.join(chunk, "test_outputs", t + ".log")
                patch = open(pp, encoding="utf-8", errors="replace").read() if os.path.exists(pp) else ""
                log = open(lp, encoding="utf-8", errors="replace").read() if os.path.exists(lp) else None
                c[reason(r, patch, gold.get(t, ""), log)] += 1
                if r.get("error"):
                    errs[re.sub(r"\d+", "N", str(r["error"]))[:70]] += 1
                if r.get("duration_seconds"):
                    dur.append(r["duration_seconds"] / s)
        n = sum(c.values())
        print(f"== {arm}: {c['resolved']}/{n} resolved ({c['resolved'] / max(n, 1):.1%})")
        for k, v in c.most_common():
            print(f"   {v:4d} {v / n:5.0%}  {k}")
        for k, v in errs.most_common(5):
            print(f"   error x{v}: {k}")
        if dur:
            q = statistics.quantiles(dur, n=10)
            print(f"   scorer-time per task (scale {s:.2f}): mean {statistics.mean(dur):.0f} s, median {statistics.median(dur):.0f}, "
                  f"p90 {q[-1]:.0f}, max {max(dur):.0f}; 129 tasks ~ {statistics.mean(dur) * 129 / 3600:.1f} h + setup")


if __name__ == "__main__":
    main()
