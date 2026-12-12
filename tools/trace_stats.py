"""Mechanism stats from harness results: solve rate, edit_file failure classes, first-edit call, endings.

Usage:
  .venv/Scripts/python tools/trace_stats.py RESULTS_DIR [RESULTS_DIR ...] [--tasks FILE]

--tasks FILE keeps only the listed tasks (e.g. evals/unseen-valid.txt: drops tasks the gold patch fails
and the two that pass unpatched, which only measure whether a patch broke them).

Each RESULTS_DIR holds one submission's results, either directly (task_results.jsonl, traces/) or in
chunk subfolders (c0/, c1/ ... as written by tools/gpu_eval.py). Given several, it also compares them
on the tasks they all finished.
"""

from __future__ import annotations

import json
import re
import statistics as st
import sys
from collections import Counter
from pathlib import Path


EDIT_TOOLS = ("edit_file", "run_skill_script")  # run_skill_script = the block-edit skill (v6-e4b-blockedit)


def edit_class(content: str) -> str:
    c = content.lower()
    if '"status": "ok"' in c or "'status': 'ok'" in c or "ok: replaced lines" in c:
        return "ok"
    if "missing" in c and ("mandatory" in c or "required" in c or "parameter" in c or "argument" in c
                           or "delimiter" in c):
        return "missing_arg"
    if "break the python syntax" in c:
        return "syntax_refused"
    if "not found" in c:
        return "not_found"
    if "occurs" in c or "multiple" in c or "more than once" in c or "ambiguous" in c or "matches" in c:
        return "ambiguous"
    if "identical" in c or "same as" in c:
        return "no_change"
    return "other_error"


def load(root: Path) -> dict[str, dict]:
    tasks: dict[str, dict] = {}
    for rf in sorted(root.rglob("task_results.jsonl")):
        for line in rf.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            tasks[r["instance_id"]] = {"result": r, "trace": None}
    for tf in sorted(root.rglob("trace_*.json")):
        tid = tf.stem.removeprefix("trace_")
        if tid in tasks:
            tasks[tid]["trace"] = json.loads(tf.read_text(encoding="utf-8"))
    return tasks


def task_stats(t: dict) -> dict:
    r, tr = t["result"], t["trace"]
    out = {"resolved": bool(r.get("resolved")), "error": r.get("error") or "", "patch": r.get("agent_patch_size") or 0,
           "secs": r.get("duration_seconds") or 0, "calls": 0, "edits": Counter(), "first_ok_edit": None,
           "text_calls": 0, "submits": 0, "list_args": 0, "old_first": 0, "edit_calls": 0, "after_fail": Counter()}
    if not tr:
        return out
    n = 0
    prev_failed = False  # the previous tool call was a failed edit
    recovering = False  # a failed edit was followed by a re-read; the next edit tells if that worked
    for step in tr.get("steps", []):
        calls = step.get("tool_calls") or []
        if step.get("source") == "agent" and not calls:
            msg = json.dumps(step.get("message", ""))
            if re.search(r"call:\w+\{", msg):
                out["text_calls"] += 1
        for c in calls:
            name = c.get("function_name") or c.get("name")
            if name in ("get_status", "submit_patch"):
                out["submits"] += name == "submit_patch"
                continue
            n += 1
            args = c.get("arguments")
            if prev_failed:
                # what E4B does right after a failed edit: re-read, retry blind, or something else
                out["after_fail"]["read" if name == "read_file" else "retry" if name in EDIT_TOOLS else "other"] += 1
                recovering = name == "read_file"
            prev_failed = False
            if name == "run_skill_script" and isinstance(args, dict) and isinstance(args.get("args"), list):
                out["list_args"] += 1  # list-form args can hang vLLM 0.19.1's gemma4 parser
            if name in EDIT_TOOLS:
                obs = json.dumps((step.get("observation") or {}).get("content", ""))
                k = edit_class(obs.replace('\\"', '"'))
                out["edits"][k] += 1
                prev_failed = k != "ok"
                if name == "edit_file" and isinstance(args, dict):
                    keys = [x for x in args if x in ("old_string", "new_string")]
                    out["edit_calls"] += 1
                    out["old_first"] += bool(keys) and keys[0] == "old_string"
                if recovering:
                    out["after_fail"]["edit ok after re-read" if k == "ok" else "edit failed after re-read"] += 1
                recovering = False
                if k == "ok" and out["first_ok_edit"] is None:
                    out["first_ok_edit"] = n
    out["calls"] = n
    return out


def summarize(name: str, tasks: dict[str, dict]) -> dict[str, dict]:
    stats = {tid: task_stats(t) for tid, t in tasks.items()}
    n = len(stats)
    if not n:
        print(f"{name}: no results")
        return stats
    solved = sum(s["resolved"] for s in stats.values())
    edits = sum((s["edits"] for s in stats.values()), Counter())
    total_edits = sum(edits.values())
    fe = [s["first_ok_edit"] for s in stats.values() if s["first_ok_edit"]]
    no_edit = sum(1 for s in stats.values() if not s["first_ok_edit"])
    errs = Counter(re.sub(r"\d+(\.\d+)?", "N", s["error"])[:60] for s in stats.values() if s["error"])
    print(f"\n== {name}: {solved}/{n} solved ({solved / n:.1%})")
    print(f"   tool calls/task median {st.median(s['calls'] for s in stats.values()):.0f}, "
          f"secs/task median {st.median(s['secs'] for s in stats.values()):.0f}, "
          f"empty patch {sum(1 for s in stats.values() if not s['patch'])}, no successful edit {no_edit}")
    if total_edits:
        print(f"   edit_file calls {total_edits}: " + ", ".join(f"{k} {v} ({v / total_edits:.0%})" for k, v in edits.most_common()))
    if fe:
        print(f"   first successful edit at call: median {st.median(fe):.0f}; by call 12: {sum(1 for x in fe if x <= 12)}/{n}")
    ec = sum(s["edit_calls"] for s in stats.values())
    if ec:
        of = sum(s["old_first"] for s in stats.values())
        af = sum((s["after_fail"] for s in stats.values()), Counter())
        print(f"   edit_file written old_string first: {of}/{ec} ({of / ec:.0%}); after a failed edit: "
              + ", ".join(f"{k} {v}" for k, v in af.most_common()))
    la = sum(s["list_args"] for s in stats.values())
    if la:
        print(f"   run_skill_script calls with list args (parser hang risk): {la}")
    tc = sum(s["text_calls"] for s in stats.values())
    if tc:
        print(f"   tool calls written as text: {tc}")
    for e, c in errs.most_common(5):
        print(f"   ending: {c} x {e}")
    return stats


def main() -> None:
    argv = sys.argv[1:]
    keep = None
    if "--tasks" in argv:
        i = argv.index("--tasks")
        keep = set(Path(argv[i + 1]).read_text(encoding="utf-8").split())
        argv = argv[:i] + argv[i + 2:]
    roots = [Path(a) for a in argv]
    if not roots:
        raise SystemExit(__doc__)
    loaded = {r.name: load(r) for r in roots}
    if keep is not None:
        loaded = {n: {t: v for t, v in d.items() if t in keep} for n, d in loaded.items()}
    all_stats = {n: summarize(n, d) for n, d in loaded.items()}
    if len(all_stats) > 1:
        common = set.intersection(*(set(s) for s in all_stats.values()))
        print(f"\n== paired on {len(common)} tasks finished by all")
        for name, s in all_stats.items():
            solved = sorted(t for t in common if s[t]["resolved"])
            print(f"   {name}: {len(solved)} solved {solved}")
        names = list(all_stats)
        a, b = all_stats[names[0]], all_stats[names[1]]
        only_a = sorted(t for t in common if a[t]["resolved"] and not b[t]["resolved"])
        only_b = sorted(t for t in common if b[t]["resolved"] and not a[t]["resolved"])
        print(f"   only {names[0]}: {only_a}\n   only {names[1]}: {only_b}")


if __name__ == "__main__":
    main()
