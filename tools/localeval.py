"""Run a submission against the public tasks with the official harness, using Gemma 4 31B on the
Gemini API as a stand-in for the scorer's vLLM server.

Usage:
  .venv/Scripts/python tools/localeval.py submissions/v1 --tasks-file evals/dev40.txt --concurrency 4
  .venv/Scripts/python tools/localeval.py submissions/v1 --task fastapi_15661

Caps come from the submission's eval_config.yaml, except time: Gemini latency is unrelated to the
scorer's, so the local time cap is --time-scale times the declared one, and scorer time is
estimated afterwards from logged token counts (see estimate_scorer_seconds).

Differences from the scorer, worth remembering when reading results:
- Gemini serves Gemma 4 31B at full precision, the scorer at QAT w4a16.
- Gemini always thinks and accepts no budget; the vLLM thinking fields are stripped here.
"""

from __future__ import annotations

import argparse
import asyncio
import contextvars
import json
import os
import sys
import time
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
DATA = Path.home() / "Downloads" / "gemma-4-developer-agent"
# Dataset wheels plus the few the public cache lacks (typing_inspection for pydantic 2.13, dirty_equals).
WHEELS = ROOT / ".build" / "wheels"
GEMINI_MODEL = "gemini/gemma-4-31b-it"

# Scorer timing model (31B, TP=4 on 4x L4). Decode rate is a competitor measurement; prefill rate and
# per-call overhead are guesses chosen so an 8 min / 28 call config lands near the reported 7.8 h.
DECODE_TOK_S = 25.5
PREFILL_TOK_S = 2500.0
CALL_OVERHEAD_S = 0.6

# Free tier: 16k input tokens per minute for gemma-4-31b (from the 429 body, 2026-11-07).
INPUT_TPM = 15500

current_task: contextvars.ContextVar[str] = contextvars.ContextVar("current_task", default="?")


class InputTokenLimiter:
    """Rolling 60 s window over estimated prompt tokens. Waiting here instead of in LiteLLM's retry
    loop keeps 429s from exhausting retries and failing tasks. The free-tier limit is per API key, so
    the window lives in a file and is shared by every rig process on this machine."""

    def __init__(self, per_minute: int, path: Path):
        from filelock import FileLock

        self.per_minute = per_minute
        self.path = path
        self.lock = FileLock(str(path) + ".lock")
        self.last_prompt: dict[str, int] = {}

    def estimate(self, task: str) -> int:
        return min(self.last_prompt.get(task, 2500) + 600, self.per_minute)

    def _reserve(self, n: int) -> float:
        """Record n tokens and return 0 if they fit in the window, else the seconds to wait."""
        with self.lock:
            now = time.time()
            try:
                events = [e for e in json.loads(self.path.read_text()) if now - e[0] < 60]
            except (OSError, ValueError):
                events = []
            if sum(t for _, t in events) + n <= self.per_minute:
                self.path.write_text(json.dumps(events + [[now, n]]))
                return 0.0
            return 60 - (now - events[0][0]) + 0.2

    async def acquire(self, n: int) -> None:
        while (wait := self._reserve(n)) > 0:
            await asyncio.sleep(wait)


LIMITER = InputTokenLimiter(INPUT_TPM, ROOT / "runs" / ".gemini_window.json")


def make_model_class(log_path: Path):
    from google.adk.models.lite_llm import LiteLlm

    class GeminiGemma(LiteLlm):
        """LiteLlm that drops vLLM-only request fields and logs per-call usage."""

        async def generate_content_async(self, llm_request, stream: bool = False):
            for k in ("extra_body", "reasoning_effort", "seed"):
                self._additional_args.pop(k, None)
            task = current_task.get()
            tq = time.time()
            await LIMITER.acquire(LIMITER.estimate(task))
            t0 = time.time()
            last = None
            async for resp in super().generate_content_async(llm_request, stream):
                last = resp
                yield resp
            um = getattr(last, "usage_metadata", None)
            rec = {
                "task": task,
                "tq": tq,
                "t0": t0,
                "t1": time.time(),
                "prompt": getattr(um, "prompt_token_count", None) or 0,
                "out": getattr(um, "candidates_token_count", None) or 0,
                "thoughts": getattr(um, "thoughts_token_count", None) or 0,
            }
            if rec["prompt"]:
                LIMITER.last_prompt[task] = rec["prompt"]
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")

    return GeminiGemma


def posix_workspace_paths() -> None:
    """The harness resolves tool paths with pathlib on the host. On Windows, '/workspace' resolves
    to a drive path and new files land at a literal drive-prefixed path inside the repo. Use POSIX
    rules, as the Linux scorer does."""
    import posixpath
    from pathlib import PurePosixPath

    import swegemma.tools.workspace as ws

    def resolve(filepath: str, workspace_root=None, *, allow_root: bool = True) -> PurePosixPath:
        rel = "" if filepath == "/workspace" else filepath.removeprefix("/workspace/")
        if rel.startswith("/"):
            raise ValueError(f"Path traversal detected: '{filepath}' escapes workspace root.")
        out = posixpath.normpath(posixpath.join("/workspace", rel))
        if out != "/workspace" and not out.startswith("/workspace/"):
            raise ValueError(f"Path traversal detected: '{filepath}' escapes workspace root.")
        if not allow_root and out == "/workspace":
            raise ValueError(f"Invalid file path '{filepath}': refers to workspace root directory, not a file.")
        return PurePosixPath(out)

    ws._resolve_workspace_path = resolve


def isolate_repo_under_test() -> None:
    """The harness unpacks every small cached wheel into site-packages, including a release of the
    repo under test (requests, rich, fastapi). site-packages precedes the workspace .pth entries, so
    the release shadows the workspace and the gold patch never runs. Leave that wheel out."""
    import re

    import swegemma.harness.container_setup as cs

    orig = cs._build_unpacked_wheels_tar

    def build(selected, cache_name, marker_name):
        repo = current_task.get().split("_")[0].lower()
        if cache_name == "sp_base" and repo != "?":
            selected = [w for w in selected if re.sub(r"[-_.]+", "_", w.name.split("-", 1)[0]).lower() != repo]
            cache_name = f"sp_base_no_{repo}"
        return orig(selected, cache_name, marker_name)

    cs._build_unpacked_wheels_tar = build


def install_repo_pins() -> None:
    """The fast path injects the newest cached version of every wheel (e.g. starlette 1.6), which
    breaks older snapshots. After it, let pip resolve the repo's own pins from /wheels (the image is
    built with the same augmented wheel set)."""
    import importlib

    names = ["swegemma.harness.container_setup", "swegemma.harness.agent_runner",
             "swegemma.harness.verification", "swegemma.harness.sample_verification", "swegemma.evaluate"]
    mods = [importlib.import_module(n) for n in names]
    orig = mods[0].install_test_dependencies

    def install(docker, container_id, repo="", *a, **kw):
        orig(docker, container_id, repo, *a, **kw)
        res = docker.exec(container_id, "python3 -m pip install -q --root-user-action=ignore --ignore-installed --no-index --find-links=/wheels "
                                        "--no-build-isolation -e /workspace 2>&1 | tail -5")
        out = (res.stdout or "") + (res.stderr or "")
        if out.strip():
            print(f"[pins {current_task.get()}] {out.strip()[-600:]}", flush=True)

    for m in mods:
        m.install_test_dependencies = install


def estimate_scorer_seconds(calls: list[dict]) -> float:
    """Model calls at scorer speed; time between calls (tool execution) is kept as measured.

    The gap is measured up to "tq", when the call was queued, so rate-limiter waits are left out.
    Older logs have no "tq"; their gaps include those waits and overstate the time.
    """
    calls = sorted(calls, key=lambda c: c["t0"])
    total, prev_prompt, prev_end = 0.0, 0, None
    for c in calls:
        new_prompt = max(c["prompt"] - prev_prompt, 0) if c["prompt"] >= prev_prompt else c["prompt"]
        # ADK reports candidates_token_count = completion tokens, which already include thoughts.
        total += CALL_OVERHEAD_S + new_prompt / PREFILL_TOK_S + max(c["out"], c["thoughts"]) / DECODE_TOK_S
        if prev_end is not None:
            total += min(max(c.get("tq", c["t0"]) - prev_end, 0.0), 300.0)
        prev_prompt, prev_end = c["prompt"], c["t1"]
    return total


def summarize(results_dir: Path, usage_log: Path, cap_minutes: float) -> None:
    rows = {}
    rfile = results_dir / "task_results.jsonl"
    if rfile.exists():
        for line in rfile.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                rows[r.get("instance_id") or r.get("task_id")] = r
    calls: dict[str, list[dict]] = {}
    if usage_log.exists():
        for line in usage_log.read_text(encoding="utf-8").splitlines():
            c = json.loads(line)
            calls.setdefault(c["task"], []).append(c)
    resolved = sum(1 for r in rows.values() if r.get("resolved"))
    over = []
    total_est = 0.0
    lines = []
    for tid, r in sorted(rows.items()):
        est = estimate_scorer_seconds(calls.get(tid, []))
        total_est += est
        flag = "OVER" if est > cap_minutes * 60 else ""
        if flag:
            over.append(tid)
        lines.append(
            f"{tid:24} {'PASS' if r.get('resolved') else 'fail':4} tools={r.get('tool_calls', 0):>3} "
            f"llm={len(calls.get(tid, [])):>3} est={est / 60:5.1f}m {flag} "
            f"patch={r.get('agent_patch_size', 0):>5} {(r.get('error') or '')[:60]}"
        )
    summary = {
        "tasks": len(rows),
        "resolved": resolved,
        "rate": round(resolved / len(rows), 3) if rows else 0,
        "est_scorer_hours_for_129": round(total_est / max(len(rows), 1) * 129 / 3600, 2),
        "est_over_cap": over,
        "empty_patch": sum(1 for r in rows.values() if not r.get("agent_patch_size")),
    }
    text = "\n".join(lines) + "\n\n" + json.dumps(summary, indent=2)
    (results_dir / "summary_local.txt").write_text(text, encoding="utf-8")
    print(text)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("submission", type=Path)
    ap.add_argument("--task", action="append", default=[])
    ap.add_argument("--tasks-file", type=Path)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--time-scale", type=float, default=10.0)
    ap.add_argument("--name", default=None, help="results subdirectory name")
    ap.add_argument("--summarize-only", action="store_true")
    ap.add_argument("--oracle", action="store_true", help="grade each task's gold patch, no model calls")
    ap.add_argument("--null", action="store_true", help="grade the unpatched repo, no model calls")
    args = ap.parse_args()
    if sys.platform == "win32" and os.environ.get("PYTHONUTF8") != "1":
        # The harness writes logs with the locale codec; cp1252 crashes on non-Latin test output.
        import subprocess

        return subprocess.call([sys.executable, *sys.argv], env={**os.environ, "PYTHONUTF8": "1"})

    load_dotenv(ROOT / ".env")
    sub = (ROOT / args.submission).resolve() if not args.submission.is_absolute() else args.submission
    ev = (yaml.safe_load((sub / "eval_config.yaml").read_text(encoding="utf-8")) or {}).get("evaluation", {})
    task_ids = list(args.task)
    if args.tasks_file:
        task_ids += [t.strip() for t in (ROOT / args.tasks_file).read_text().split() if t.strip()]
    name = args.name or f"{sub.name}-{time.strftime('%m%d-%H%M')}"
    results_dir = ROOT / "runs" / name
    results_dir.mkdir(parents=True, exist_ok=True)
    usage_log = results_dir / "usage.jsonl"
    cap = float(ev.get("max_time_minutes") or 60)
    if args.summarize_only:
        summarize(results_dir, usage_log, cap)
        return 0

    from adk_submission import ModelRegistry
    from adk_submission.discovery import discover_declared_models
    from swegemma.evaluate import EvalConfig, Evaluator
    from swegemma.warnings import _suppress_warnings

    _suppress_warnings()
    import litellm

    litellm.drop_params = True
    Model = make_model_class(usage_log)
    models = ModelRegistry()
    for m in discover_declared_models(str(sub)):
        models.register(m.strip(), Model(model=GEMINI_MODEL, api_key=os.environ["GEMINI_API_KEY"], num_retries=8))

    orig = Evaluator.evaluate_task

    async def tagged(self, task, *a, **kw):
        current_task.set(task.instance_id)
        return await orig(self, task, *a, **kw)

    Evaluator.evaluate_task = tagged
    if sys.platform == "win32":
        posix_workspace_paths()
    isolate_repo_under_test()
    install_repo_pins()
    if args.oracle:
        import swegemma.evaluate as sev

        async def gold(self, task, *a, **kw):
            return task.patch, None, sev.SessionTrace()

        Evaluator._run_agent_sandbox = gold

    config = EvalConfig(
        tasks_path=DATA / "tasks.jsonl",
        snapshots_dir=DATA / "snapshots",
        results_dir=results_dir,
        submission_dir=sub,
        models=models,
        image="swebench-sandbox:latest",
        wheels_dir=WHEELS,
        sandbox="docker",
        timeout_seconds=ev.get("timeout_seconds"),
        max_tool_calls=ev.get("max_tool_calls"),
        max_turns=ev.get("max_turns"),
        max_time_minutes=cap * args.time_scale,
        task_ids=task_ids or None,
        skip_agent_patch=args.null,
        concurrency=args.concurrency,
        display_mode="quiet",
    )
    print(f"run {name}: {len(task_ids) or 'all'} tasks, caps {ev}, local time cap {cap * args.time_scale} min", flush=True)
    result = asyncio.run(Evaluator(config).run())
    print(f"harness: {result.resolved}/{result.total} resolved")
    summarize(results_dir, usage_log, cap)
    return 0


if __name__ == "__main__":
    sys.exit(main())
