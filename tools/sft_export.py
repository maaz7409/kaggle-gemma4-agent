"""Export supervised fine-tuning data for E4B from real-stack harness traces (CPU only).

Usage:
  .venv/Scripts/python tools/sft_export.py OUT.jsonl RESULTS_DIR [RESULTS_DIR ...]

Each RESULTS_DIR is one submission's results (task_results.jsonl and traces/, directly or in c*/ chunk
folders, as written by tools/gpu_eval.py). Task snapshots come from the competition data
(~/Downloads/gemma-4-developer-agent/snapshots); set SNAPSHOTS to override.

Each output record is one conversation as the scorer's ADK stack sends it to vLLM (checked with
tools/capture_request.py): system, user, then one assistant message per model response (tool calls, the
visible text and the thinking, which ADK sends back on every later request), tool results as the JSON
text ADK sends (non-ASCII kept raw), and the harness's continuation nudges as user messages. `targets`
lists the assistant messages to train on, as [message index, kind, vLLM's prompt token count for that
request] (tools/sft_tokenize.py keeps a target only if its rendered context has exactly that many tokens,
which drops turns after ADK events compaction, whose summaries the traces do not keep):
  edit_ok      a successful edit_file call, as the model made it.
  solved_step  every tool call of a run that resolved its task (failed edits excepted).
  repair       a failed edit_file call ("not found") whose intended block the block-edit matcher pins
               down on the exact file state at that moment (snapshot + the agent's earlier edits); the
               record ends at that call, with old_string copied exactly from the file. Each is checked
               with the official edit engine: it must apply once and give the matcher's result.
Records of kind "trajectory" hold a run cut after its last target; records of kind "repair" hold one
repaired call. Options:
  --edit-records  every edit target (edit_ok, repair) gets its own record ending at that call, with the
                  keys to be rendered filepath, old_string, new_string (the template sorts them, so E4B
                  writes new_string first in 85% of its edits; first edits written old_string first fail
                  "not found" 7% of the time, against 17%). Earlier calls stay as vLLM renders them.
  --recovery      after a "not found" edit E4B retries without reading 244 times out of 356 and those
                  retries work 9% of the time (re-reading first: 29%). Two kinds: recovery_read, a
                  synthetic read_file of the spot the failed edit meant (located on the replayed file
                  state by the block-edit matcher, or by its first line), with a one-sentence thought, in
                  place of a blind retry; recovery_read_natural, the model's own re-read of that file
                  when the edit after it succeeded. Responses with visible text besides the tool call are kept as context, never trained on
(the chat template renders that text after the tool result, not where the model wrote it). Nothing here
touches the hidden test tasks: traces come from the public training tasks only.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import os
import re
import sys
import tarfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SNAPSHOTS = Path(os.environ.get("SNAPSHOTS", Path.home() / "Downloads" / "gemma-4-developer-agent" / "snapshots"))
sys.path.insert(0, str(ROOT / "submissions" / "v6-e4b-blockedit" / "skills" / "block-edit" / "scripts"))
sys.dont_write_bytecode = True

import replace_block as rb  # noqa: E402
from adk_eval_core.editing.edit import apply_replacement  # noqa: E402

EDIT = "edit_file"
# Shell commands that can change files in the repo (grep, cat, pytest and the like do not).
MUTATING = re.compile(r"sed\s+-i|\bperl\s+-p?i|git\s+(checkout|apply|stash|reset|restore|am|cherry-pick)|\bpatch\b|"
                      r"(?<![<>=&|0-9])>{1,2}\s*[^\s&|>]|\btee\b|\bmv\b|\brm\b|\bcp\b|\btruncate\b|open\([^)]*['\"][wa]")


def obs_text(step: dict) -> str:
    """A tool result as ADK sends it: json.dumps(response, ensure_ascii=False). Traces store it ASCII-escaped."""
    c = (step.get("observation") or {}).get("content", "")
    if not isinstance(c, str):
        return json.dumps(c, ensure_ascii=False)
    try:
        return json.dumps(json.loads(c), ensure_ascii=False)
    except json.JSONDecodeError:
        return c


def obs_json(step: dict) -> dict:
    try:
        r = json.loads(obs_text(step))
        return r if isinstance(r, dict) else {}
    except json.JSONDecodeError:
        return {}


class Snap:
    def __init__(self) -> None:
        self.tars: dict[str, tarfile.TarFile] = {}
        self.cache: dict[tuple[str, str], str | None] = {}

    def file(self, task: str, rel: str) -> str | None:
        key = (task, rel)
        if key not in self.cache:
            self.cache[key] = self._read(task, rel)
        return self.cache[key]

    def _read(self, task: str, rel: str) -> str | None:
        if task not in self.tars:
            p = SNAPSHOTS / f"{task}.tgz"
            if not p.exists():
                return None
            self.tars[task] = tarfile.open(p)
        try:
            m = self.tars[task].extractfile("./" + rel.lstrip("./"))
            return m.read().decode("utf-8") if m else None
        except (KeyError, UnicodeDecodeError):
            return None


def responses(steps: list[dict]):
    """Yield ("system"|"user", text) for prompts and ("agent", group) for each model response. The trace
    splits one response into steps (thinking, visible text, tool call) that share one timestamp."""
    group: list[dict] = []
    for i, s in enumerate(steps):
        src = s.get("source")
        if src == "agent":
            ts = (s.get("extra") or {}).get("timestamp")
            if group and (group[-1].get("extra") or {}).get("timestamp") != ts:
                yield "agent", group
                group = []
            group.append(s)
            continue
        if group:
            yield "agent", group
            group = []
        if src == "system":
            # The first system step is the instruction; later ones are the harness's continuation nudges,
            # which it sends as user messages.
            yield ("system" if i == 0 else "user"), s.get("message") or ""
        elif src == "user":
            yield "user", s.get("message") or ""
    if group:
        yield "agent", group


def assistant(group: list[dict], args: dict | None = None) -> tuple[dict, dict | None, dict | None]:
    """(assistant message, the step holding the tool call, that call) for one response."""
    thinking, text, call_step = [], [], None
    for s in group:
        kind = (s.get("extra") or {}).get("event_type")
        msg = s.get("message")
        if s.get("tool_calls"):
            call_step = s
        if isinstance(msg, str) and msg.strip():
            (text if kind in ("text", "final") else thinking).append(msg)
    m: dict = {"role": "assistant", "content": "\n".join(text) or None}
    call = None
    if call_step is not None:
        call = call_step["tool_calls"][0]
        m["tool_calls"] = [{"id": c.get("tool_call_id") or f"call_{j}", "type": "function",
                            "function": {"name": c.get("function_name"),
                                         "arguments": (args if (args is not None and j == 0) else c.get("arguments")) or {}}}
                           for j, c in enumerate(call_step["tool_calls"])]
    if thinking:
        m["reasoning"] = "\n".join(thinking)
    return m, call_step, call


def prompt_tokens(group: list[dict]) -> int | None:
    """vLLM's prompt token count for the request that produced this response (the trace keeps the usage)."""
    for s in group:
        n = (s.get("metrics") or {}).get("prompt_tokens")
        if n:
            return int(n)
    return None


EDIT_ORDER = ["filepath", "old_string", "new_string", "allow_multiple"]
RECOVERY_THOUGHT = ("The edit_file call failed because old_string does not match the current text of `{fp}`. "
                    "I will read lines {a}-{b} again and copy the exact lines before retrying the edit.")


def locate(text: str, old: str, new: str, fp: str) -> tuple[int, int] | None:
    """0-based first and last line of the block a failed edit meant, on the current file text."""
    status, _, info = rb.plan_edit(text, old, new, None, fp)
    if (status.startswith("ok") or status == "syntax") and "s" in info:
        return info["s"], info["e"]
    first = next((x for x in old.splitlines() if x.strip()), None)
    if first is None:
        return None
    lines = text.splitlines()
    scored = sorted(((difflib.SequenceMatcher(None, first.strip(), x.strip()).ratio(), i)
                     for i, x in enumerate(lines) if x.strip()), reverse=True)
    if not scored or scored[0][0] < 0.8 or (len(scored) > 1 and scored[1][0] >= scored[0][0] - 0.02):
        return None
    i = scored[0][1]
    return i, min(len(lines) - 1, i + max(0, len(old.splitlines()) - 1))


def read_call(fp: str, text: str, span: tuple[int, int]) -> dict:
    n = len(text.splitlines())
    a, b = max(1, span[0] + 1 - 5), min(n, span[1] + 1 + 10)
    return {"role": "assistant", "content": None, "reasoning": RECOVERY_THOUGHT.format(fp=fp, a=a, b=b),
            "tool_calls": [{"id": "call_recover", "type": "function",
                            "function": {"name": "read_file", "arguments": {"filepath": fp, "start_line": a, "end_line": b}}}]}


def exact_block(text: str, s: int, e: int) -> str | None:
    """Lines s..e of text, widened by whole lines until the string occurs exactly once."""
    lines = text.splitlines()
    while True:
        block = "\n".join(lines[s:e + 1])
        if block and text.count(block) == 1:
            return block
        if s == 0 and e >= len(lines) - 1:
            return None
        s, e = max(0, s - 1), min(len(lines) - 1, e + 1)


def repair(text: str, fp: str, old: str, new: str) -> tuple[str, str] | None:
    status, out, info = rb.plan_edit(text, old, new, None, fp)
    if status not in ("ok-tolerant", "ok-lines", "ok-flexible", "ok-regex") or out is None:
        return None
    s, e, end_new = info["s"], info["e"], info["end_new"]
    out_lines = out.splitlines()
    lines = text.splitlines()
    fixed_old = exact_block(text, s, e)
    if fixed_old is None:
        return None
    # The widened block may include context lines on either side; carry them into new unchanged.
    old_lines = fixed_old.splitlines()
    first = text[: text.index(fixed_old)].count("\n")
    before = lines[first:s]
    after = lines[e + 1: first + len(old_lines)]
    fixed_new = "\n".join(before + out_lines[s:end_new + 1] + after)
    r = apply_replacement(text, fixed_old, fixed_new)
    if r.occurrences != 1 or r.strategy != "exact" or r.new_content.rstrip("\n") != out.rstrip("\n"):
        return None
    # Keep only confident repairs: the exact block must look like what the model meant to quote.
    want = [x.strip() for x in old.splitlines() if x.strip()]
    got = [x.strip() for x in lines[s:e + 1] if x.strip()]
    if abs(len(want) - len(got)) > 1 or difflib.SequenceMatcher(None, "\n".join(want), "\n".join(got)).ratio() < 0.85:
        return None
    return fixed_old, fixed_new


def export(root: Path, snap: Snap, counts: Counter, edit_records: bool = False, recovery: bool = False):
    results = {}
    for rf in root.rglob("task_results.jsonl"):
        for line in rf.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                results[r["instance_id"]] = r
    for tf in sorted(root.rglob("trace_*.json")):
        task = tf.stem.removeprefix("trace_")
        resolved = bool(results.get(task, {}).get("resolved"))
        t = json.loads(tf.read_text(encoding="utf-8"))
        meta = {"task": task, "source": str(root.relative_to(ROOT) if root.is_relative_to(ROOT) else root),
                "resolved_run": resolved}
        msgs: list[dict] = []
        targets: list[list] = []
        state: dict[str, str | None] = {}
        failed = None  # (filepath, old, new, file text) of a "not found" edit in the previous response
        natural = None  # a re-read after such a failure, kept if the next edit succeeds
        counts["traces"] += 1
        for kind, item in responses(t.get("steps", [])):
            if kind in ("system", "user"):
                msgs.append({"role": kind, "content": item})
                continue
            msg, call_step, call = assistant(item)
            if call is None:
                msgs.append(msg)  # a text-only response; the harness nudges next, or the run ends
                continue
            if len(msg["tool_calls"]) > 1:
                counts["multi_call_response"] += 1
            name = call.get("function_name")
            args = call.get("arguments") or {}
            res = obs_json(call_step)
            trainable = not msg.get("content") and len(msg["tool_calls"]) == 1
            target = None
            if recovery and failed is not None:
                ffp, fold, fnew, ftext = failed
                if name == "read_file" and (args.get("filepath") or "").replace("/workspace/", "") == ffp and trainable:
                    natural = (list(msgs), msg, prompt_tokens(item))
                elif name != "read_file" and trainable:
                    span = locate(ftext.replace("\r\n", "\n"), fold, fnew, ffp)
                    if span is None:
                        counts["recovery_unlocated"] += 1
                    else:
                        yield {"kind": "recovery", "messages": msgs + [read_call(ffp, ftext, span)],
                               "targets": [[len(msgs), "recovery_read", prompt_tokens(item)]], "meta": dict(meta, retry=name)}
                        counts["recovery_read"] += 1
            failed = None
            if name == EDIT and isinstance(args.get("old_string"), str) and isinstance(args.get("new_string"), str):
                fp = (args.get("filepath") or "").replace("/workspace/", "")
                if fp not in state:
                    state[fp] = snap.file(task, fp)
                text = state[fp]
                if natural is not None:
                    if res.get("status") == "ok":
                        nm, nmsg, nptok = natural
                        yield {"kind": "recovery", "messages": nm + [nmsg],
                               "targets": [[len(nm), "recovery_read_natural", nptok]], "meta": meta}
                        counts["recovery_read_natural"] += 1
                    natural = None
                if res.get("status") == "ok":
                    target = "edit_ok"
                    if edit_records and trainable:
                        yield {"kind": "edit", "messages": msgs + [msg],
                               "targets": [[len(msgs), "edit_ok", prompt_tokens(item), {"order": EDIT_ORDER}]], "meta": meta}
                        counts["edit_record"] += 1
                        target = None
                    if text is not None:
                        r = apply_replacement(text.replace("\r\n", "\n"), args["old_string"], args["new_string"])
                        state[fp] = r.new_content if r.occurrences else None
                elif "not found" in json.dumps(res).lower() and text is not None:
                    failed = (fp, args["old_string"], args["new_string"], text)
                    base = snap.file(task, fp)
                    if base is not None and text != base and apply_replacement(
                            base.replace("\r\n", "\n"), args["old_string"], args["new_string"]).occurrences:
                        # Quoted the file as it was before the agent's own earlier edit: its new_string was
                        # written against stale text, so a repaired call could undo that edit. Skip.
                        counts["not_found_stale"] += 1
                    elif trainable and (fixed := repair(text.replace("\r\n", "\n"), fp, args["old_string"], args["new_string"])):
                        fixed_msg, _, _ = assistant(item, dict(args, old_string=fixed[0], new_string=fixed[1]))
                        yield {"kind": "repair", "messages": msgs + [fixed_msg],
                               "targets": [[len(msgs), "repair", prompt_tokens(item)] + ([{"order": EDIT_ORDER}] if edit_records else [])],
                               "meta": dict(meta, original_old=args["old_string"])}
                        counts["repair"] += 1
                    else:
                        counts["not_found_unrepaired"] += 1
            elif name == "write_file" and res.get("status") == "ok":
                state[(args.get("filepath") or "").replace("/workspace/", "")] = args.get("content")
            elif name == "run_command" and MUTATING.search(str(args.get("command", ""))):
                state.clear()  # this command may have changed files; stop trusting tracked state
            if target is None and resolved and name != EDIT:
                target = "solved_step"
            if target and trainable:
                targets.append([len(msgs), target, prompt_tokens(item)])
                counts[target] += 1
            elif target:
                counts[target + "_untrainable"] += 1
            msgs.append(msg)
            for c in msg["tool_calls"][:1]:
                msgs.append({"role": "tool", "tool_call_id": c["id"], "content": obs_text(call_step)})
        if targets:
            last = max(t[0] for t in targets)
            yield {"kind": "trajectory", "messages": msgs[: last + 1], "targets": targets, "meta": meta}
            counts["trajectory_records"] += 1


def main() -> None:
    flags = {a for a in sys.argv[1:] if a.startswith("--")}
    argv = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(argv) < 2 or flags - {"--edit-records", "--recovery"}:
        raise SystemExit(__doc__)
    out = Path(argv[0])
    out.parent.mkdir(parents=True, exist_ok=True)
    snap = Snap()
    counts: Counter = Counter()
    seen = set()
    with out.open("w", encoding="utf-8") as f:
        for root in argv[1:]:
            for ex in export(Path(root).resolve(), snap, counts, "--edit-records" in flags, "--recovery" in flags):
                key = hashlib.sha1(json.dumps([ex["messages"], ex["targets"]], sort_keys=True).encode()).hexdigest()
                if key in seen:
                    counts["duplicate"] += 1
                    continue
                seen.add(key)
                ex["id"] = key[:12]
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    print(dict(counts))


if __name__ == "__main__":
    main()
