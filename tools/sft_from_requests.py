"""Turn gpu_eval request logs (requests.jsonl.gz) into SFT records for tools/sft_tokenize.py (CPU only).

Usage:
  .venv/Scripts/python tools/sft_from_requests.py OUT.jsonl RUN_DIR [RUN_DIR ...]
      [--tasks ~/Downloads/gemma-4-developer-agent/tasks.jsonl] [--exclude-tasks evals/unseen-v1.txt]
      [--model-filter NAME]

RUN_DIR is a downloaded gpu_eval output (requests.jsonl.gz and results/<sub>/c*/task_results.jsonl).
Every logged request is the exact prompt vLLM saw, so turns after ADK events compaction are usable too.
Requests are grouped per conversation (task and served model); a request that extends the previous one
(same messages, then that response and its tool result) joins its sequence, so a conversation becomes
one sequence per compaction window. Targets, as in tools/sft_export.py: edit_ok (edit_file returned
status ok), solved_step (any other tool call of a run whose task resolved). Each target carries vLLM's
prompt token count, which sft_tokenize checks. Records keep the request's tools and system text as sent
(system_suffix ""). --exclude-tasks drops tasks kept for A/Bs; --model-filter keeps one served model
(the base model path, or an adapter name).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

HEAD = "Problem Statement:\n"


def task_index(tasks_path: Path) -> dict[str, list[tuple[str, str]]]:
    """First 60 characters of each problem statement -> [(its first 400 characters, instance id)]."""
    idx: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for line in tasks_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            t = json.loads(line)
            idx[t["problem_statement"][:60]].append((t["problem_statement"][:400], t["instance_id"]))
    return idx


def text_of(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return ""


def task_of(req: dict, idx: dict[str, str]) -> str | None:
    for m in req.get("messages", []):
        if m.get("role") == "user":
            t = text_of(m.get("content"))
            if HEAD in t:
                body = t.split(HEAD, 1)[1]
                hits = [iid for pre, iid in idx.get(body[:60], []) if body.startswith(pre)]
                return hits[0] if len(hits) == 1 else None
            return None
    return None


def response_message(resp: dict) -> dict | None:
    try:
        m = resp["choices"][0]["message"]
    except (KeyError, IndexError, TypeError):
        return None
    out = {"role": "assistant", "content": m.get("content")}
    if m.get("tool_calls"):
        out["tool_calls"] = [{"id": c.get("id"), "type": "function",
                              "function": {"name": c["function"]["name"], "arguments": c["function"].get("arguments") or "{}"}}
                             for c in m["tool_calls"]]
    r = m.get("reasoning") or m.get("reasoning_content")
    if r:
        out["reasoning"] = r
    return out


def args_of(call: dict) -> dict:
    a = call["function"].get("arguments")
    if isinstance(a, dict):
        return a
    try:
        return json.loads(a or "{}")
    except json.JSONDecodeError:
        return {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--tasks", default=str(Path.home() / "Downloads" / "gemma-4-developer-agent" / "tasks.jsonl"))
    ap.add_argument("--exclude-tasks", default=None)
    ap.add_argument("--model-filter", default=None)
    ap.add_argument("--edit-records", action="store_true",
                    help="each edit_ok target in its own record, its call rendered filepath, old_string, new_string")
    args = ap.parse_args()
    idx = task_index(Path(args.tasks))
    exclude = set(Path(args.exclude_tasks).read_text().split()) if args.exclude_tasks else set()
    counts: Counter = Counter()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    with out.open("w", encoding="utf-8") as f:
        for run in map(Path, args.runs):
            resolved: dict[tuple[str, str], bool] = {}
            for rf in run.glob("results/*/c*/task_results.jsonl"):
                sub = rf.parent.parent.name
                for line in rf.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        r = json.loads(line)
                        resolved[(sub, r["instance_id"])] = bool(r.get("resolved"))
            # Which arm a served model belongs to: an adapter name maps to the submission declaring it,
            # the base model path to the submission without an adapter (gpu_eval keeps them in subs/).
            arm_of = {}
            for y in run.glob("subs/*/agent.yaml"):
                ad = next((ln.split(":", 1)[1].strip() for ln in y.read_text(encoding="utf-8").splitlines()
                           if ln.startswith("adapter:")), None)
                arm_of[ad or "BASE"] = y.parent.name
            convs: dict[tuple[str, str], list[dict]] = defaultdict(list)
            pending: list[dict] = []  # after compaction the task prompt is replaced by a summary
            call_task: dict[str, str] = {}
            def note_calls(rec: dict, task: str) -> None:
                for m in rec["req"]["messages"]:
                    for c in m.get("tool_calls") or []:
                        call_task[c.get("id")] = task
                for c in ((rec.get("resp") or {}).get("choices") or [{}])[0].get("message", {}).get("tool_calls") or []:
                    call_task[c.get("id")] = task
            for line in gzip.open(run / "requests.jsonl.gz", "rt", encoding="utf-8"):
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    counts["bad_line"] += 1  # a log cut off mid-write
                    continue
                req = rec.get("req") or {}
                if rec.get("code") != 200 or not req.get("tools") or "resp" not in rec:
                    counts["skip_not_agent_turn"] += 1  # errors and compaction-summary calls
                    continue
                task = task_of(req, idx)
                if task is None:
                    pending.append(rec)
                    continue
                note_calls(rec, task)
                convs[(task, req.get("model"))].append(rec)
            # A compacted request keeps its last events, whose tool-call ids name the conversation.
            changed = True
            while pending and changed:
                changed, rest = False, []
                for rec in sorted(pending, key=lambda r: r["t"]):
                    ids = [c.get("id") for m in rec["req"]["messages"] for c in m.get("tool_calls") or []]
                    task = next((call_task[i] for i in ids if i in call_task), None)
                    if task is None:
                        rest.append(rec)
                        continue
                    note_calls(rec, task); convs[(task, rec["req"].get("model"))].append(rec); changed = True
                    counts["linked_after_compaction"] += 1
                pending = rest
            counts["skip_unknown_task"] += len(pending)
            for key in [k for k in convs if k[0] in exclude or (args.model_filter and k[1] != args.model_filter)]:
                counts["skip_excluded"] += len(convs.pop(key))
            for (task, model), recs in convs.items():
                recs.sort(key=lambda r: r["t"])
                # tool results by call id, from any later request of this conversation
                results = {}
                for r in recs:
                    for m in r["req"]["messages"]:
                        if m.get("role") == "tool" and m.get("tool_call_id"):
                            results[m["tool_call_id"]] = text_of(m.get("content"))
                arm = arm_of.get("BASE" if str(model).startswith("/") else str(model))
                if arm is None:
                    counts["skip_unknown_arm"] += 1
                    continue
                is_resolved = resolved.get((arm, task), False)
                chains: list[list[dict]] = []
                for r in recs:
                    msgs = r["req"]["messages"]
                    if chains:
                        prev = chains[-1][-1]
                        pm = prev["req"]["messages"]
                        resp = response_message(prev["resp"])
                        if (resp is not None and len(msgs) > len(pm) and msgs[: len(pm)] == pm
                                and msgs[len(pm)].get("role") == "assistant"
                                and [c.get("id") for c in msgs[len(pm)].get("tool_calls") or []]
                                == [c.get("id") for c in resp.get("tool_calls") or []]):
                            chains[-1].append(r)
                            continue
                    chains.append([r])
                for chain in chains:
                    last = chain[-1]
                    final = response_message(last["resp"])
                    msgs = list(last["req"]["messages"]) + ([final] if final else [])
                    targets = []
                    for r in chain:
                        i = len(r["req"]["messages"])
                        m = msgs[i] if i < len(msgs) else None
                        calls = (m or {}).get("tool_calls") or []
                        if m is None or m.get("role") != "assistant" or len(calls) != 1 or text_of(m.get("content")).strip():
                            continue
                        name = calls[0]["function"]["name"]
                        res = results.get(calls[0].get("id"), "")
                        try:
                            status = json.loads(res).get("status") if res else None
                        except (json.JSONDecodeError, AttributeError):
                            status = None
                        kind = None
                        if name == "edit_file" and status == "ok":
                            kind = "edit_ok"
                        elif name != "edit_file" and is_resolved:
                            kind = "solved_step"
                        ptok = (r["resp"].get("usage") or {}).get("prompt_tokens")
                        if kind == "edit_ok" and args.edit_records:
                            edit_out = {"kind": "edit", "messages": msgs[: i + 1], "tools": last["req"]["tools"],
                                        "system_suffix": "", "targets": [[i, kind, ptok, {"order": ["filepath", "old_string", "new_string", "allow_multiple"]}]],
                                        "meta": {"task": task, "source": str(run), "model": model, "arm": arm, "resolved_run": is_resolved}}
                            k = hashlib.sha1(json.dumps([edit_out["messages"], edit_out["targets"]], sort_keys=True).encode()).hexdigest()
                            if k not in seen:
                                seen.add(k); edit_out["id"] = k[:12]
                                f.write(json.dumps(edit_out, ensure_ascii=False) + "\n"); counts["edit_record"] += 1
                            continue
                        if kind:
                            targets.append([i, kind, ptok])
                            counts[kind] += 1
                    counts["chains"] += 1
                    if not targets:
                        continue
                    end = max(t[0] for t in targets)
                    rec_out = {"kind": "request_chain", "messages": msgs[: end + 1], "targets": targets,
                               "tools": last["req"]["tools"], "system_suffix": "",
                               "meta": {"task": task, "source": str(run), "model": model, "arm": arm, "resolved_run": is_resolved}}
                    key = hashlib.sha1(json.dumps([rec_out["messages"], targets], sort_keys=True).encode()).hexdigest()
                    if key in seen:
                        counts["duplicate"] += 1
                        continue
                    seen.add(key)
                    rec_out["id"] = key[:12]
                    f.write(json.dumps(rec_out, ensure_ascii=False) + "\n")
                    counts["records"] += 1
    print(dict(counts))


if __name__ == "__main__":
    main()
