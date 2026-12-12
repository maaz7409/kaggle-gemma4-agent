"""Render SFT records exactly as vLLM renders the scorer's requests, tokenize them and mark the trained tokens.

Usage:
  .venv/Scripts/python tools/sft_tokenize.py IN.jsonl OUT_DIR [--files runs/sft/e4b-files]
      [--request runs/sft/request.json] [--max-len 32768] [--dataset-id YOUR_KAGGLE_USERNAME/gemma4-e4b-sft]

IN.jsonl comes from tools/sft_export.py, --request from tools/capture_request.py. --files holds the E4B
tokenizer.json, tokenizer_config.json and chat_template.jinja (downloaded from the Kaggle model if
missing). Needs transformers (tokenizer and template only; no torch).

What vLLM 0.19.1 does to a request, and so what this does: the chat template's content format resolves to
"openai", so every string content becomes [{"type": "text", "text": ...}] (the template then adds a space
after the system text); tool-call arguments become dicts; `reasoning` is passed to the template; the
prompt is rendered by the tokenizer's apply_chat_template with the request's tools, enable_thinking=True
and add_generation_prompt=True, and tokenized without adding special tokens.

A trained span is what the model generated for one target turn: from the end of the prompt vLLM rendered
for that request up to and including the <|tool_response> token it stops on. Every span is checked: the
prompt is a prefix of the full rendering, the tokens before the span equal the prompt tokenized alone, and
the span's tokens decode to exactly its text, and (when the trace has it) the prompt has exactly as many
tokens as vLLM reported for that request. The template shows earlier thoughts only after the last user
message, so a run with continuation nudges is split into one sequence per nudge segment.

Output: OUT_DIR/train.jsonl.gz ({"id", "task", "kind", "ids", "spans": [[start, end), ...], "span_kinds"})
plus summary.json and a dataset-metadata.json for a private Kaggle dataset.
"""

from __future__ import annotations

import argparse
import copy
import gzip
import json
import sys
from collections import Counter
from pathlib import Path

from package import KAGGLE_USER

ROOT = Path(__file__).resolve().parent.parent
FILES = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")


def fetch_files(d: Path) -> None:
    missing = [f for f in FILES if not (d / f).exists()]
    if not missing:
        return
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.models.types.model_api_service import ApiDownloadModelInstanceVersionRequest
    from kagglesdk.models.types.model_enums import ModelFramework
    d.mkdir(parents=True, exist_ok=True)
    api = KaggleApi()
    api.authenticate()
    with api.build_kaggle_client() as k:
        for name in missing:
            req = ApiDownloadModelInstanceVersionRequest()
            req.owner_slug, req.model_slug, req.instance_slug = "google", "gemma-4", "gemma-4-e4b-it-qat-w4a16-ct"
            req.framework, req.version_number, req.path = ModelFramework.MODEL_FRAMEWORK_OTHER, 2, name
            resp = k.models.model_api_client.download_model_instance_version(req)
            data = resp.content if hasattr(resp, "content") else resp
            (d / name).write_bytes(data.encode() if isinstance(data, str) else data)
            print("downloaded", name)


def fmt_arg(v) -> str:
    """The chat template's format_argument(value, escape_keys=False)."""
    if isinstance(v, str):
        return '<|"|>' + v + '<|"|>'
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, dict):
        return "{" + ",".join(f"{k}:{fmt_arg(v[k])}" for k in sorted(v)) + "}"
    if isinstance(v, (list, tuple)):
        return "[" + ",".join(fmt_arg(x) for x in v) + "]"
    return str(v)


def call_text(name: str, args: dict, order: list[str] | None) -> str:
    keys = sorted(args) if order is None else [k for k in order if k in args] + sorted(k for k in args if k not in order)
    return "<|tool_call>call:" + name + "{" + ",".join(f"{k}:{fmt_arg(args[k])}" for k in keys) + "}<tool_call|>"


def to_vllm(msgs: list[dict], suffix: str) -> list[dict]:
    """Messages as vLLM hands them to the chat template (content format "openai")."""
    out = []
    for i, m in enumerate(msgs):
        m = copy.deepcopy(m)
        content = m.get("content")
        if m["role"] == "system" and i == 0 and suffix:
            content = content.strip() + suffix
        if isinstance(content, list):  # already content parts (records built from logged requests)
            m["content"] = content
        else:
            m["content"] = [] if content is None else [{"type": "text", "text": content}]
        if m["role"] == "assistant":
            if m.get("reasoning") is not None:
                m["reasoning_content"] = m["reasoning"]
            for c in m.get("tool_calls") or []:
                a = c["function"]["arguments"]
                c["function"]["arguments"] = json.loads(a) if isinstance(a, str) else (a or {})
            if not m.get("tool_calls"):
                m.pop("tool_calls", None)
        out.append(m)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out_dir")
    ap.add_argument("--files", default=str(ROOT / "runs" / "sft" / "e4b-files"))
    ap.add_argument("--request", default=str(ROOT / "runs" / "sft" / "request.json"))
    ap.add_argument("--max-len", type=int, default=32768)
    ap.add_argument("--dataset-id", default=f"{KAGGLE_USER}/gemma4-e4b-sft")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    files = Path(args.files)
    fetch_files(files)
    tok = AutoTokenizer.from_pretrained(str(files))
    req = json.loads(Path(args.request).read_text(encoding="utf-8"))
    tools, suffix = req["tools"], req["system_suffix"]
    stop = tok.convert_tokens_to_ids("<|tool_response>")

    def render(msgs: list[dict], gen: bool, tl: list | None = None) -> str:
        return tok.apply_chat_template(msgs, tools=tools if tl is None else tl, tokenize=False,
                                       add_generation_prompt=gen, enable_thinking=True)

    def encode(text: str):
        return tok(text, add_special_tokens=False, return_offsets_mapping=True)

    counts: Counter = Counter()
    lengths, n_target = [], 0
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_dir / "train.jsonl.gz", "wt", encoding="utf-8") as f:
        for line in open(args.inp, encoding="utf-8"):
            rec = json.loads(line)
            msgs = to_vllm(rec["messages"], rec.get("system_suffix", suffix))
            rec_tools = rec.get("tools", tools)
            users = [i for i, m in enumerate(msgs) if m["role"] == "user"]
            segments: dict[int, list] = {}
            for i, kind, *real in rec["targets"]:
                seg = max(u for u in users if u < i)
                opts = real[1] if len(real) > 1 else {}
                segments.setdefault(seg, []).append((i, kind, real[0] if real else None, opts.get("order")))
            for seg, tg in segments.items():
                last = max(t[0] for t in tg)
                seq = msgs[: last + 1]
                full = render(seq, False, rec_tools)
                ordered = [t for t in tg if t[3]]
                if ordered:
                    # The reordered call is what the model should write; nothing may follow it.
                    i_o, _, _, order = ordered[0]
                    if len(ordered) > 1 or i_o != last:
                        counts["skip_order_not_last"] += len(tg)
                        continue
                    c = seq[i_o]["tool_calls"][0]["function"]
                    sorted_call, wanted = call_text(c["name"], c["arguments"], None), call_text(c["name"], c["arguments"], order)
                    pre_o = render(seq[:i_o], True, rec_tools)
                    tail = full[len(pre_o):]
                    if not full.startswith(pre_o) or tail.count(sorted_call) != 1:
                        counts["skip_order_render"] += len(tg)
                        continue
                    full = pre_o + tail.replace(sorted_call, wanted)
                enc = encode(full)
                ids, offs = enc["input_ids"], enc["offset_mapping"]
                spans, kinds = [], []
                for i, kind, real, order in tg:
                    pre = render(seq[:i], True, rec_tools)
                    upto = full if order else render(seq[: i + 1], False, rec_tools)
                    if not (full.startswith(upto) and upto.startswith(pre) and upto.endswith("<|tool_response>")):
                        counts["skip_not_prefix"] += 1
                        continue
                    pre_ids = encode(pre)["input_ids"]
                    ts = len(pre_ids)
                    if real is not None and ts != real:
                        # vLLM saw a different context (after ADK events compaction the harness sends a
                        # summary of older events instead of the events themselves).
                        counts["skip_context_differs"] += 1
                        continue
                    te = next((j + 1 for j in range(ts, len(ids)) if offs[j][1] >= len(upto)), None)
                    if ids[:ts] != pre_ids or te is None or ids[te - 1] != stop or tok.decode(ids[ts:te]) != full[len(pre):len(upto)]:
                        counts["skip_token_mismatch"] += 1
                        continue
                    if te > args.max_len:
                        counts["skip_too_long"] += 1
                        continue
                    spans.append([ts, te])
                    kinds.append(kind)
                    counts["span_" + kind] += 1
                if not spans:
                    continue
                end = max(e for _, e in spans)
                f.write(json.dumps({"id": f"{rec['id']}-{seg}", "task": rec["meta"]["task"], "kind": rec["kind"],
                                    "resolved_run": rec["meta"]["resolved_run"], "ids": ids[:end],
                                    "spans": spans, "span_kinds": kinds}) + "\n")
                counts["sequences"] += 1
                lengths.append(end)
                n_target += sum(e - s for s, e in spans)
    lengths.sort()
    summary = {"counts": dict(counts), "sequences": len(lengths), "tokens": sum(lengths), "target_tokens": n_target,
               "len_median": lengths[len(lengths) // 2] if lengths else 0, "len_max": lengths[-1] if lengths else 0,
               "tasks": sorted({json.loads(x)["meta"]["task"] for x in open(args.inp, encoding="utf-8")})}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    (out_dir / "dataset-metadata.json").write_text(json.dumps({
        "title": args.dataset_id.split("/")[1], "id": args.dataset_id, "licenses": [{"name": "other"}]}, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "tasks"}))


if __name__ == "__main__":
    sys.exit(main())
