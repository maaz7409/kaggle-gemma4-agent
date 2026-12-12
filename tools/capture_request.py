"""Capture the exact chat request the scorer's ADK stack sends to vLLM, offline (no model, no GPU).

Usage:
  .venv/Scripts/python tools/capture_request.py [SUBMISSION_DIR] [OUT.json]
  (defaults: submissions/v5-e4b, runs/sft/request.json)

A fake OpenAI-compatible server on localhost answers two turns with a thought and a tool call, then a
final text. The submission is compiled with the scorer's own tool registry (swegemma), model registry
shape (LiteLlm "openai/<model path>") and LiteLLM reasoning patch (adk_submission), so the recorded
bodies show what vLLM receives: the system text (instruction plus ADK's identity line), the six tool
declarations, how earlier thoughts come back (as both `reasoning` and `reasoning_content`) and how tool
results are serialized. tools/sft_tokenize.py reads the output.
"""

from __future__ import annotations

import asyncio
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = "/kaggle/input/models/google/gemma-4/other/{model}/2"
MARK = "PRIOR THOUGHT"
BODIES: list[dict] = []


def reply(n: int) -> dict:
    msg: dict = {"role": "assistant", "content": "done"}
    fin = "stop"
    if n < 2:
        name, args = [("get_status", {}), ("read_file", {"filepath": "/workspace/x.py", "start_line": 1, "end_line": 5})][n]
        msg = {"role": "assistant", "content": None, "reasoning_content": f"{MARK} {n}",
               "tool_calls": [{"id": f"chatcmpl-tool-{n}", "type": "function",
                               "function": {"name": name, "arguments": json.dumps(args)}}]}
        fin = "tool_calls"
    return {"id": f"x{n}", "object": "chat.completion", "created": 0, "model": "m",
            "choices": [{"index": 0, "message": msg, "finish_reason": fin}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}


class Handler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        BODIES.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        out = json.dumps(reply(len(BODIES) - 1)).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a) -> None:
        pass


def raw_docstrings(tools: dict) -> None:
    """ADK sends func.__doc__ as the tool description. Python 3.13+ strips docstring indentation at compile
    time; the scorer runs 3.12, so restore each tool's docstring exactly as written in its source file."""
    if sys.version_info < (3, 13):
        return
    import ast
    import inspect
    for fn in tools.values():
        fn = inspect.unwrap(fn)
        code = getattr(fn, "__code__", None)
        if code is None or not fn.__doc__:
            continue
        tree = ast.parse(Path(code.co_filename).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == code.co_name
                    and node.lineno <= code.co_firstlineno + len(node.decorator_list)
                    and node.body and isinstance(node.body[0], ast.Expr)
                    and isinstance(node.body[0].value, ast.Constant) and isinstance(node.body[0].value.value, str)
                    and node.lineno >= code.co_firstlineno):
                fn.__doc__ = node.body[0].value.value
                break
        else:
            raise SystemExit(f"no source docstring found for {code.co_name}")


def main() -> None:
    sub = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "submissions" / "v5-e4b").resolve()
    out = Path(sys.argv[2] if len(sys.argv) > 2 else ROOT / "runs" / "sft" / "request.json")
    srv = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    from adk_submission.compiler import compile_submission
    from adk_submission.discovery import discover_declared_models
    from adk_submission.registry import ModelRegistry
    from adk_submission.resolvers.generation import install_litellm_reasoning_patch
    from google.adk.models.lite_llm import LiteLlm
    from google.adk.runners import InMemoryRunner
    from google.genai import types
    from swegemma.context import SwegemmaContext

    install_litellm_reasoning_patch()
    model = sorted(discover_declared_models(str(sub)))[0]
    reg = ModelRegistry()
    reg.register(model, LiteLlm(model="openai/" + MODEL_PATH.format(model=model),
                                api_base=f"http://127.0.0.1:{srv.server_address[1]}/v1", api_key="EMPTY"))
    tools = SwegemmaContext().create_tools()
    raw_docstrings(tools)
    agent = compile_submission(submission_dir=sub, tool_registry=tools, model_registry=reg)

    async def run() -> None:
        runner = InMemoryRunner(agent=agent, app_name="capture")
        s = await runner.session_service.create_session(app_name="capture", user_id="u")
        msg = types.Content(role="user", parts=[types.Part(text="TASK TEXT")])
        async for _ in runner.run_async(user_id="u", session_id=s.id, new_message=msg):
            pass

    try:
        asyncio.run(run())
    except Exception as e:  # tools fail without a sandbox; the requests are what matter
        print("run ended early:", type(e).__name__, str(e)[:200])
    last = BODIES[-1]
    system = last["messages"][0]["content"]
    instruction = (sub / "prompts" / "system.md").read_text(encoding="utf-8").strip()
    assert system.startswith(instruction), "system text does not start with the instruction"
    thoughts = [m.get("reasoning") for m in last["messages"] if m.get("role") == "assistant"]
    assert all(t and t.startswith(MARK) for t in thoughts), thoughts
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"submission": sub.name, "model": model, "tools": last["tools"],
               "system_suffix": system[len(instruction):],
               "sampling": {k: v for k, v in last.items() if k not in ("messages", "tools")},
               "bodies": BODIES}, out.open("w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"wrote {out}: {len(BODIES)} requests, {len(last['tools'])} tools, earlier thoughts sent back: yes; "
          f"system suffix {system[len(instruction):]!r}")


if __name__ == "__main__":
    main()
