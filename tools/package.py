"""Validate a submission directory, zip it, and emit a Kaggle notebook that rebuilds the zip.

Usage: .venv/Scripts/python tools/package.py submissions/v1 [--adapter-from OWNER/KERNEL]

With --adapter-from, the files under adapters/ (copied locally from that kernel's output, for the checks and
hashes) are not embedded: kernel source is capped at 1 MB and an E4B rank-16 adapter is 70 MB. The notebook
attaches the kernel's output, copies each adapter file into submission.zip and checks its sha1.

Writes dist/<name>/submission.zip and dist/<name>/<name>.ipynb. The notebook embeds every file
(base64), so it needs nothing attached except the competition and runs on CPU in seconds.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HARNESS = Path.home() / "gemma-ext" / "Gemma_Competition" / "harness_src" / "x"

ALLOWED_EXT = {".yaml", ".yml", ".md", ".txt", ".py", ".json", ".safetensors"}
ALLOWED_MODELS = {
    "gemma-4-31b-it-qat-w4a16-ct",
    "gemma-4-12b-it-qat-w4a16-ct",
    "gemma-4-e4b-it-qat-w4a16-ct",
    "gemma-4-e2b-it-qat-w4a16-ct",
}
HARNESS_TOOLS = [
    "run_command", "submit_patch", "get_status", "read_file", "edit_file", "write_file",
    "get_code_neighbors", "search_similar_code", "get_code_subgraph",
]
MAX_BYTES = 3 * 1024**3
# Your Kaggle username: kernels are created as <KAGGLE_USER>/gemma4-agent-<version>. Set KAGGLE_USERNAME
# (the variable the Kaggle CLI also reads) or edit this line.
KAGGLE_USER = os.environ.get("KAGGLE_USERNAME", "YOUR_KAGGLE_USERNAME")
COMPETITION = "gemma-4-developer-agent"
# ADK substitutes {name} / {name?} / {app:name} in instructions from session state.
STATE_VAR = re.compile(r"\{+([a-zA-Z_][\w:]*\??)\}+")
# The harness always sets problem_description and sets hints only when non-empty; the "?" form renders as
# empty text instead of raising KeyError when a key is missing.
KNOWN_STATE = {"problem_description", "problem_description?", "hints?", "explore_impl?", "explore_related?", "explore_tests?", "notes?"}


def declared_model(sub: Path) -> str:
    """The one model a submission declares, read from its YAML files.

    Shared by package.py and gpu_eval.py. The name must be one of ALLOWED_MODELS
    exactly, without a provider prefix: the scorer would strip "openai/", but the model registry
    looks names up verbatim, so a bare name keeps the declared, served and registered names equal.
    """
    found = set()
    for f in sorted(sub.rglob("*")):
        if f.is_file() and f.suffix in {".yaml", ".yml"}:
            found |= set(re.findall(r"^\s*model:\s*['\"]?([^'\"\s#]+)", f.read_text(encoding="utf-8"), re.M))
    if len(found) != 1 or not found <= ALLOWED_MODELS:
        raise SystemExit(f"{sub.name}: models must be exactly one allowed model, got {sorted(found)}")
    return found.pop()


def stub_registries():
    """Tool and model registries with stub entries, for compiling a submission without a server."""
    from adk_submission import ModelRegistry, ToolRegistry
    from google.adk.models.lite_llm import LiteLlm
    from google.adk.tools import FunctionTool

    tools = ToolRegistry()
    for name in HARNESS_TOOLS:
        def stub(**kwargs) -> str:
            return "{}"
        stub.__name__ = name
        tools.register(name, FunctionTool(stub))
    models = ModelRegistry()
    for m in ALLOWED_MODELS:
        models.register(m, LiteLlm(model=f"openai/{m}", api_base="http://127.0.0.1:8000/v1", api_key="x"))
    return tools, models


def files_of(sub: Path) -> list[Path]:
    out = []
    for p in sorted(sub.rglob("*")):
        if p.is_symlink():
            raise SystemExit(f"symlink not allowed: {p}")
        if p.is_file():
            if p.suffix.lower() not in ALLOWED_EXT:
                raise SystemExit(f"disallowed extension: {p}")
            out.append(p)
    return out


def check_text(sub: Path, files: list[Path]) -> None:
    roots = [f for f in files if f.parent == sub and f.name in {"agent.yaml", "agent.yml", "root_agent.yaml", "root_agent.yml"}]
    if len(roots) != 1:
        raise SystemExit(f"need exactly one root config, found {roots}")
    model = declared_model(sub)
    for f in files:
        if f.suffix == ".md" and "prompts" in f.parts:
            for m in STATE_VAR.findall(f.read_text(encoding="utf-8")):
                if m not in KNOWN_STATE:
                    raise SystemExit(f"{f}: '{{{m}}}' would be treated as an ADK state variable")
    total = sum(f.stat().st_size for f in files)
    if total >= MAX_BYTES:
        raise SystemExit(f"submission too large: {total}")
    print(f"ok: {len(files)} files, {total} bytes, model {model}")


def check_compiles(sub: Path) -> None:
    """Compile with the official adk_submission compiler against stub tools."""
    if not HARNESS.exists():
        print("skip compile check: harness copy not found")
        return
    sys.path.insert(0, str(HARNESS))
    from adk_submission import compile_submission

    tools, models = stub_registries()
    agent = compile_submission(submission_dir=str(sub), tool_registry=tools, model_registry=models)
    print(f"compiled: {type(agent).__name__} '{agent.name}'")


def build(sub: Path, adapter_from: str | None = None) -> None:
    files = files_of(sub)
    check_text(sub, files)
    check_compiles(sub)
    attached = [f for f in files if adapter_from and f.relative_to(sub).parts[0] == "adapters"]
    if adapter_from and not attached:
        raise SystemExit("--adapter-from given but the submission has no adapters/ files to check against")
    out = ROOT / "dist" / sub.name
    out.mkdir(parents=True, exist_ok=True)
    zpath = out / "submission.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f.relative_to(sub).as_posix())
    payload = {f.relative_to(sub).as_posix(): base64.b64encode(f.read_bytes()).decode() for f in files if f not in attached}
    digests = {k: hashlib.sha1(base64.b64decode(v)).hexdigest()[:12] for k, v in payload.items()}
    from_input = {f.relative_to(sub).as_posix(): hashlib.sha1(f.read_bytes()).hexdigest() for f in attached}
    code = (
        "import base64, hashlib, zipfile\n"
        "from pathlib import Path\n\n"
        f"FILES = {json.dumps(payload, indent=1)}\n"
        f"EXPECTED_SHA1 = {json.dumps(digests, indent=1)}\n"
        f"FROM_INPUT = {json.dumps(from_input, indent=1)}  # adapter files from the attached kernel output\n\n"
        "out = Path('/kaggle/working') if Path('/kaggle/working').is_dir() else Path.cwd()\n"
        "zpath = out / 'submission.zip'\n"
        "with zipfile.ZipFile(zpath, 'w', zipfile.ZIP_DEFLATED) as z:\n"
        "    for name, b64 in FILES.items():\n"
        "        data = base64.b64decode(b64)\n"
        "        assert hashlib.sha1(data).hexdigest()[:12] == EXPECTED_SHA1[name], name\n"
        "        z.writestr(name, data)\n"
        "    import glob\n"
        "    for name, sha in FROM_INPUT.items():\n"
        "        hits = [h for h in glob.glob('/kaggle/input/**/' + name, recursive=True)\n"
        "                if hashlib.sha1(open(h, 'rb').read()).hexdigest() == sha]\n"
        "        assert hits, 'attached adapter file missing or changed: ' + name\n"
        "        z.write(hits[0], name)\n"
        "with zipfile.ZipFile(zpath) as z:\n"
        "    for i in z.infolist():\n"
        "        print(f'{i.file_size:>9}  {i.filename}')\n"
        "print('wrote', zpath)\n"
    )
    nb = {
        "cells": [
            {"cell_type": "markdown", "metadata": {}, "source": [f"# Gemma 4 agent submission: {sub.name}\n", "Writes `/kaggle/working/submission.zip`. CPU only, no inputs needed."]},
            {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": code.splitlines(keepends=True)},
        ],
        "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    (out / f"{sub.name}.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
    # For `kaggle kernels push -p dist/<name>`: private CPU notebook, competition attached, no internet.
    meta = {
        "id": f"{KAGGLE_USER}/gemma4-agent-{sub.name}",
        "title": f"gemma4-agent-{sub.name}",
        "code_file": f"{sub.name}.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": False,
        "competition_sources": [COMPETITION],
        "dataset_sources": [],
        "kernel_sources": [adapter_from] if adapter_from else [],
        "model_sources": [],
    }
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"wrote {zpath} ({zpath.stat().st_size} bytes) and {out / (sub.name + '.ipynb')}")
    for k, v in digests.items():
        print(f"  {v}  {k}")


if __name__ == "__main__":
    src = (ROOT / sys.argv[1]).resolve() if not Path(sys.argv[1]).is_absolute() else Path(sys.argv[1])
    build(src, sys.argv[sys.argv.index("--adapter-from") + 1] if "--adapter-from" in sys.argv else None)
