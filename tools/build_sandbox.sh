#!/usr/bin/env bash
# Build the local sandbox image and wheel set used by tools/localeval.py.
# The dataset's public wheel cache lacks a few test dependencies that the scorer's private cache has;
# without them most gold patches fail locally. pygments 2.21 is parked because rich's rendering tests
# expect 2.20 output, and the harness always injects the newest cached version.
set -euo pipefail
cd "$(dirname "$0")/.."
DATA="$HOME/Downloads/gemma-4-developer-agent"
PY=.venv/Scripts/python
[ -x "$PY" ] || PY=.venv/bin/python

rm -rf .build/wheels .build/sandbox && mkdir -p .build/wheels .build/sandbox .build/wheels_parked
cp "$DATA"/wheels/*.whl .build/wheels/
mv .build/wheels/pygments-2.21.0-py3-none-any.whl .build/wheels_parked/
"$PY" -m pip download -q --only-binary=:all: --no-deps --python-version 3.13 \
  --platform manylinux2014_x86_64 --platform manylinux_2_17_x86_64 --platform any -d .build/wheels \
  typing_inspection dirty_equals inline_snapshot asttokens executing attrs annotated-doc \
  python-multipart ujson orjson

cp "$DATA"/docker/{Dockerfile.public,imp.py,telnetlib.py} .build/sandbox/
cp -r .build/wheels .build/sandbox/wheels
docker build -q -f .build/sandbox/Dockerfile.public -t swebench-sandbox:latest .build/sandbox
# The harness caches unpacked wheels across runs; drop it so the new set is used.
rm -rf "$("$PY" -c 'import tempfile; print(tempfile.gettempdir())')/swegemma_sp_cache_v8"
