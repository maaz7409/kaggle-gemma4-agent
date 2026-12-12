# How we tested

We got one submission a day, and each one took up to a day or more to score. So the leaderboard was far too slow (and too noisy) to test ideas. We built our own test setups instead.

## Comparing two versions fairly

- Run the old and new version **on the same tasks**, and compare them task by task.
- Look at **why** runs failed (broken edits, no edit at all, out of calls, timeouts), not only the final count.
- Treat a gap of 2 or 3 tasks as noise. Drop ideas that only tie.

## 1. Local setup: `tools/localeval.py`

Runs a version on the public practice tasks on your own machine. It uses the official grading harness in Docker, with Gemma 4 31B served through the Gemini API instead of the grader's own server.

- Good for checking that a version works at all.
- Not a faithful copy of the grader: Gemini serves the full-precision model (the grader uses a 4-bit one), always thinks, and the free tier is slow (a 36-task run takes about 8 hours). So the time limit is stretched (`--time-scale`) and the grader's time is estimated from token counts.
- Setup is in the main [README](../README.md#test-a-version-locally).

## 2. Kaggle GPU setup: `tools/gpu_eval.py`

This was our main test bench. It builds a private Kaggle notebook that copies the grader as closely as we could:

- 4x L4 GPUs, the official wheels (vLLM 0.19.1, swegemma 0.2.11, ADK 1.36.1), the same model and the same tool-call parser.
- Each version runs under its own `eval_config.yaml`, with the same sandbox the grader uses.
- Several versions run on the same tasks, chunk by chunk, so even a run that is cut short gives a fair side-by-side result.
- Because we ran several tasks at once (the grader runs one at a time), we stretched the time limit, usually 2x (`--time-scale 2.0`).
- It saves every request and response, so we could read the raw traces afterwards. That is how we found most of our problems.

Example: v10 vs v11 on 48 practice tasks, 4 tasks at a time:

```
.venv/Scripts/python tools/gpu_eval.py ab4 submissions/v10 submissions/v11 --tasks-file evals/rig-live-ab2.txt --concurrency 4 --parallel-arms --chunk 16 --budget-min 150 --time-scale 2.0
kaggle kernels push -p dist/gpueval-ab4 -t 10800
```

Always pass `-t` (a time cap) when pushing. Kaggle gives 30 GPU hours a week per account, 4 GPUs count double, and a run that hits the weekly limit is killed with its output lost.

The public wheel cache lacks a few test packages, so some tasks can never pass. We kept those wheels in a private Kaggle dataset (`<your-username>/gemma4-test-wheels`; the list is in `tools/build_sandbox.sh`). Without it, use `--public-wheels-only`. `tools/gold_sweep.py` grades each task's known-good fix in the same environment, to find which tasks the setup can grade at all.

## 3. A test set that looks like the hidden tasks

At first we tested only on the public practice tasks (FastAPI, Rich, Requests, HTTPX). A few days in, the forum told us the hidden tasks come from other, most likely Google-internal, repositories. Code like that looks different: tests live next to the module as `<name>_test.py`, and the issue text is often a short change description.

So we built a test set from Google's public open-source repositories:

1. `tools/ood_mine.py` walks the repositories in `evals/ood-repos.txt` and keeps commits that look like a task: a small source change that ships with a new test. It found 482 candidates in 22 repositories.
2. `tools/ood_audit.py` checks each candidate with git only (the patches apply, the test and source parts are split the way the grader splits them, no duplicates).
3. `tools/ood_build.py` builds a Kaggle CPU notebook that turns candidates into real tasks and grades them. It checked 198 of them. A task was kept only if the known-good fix passed twice and the unchanged code failed: **86 tasks from 10 repositories** (`evals/ood-v1.txt`).
4. The **hard slice** is 60 of those 86 (`evals/ood-v1-hard.txt`): tasks whose fix is over 12 lines, or whose issue text names fewer than 10% of the identifiers in the fix. This is "Google 60" in [versions.md](versions.md), and the set closest to the hidden tasks.

This set caught at least one false win: the code-search skill (v19) doubled the solve rate on bigger practice tasks and did nothing here.

## 4. Reading the results

| Tool | What it does |
| --- | --- |
| `tools/trace_stats.py` | Solve rate, how `edit_file` calls failed, when the first edit came, how runs ended. Compares several runs on the tasks they share |
| `tools/diagnose.py` | For each unsolved task, the first reason it failed: empty patch, wrong files, some of the right files, breaks import, crash, wrong behaviour |
| `tools/edit_misses.py` | Why the small model's edits missed: compares the text it tried to replace with what it last read |

## 5. Fine-tuning tools (small model only)

We tried LoRA fine-tuning of the small E4B model on its own good steps. None of the three adapters solved more tasks than the plain model.

| Tool | What it does |
| --- | --- |
| `tools/capture_request.py` | Records the exact request the grader's stack sends to the model, with a fake server, no GPU |
| `tools/sft_export.py`, `tools/sft_from_requests.py` | Turn our run traces into training examples (good edits, steps of solved runs, repaired edits) |
| `tools/sft_reweight.py` | Rebalances that data (used for the last adapter) |
| `tools/sft_tokenize.py` | Renders and tokenizes the examples exactly as vLLM does, and marks which tokens to train on |
| `tools/lora_probe.py` | Checks on Kaggle that the grader's vLLM setup loads a LoRA adapter |
| `tools/lora_train.py` | Trains the adapter on Kaggle's 4x L4 |

## Task lists

What each file in `evals/` holds is in [evals/README.md](../evals/README.md).
