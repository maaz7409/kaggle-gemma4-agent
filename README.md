# Gemma 4 coding agent (Kaggle "Gemma 4 Developer Agent", 146th place)

This is our team's code for Kaggle's [Gemma 4 Developer Agent](https://www.kaggle.com/competitions/gemma-4-developer-agent) competition.
We finished **146th of 7,142 teams (silver medal)** with a private score of **0.18**: our agent fixed about 11 of the 58 hidden tasks in the private half.

The repo holds every version of the agent we built (v1 to v26, plus the small-model ones), the tools we used to test them, and our raw working notes.

## The challenge in short

Build a coding agent on Google's Gemma 4 model. Each task is like a GitHub issue plus a copy of the repository. The agent reads the code, edits it, and hands back a patch. Hidden tests then decide whether the task is solved.

The limits were tight:

- **30 tool calls and 8 minutes per task.**
- About 120 hidden tasks, run one after another on 4 L4 GPUs. The whole run had to finish within 12 hours, or the submission got no score.
- The model weights were fixed (small LoRA add-ons were allowed). So a submission is mostly a small folder: an agent config, a system prompt and a few settings.

## Our agent

One Gemma 4 31B model in a loop: think briefly, call one tool, read the result, repeat until it submits a patch. No sub-agents and no fine-tuning in the entries that scored best.

The version that won our medal is **[`submissions/v10`](submissions/v10)**:

| File | What it sets |
| --- | --- |
| [`agent.yaml`](submissions/v10/agent.yaml) | Model `gemma-4-31b-it-qat-w4a16-ct` and the six standard tools: `run_command`, `read_file`, `edit_file`, `write_file`, `get_status`, `submit_patch` |
| [`prompts/system.md`](submissions/v10/prompts/system.md) | The system prompt: how grading works, the call budget, a six-step method and a few rules |
| [`configs/sampling.yaml`](submissions/v10/configs/sampling.yaml) | Temperature 0.2, top_p 0.95, up to 8,192 output tokens, thinking budget 1,024 tokens |
| [`eval_config.yaml`](submissions/v10/eval_config.yaml) | 30 tool calls, 8 minutes, 100 turns, 60 seconds per shell command |

[`submissions/v14`](submissions/v14) is the same plus one fix (it keeps the issue text in the system prompt). It did best on our two main test sets.

## What we changed, and what it did

![How every version connects](docs/img/version-flow.png)

The main line was four small changes. Each one fixed a problem we could see in the logs. None of them, on its own, moved the score by more than the noise.

| Version | Change | Problem it fixed |
| --- | --- | --- |
| v3 | One correct example of an `edit_file` call in the prompt | The server's tool-call parser silently broke edits when the model missed one closing quote marker |
| v5 | 60 s limit per shell command (was 180 s) | Slow commands eating the 8 minutes |
| v10 | "When you see the budget warning, stop searching and edit or submit. Never repeat a search." | Runs ending with no edit at all |
| v14 | The issue text is also kept in the system prompt | When the chat got long, the history summary dropped the task description |

Bigger ideas (sub-agents, a code-search tool, a forced self-check, LoRA fine-tuning of the small model) tied or lost on our tests. The full list, with numbers, is in [docs/versions.md](docs/versions.md).

## Results

![Public vs private for all 10 submissions](docs/img/scores.png)

| # | Date (2026) | Version | Public | Private |
| --- | --- | --- | --- | --- |
| 1 | 7 Nov | v1 | 0.13 | 0.13 |
| 2 | 8 Nov | v3 | 0.20 | 0.13 |
| 3 | 9 Nov | v5-e4b (small E4B model) | 0.05 | 0.03 |
| 4 | 10 Nov | **v10** | 0.17 | **0.18** |
| 5 | 15 Nov | v14 | 0.15 | 0.17 |
| 6 | 16 Nov | v19 | 0.15 | 0.10 |
| 7 | 17 Nov | v3 again | 0.17 | 0.12 |
| 8 | 24 Nov | v3 again | 0.17 | 0.18 |
| 9 | 27 Nov | v14 again | 0.15 | 0.17 |
| 10 | 30 Nov | v3 again | 0.17 | 0.17 |

Each half of the hidden set has 58 tasks, so 0.17 is 10 tasks and 0.18 is 11.

Two honest notes:

- **The leaderboard was mostly noise.** The same v3 files, submitted four times, scored 0.12 to 0.18 on private. Across our nine 31B submissions, public and private scores were almost unrelated.
- **Our final pick was mostly luck.** We left Kaggle's default choice (the two best public scores). That was v3 (0.20 public, 0.13 private) and v10, picked from a four-way tie at 0.17 public. v10 happened to score 0.18. Our own plan, v3 + v14, would have given 0.17.

More detail: [docs/results.md](docs/results.md).

## What's in this repo

| Path | What |
| --- | --- |
| `submissions/` | Every agent version, one folder each. See [docs/versions.md](docs/versions.md) |
| `tools/package.py` | Checks a version folder and builds `dist/<version>/submission.zip`, plus a small Kaggle notebook that rebuilds the zip |
| `tools/localeval.py` | Runs a version on the public practice tasks on your machine, in Docker, using Gemma 4 31B through the Gemini API |
| `tools/gpu_eval.py` | Builds a Kaggle GPU notebook that runs versions on the same setup as the real grader (4x L4, vLLM) |
| `tools/` (others) | Result analysis, our out-of-distribution test-set builder, and the LoRA fine-tuning tools. See [docs/testing.md](docs/testing.md) |
| `evals/` | Lists of task ids we tested on. See [evals/README.md](evals/README.md) |
| `docs/` | [versions](docs/versions.md), [results](docs/results.md), [how we tested](docs/testing.md), and our raw [lab notes](docs/lab-notes.md) |

## Using it

The tools were written for Python 3.13 on Windows (Git Bash), so commands below use `.venv/Scripts/python`. On Linux or macOS use `.venv/bin/python`.

### Setup

1. Join the competition on Kaggle and set up the [Kaggle API](https://github.com/Kaggle/kaggle-api) token.
2. Download the competition data and the official wheels:
   ```
   kaggle competitions download gemma-4-developer-agent -p ~/Downloads/gemma-4-developer-agent
   kaggle datasets download metric/gemma-4-developer-agent-wheelhouse -p ~/gemma-wheelhouse --unzip
   ```
   Unzip the competition archive in place. Several tools expect the data at `~/Downloads/gemma-4-developer-agent`.
3. Create a Python 3.13 virtual environment and install:
   ```
   py -3.13 -m venv .venv
   .venv/Scripts/python -m pip install --no-deps ~/gemma-wheelhouse/swegemma-*.whl ~/gemma-wheelhouse/adk_submission-*.whl ~/gemma-wheelhouse/adk_eval_core-*.whl
   .venv/Scripts/python -m pip install -r requirements.txt
   ```
4. Set `KAGGLE_USERNAME` to your Kaggle username. The tools name the notebooks they create after it.

### Build and submit a version

```
.venv/Scripts/python tools/package.py submissions/v10
kaggle kernels push -p dist/v10
kaggle kernels status <your-username>/gemma4-agent-v10
kaggle competitions submit gemma-4-developer-agent -k <your-username>/gemma4-agent-v10 -v 1 -f submission.zip -m "v10"
```

Wait until the notebook's status is COMPLETE before you submit. The competition has ended, so this only works if Kaggle accepts late submissions.

### Test a version locally

Needs Docker and a free Gemini API key from Google AI Studio.

1. Run `bash tools/build_sandbox.sh` once. It builds the Docker sandbox and adds a few test packages the public wheel cache lacks.
2. Put `GEMINI_API_KEY=...` in a `.env` file in the repo root (it is gitignored).
3. Check one task, then a set:
   ```
   .venv/Scripts/python tools/localeval.py submissions/v10 --task requests_7315
   .venv/Scripts/python tools/localeval.py submissions/v10 --tasks-file evals/dev36.txt --concurrency 2 --name v10-dev36
   ```
   Results go to `runs/<name>/`. The Gemini free tier is slow (a 36-task run takes about 8 hours), and Gemini serves the full-precision model, not the 4-bit one the grader uses. So treat local results as a rough check.

For runs on Kaggle GPUs, see [docs/testing.md](docs/testing.md).

## Things that are not included

- **LoRA adapter weights** for `v5-e4b-lora*` (70 MB each, gitignored). The folders hold only the config. You can retrain them with `tools/lora_train.py`, but none of them beat the plain model.
- **Our private Kaggle datasets** (the extra test wheels and the fine-tuning data). The tools point to `<your-username>/gemma4-test-wheels` and `<your-username>/gemma4-e4b-sft`. Create your own, or run `gpu_eval.py` with `--public-wheels-only`.
- **The official harness source.** `package.py` skips its compile check when that is missing. The other checks still run.

## Team

Team "Ballin_real" on Kaggle: Anshul Patil and Mohd Maaz Khan.

## License

[MIT](LICENSE).
