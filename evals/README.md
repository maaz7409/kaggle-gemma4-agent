# Task lists

Each file lists task ids, one per line. Pass one to `tools/localeval.py` or `tools/gpu_eval.py` with `--tasks-file`.

## Public practice tasks (FastAPI, Rich, Requests, HTTPX)

| File | Tasks | What it is |
| --- | --- | --- |
| `valid.txt` | 109 | Practice tasks our local setup can grade: the known-good fix passes and the unchanged code fails (fastapi 61, rich 42, requests 5, httpx 1) |
| `dev40.txt` | 40 | Our first dev set |
| `dev36.txt` | 36 | `dev40` minus four tasks whose known-good fix fails locally |
| `dev18.txt` | 18 | A smaller subset of `dev36` |
| `rig-live.txt` | 102 | Practice tasks the Kaggle GPU setup can grade |
| `rig-live-ab2.txt` | 48 | Half of `rig-live`, used for the first 31B comparisons (v5 vs v9, and others) |
| `rig-live-rest.txt` | 54 | The other half of `rig-live` |
| `rig-live-ab3.txt` | 48 | The 48 tasks of `rig-live-rest` used for v5 vs v10 and v10 vs v14 ("practice 48" in the docs) |
| `rig-midlarge.txt` | 43 | Practice tasks whose fix is 13-200 lines ("mid/large" in the docs) |
| `train61.txt` | 61 | Tasks used to make fine-tuning data for the small model |
| `unseen-v1.txt` | 68 | The other public tasks, kept out of the fine-tuning data |
| `unseen-valid.txt` | 48 | Tasks in both `unseen-v1` and `valid`, used to judge the fine-tuned adapters |
| `unseen-v1-b.txt` | 32 | A subset of `unseen-v1` |

## Google-style tasks (closer to the hidden set)

| File | Tasks | What it is |
| --- | --- | --- |
| `ood-repos.txt` | 27 repos | Public Google repositories we mined for tasks (`tools/ood_mine.py`) |
| `ood-v1.txt` | 86 | Tasks that passed grading checks, from 10 of those repositories |
| `ood-v1-hard.txt` | 60 | The hard slice of `ood-v1` ("Google 60" in the docs): fix over 12 lines, or issue text that names few of the identifiers in the fix |

The snapshots for the Google-style tasks are not in this repo. `tools/ood_build.py` rebuilds them on Kaggle.
