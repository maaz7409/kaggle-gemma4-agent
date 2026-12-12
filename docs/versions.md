# Every version

Each folder in `submissions/` is one version of the agent. Most versions build on an earlier one ("v10 = v5 + two prompt lines"). A version that was submitted was never edited afterwards. The six submitted versions (v1, v3, v5-e4b, v10, v14, v19) match the notebooks we submitted on Kaggle byte for byte.

There is no `v4` folder: v4 was a set of prompt fixes that went straight into v5. There are no 31B folders for v6 and v7; those numbers were used only for small-model (E4B) versions.

![How every version connects](img/version-flow.png)

## How to read the results

- "21 vs 18 of 48" means both versions ran the same 48 tasks on our Kaggle GPU setup, and solved 21 and 18.
- A single run is noisy: the same version can score a few tasks higher or lower by chance. So a gap of 2 or 3 tasks is a hint, not proof.
- The test sets are described in [testing.md](testing.md). In short: **practice 48** and **mid/large** are tasks from the public practice set (FastAPI, Rich and others). **Google 60** is our harder set built from Google's open-source repositories, closer to the hidden tasks.
- Board scores are public / private.

## Main line (31B model)

| Version | Change (built on) | Best evidence | Board | Verdict |
| --- | --- | --- | --- | --- |
| v1 | Our own single agent: 30 calls, 8 min, thinking 4,096 tokens, 180 s per command | none before submitting | 0.13 / 0.13 | Baseline |
| v3 | v1 + one correct `edit_file` example in the prompt and a note about the parser bug; thinking cut to 1,024 | Other teams had shown the bug broke 26-64% of edits and the example cut it to under 1%. 88-89% of our later 31B edits applied | 0.20 / 0.13, then 0.17 / 0.12, 0.17 / 0.18, 0.17 / 0.17 | Submitted 4 times |
| v5 | v3 + corrected facts about grading (v4) + 60 s limit per shell command | On Google 60, run twice: v3 hit the task time limit 7 times in 120 runs, v14 (which has the 60 s limit) once | not submitted | Base for the next tests |
| v10 | v5 + "at the budget warning, stop searching and edit or submit; never repeat a search" | Practice 48: 21 vs 18 (5 tasks only v10 solved, 2 only v5). Runs with no edit 12 → 7 | **0.17 / 0.18** | Our medal entry |
| v14 | v10 + the issue text kept in the system prompt + "re-read the file after a summary" | Practice 48: 22 vs v10's 21. Google 60, run twice: 23 and 22 vs v3's 19 and 19 | 0.15 / 0.17, then 0.15 / 0.17 | Best on our tests |

## Side experiments (31B model)

| Version | Change (built on) | Best evidence | Board | Verdict |
| --- | --- | --- | --- | --- |
| v1-nothink | v1 with thinking turned off | Other teams' public results: thinking off averaged 5.9 of 58 | - | Never run |
| v1-think1k | v1 with thinking cut to 1,024 tokens | A full 4,096-token thought costs about 2 of the 8 minutes | - | Merged into v3 |
| v2 | v1 + no scratch files, check at most once | Its local test was lost to a broken setup | - | Dropped |
| v8 | v5 + a Python-script fallback for failed edits, max 80 turns | 8 vs v5's 9 of 32 | - | Dropped |
| v9 | v5 + temperature 1.0 and top_k 64 (Gemma's recommended sampling) | 16 vs v5's 18 of 48 | - | Dropped |
| v11 | v10 without the `write_file` tool and without reproduction scripts | More data reversed the reason for it | - | Never run |
| v12 | v10 with 36 calls instead of 30 | Other teams' 36-call versions ran past 12 hours and scored nothing | - | Never run |
| v13 | v10 with 5 minutes instead of 8 | Built to test the 12-hour limit; the forum answered it first | - | Never run |
| v15 | v14 without the model's earlier thoughts in the history | 17 vs v14's 22 of 48. Half as many history summaries, but fewer solves | - | Dropped |
| v16 | v14 + learn the repo's conventions from its own tests | 14 vs v14's 14 of 34 (Google 60, clean tasks only) | - | Dropped |
| v17 | v14 + one "explorer" sub-agent, 40 calls | Small test: 3 of 8, but the explorer ignored its call limit | - | Dropped |
| v18 | v14 + three explorer sub-agents side by side | Small test: 2 of 8; the budget was used up in 7 of 8 runs | - | Dropped |
| v19 | v14 + a code-search skill (`locate.py`) | Mid/large 32: 7 vs v14's 2 | 0.15 / 0.10 | Submitted |
| v20 | v19 + a better `locate.py`, bigger non-overlapping reads | Mid/large 32: 5 | - | Not submitted |
| v21 | v20 with the search as the first call | Mid/large 32: 7 and 8. Google 60: 23, same as v14 | - | Not submitted |
| v22 | v21 + notes saved by a small "echo" sub-agent | 6 vs v21's 9 of 43 | - | Dropped |
| v23 | v3's prompt + the search skill | 2 vs v3's 4 of 32 | - | Dropped |
| v24 | v14 run inside a sub-agent, so the history is never summarized | Google 60: 23, same as v14. Practice 48: 20 vs 22 | - | Dropped |
| v25 | v14 + a required check of the new behaviour after editing | 43 vs about 49.5 of 151 across three test sets (worse) | - | Dropped |
| v26 | v3 + the same required check | Not run, because v25 lost | - | Never run |

Over six runs on the same 32 mid/large practice tasks, the search-skill versions (v19-v21) averaged 6.25 against v14's 3.0. On Google 60 the gain disappeared. Our best guess: the model already knows popular repos like FastAPI, so a better map helps there. On unfamiliar code, finding things was not the real problem.

## Small model (Gemma 4 E4B)

We worked on the small E4B model from 8 to 10 November, then stopped and kept to 31B.

| Version | Change (built on) | Best evidence | Board | Verdict |
| --- | --- | --- | --- | --- |
| v3-e4b | v3 on E4B | 3 of 36 | - | Dropped |
| v3-e4b-anchor | v3-e4b + stricter rules for copying the old text in an edit | 4 of 36 (3 of 36 on a rerun) | - | Base for v5-e4b |
| v5-e4b | v3-e4b-anchor + the v4 grading facts + 60 s per command | 5 vs 3 of 36 against anchor | 0.05 / 0.03 | Submitted once |
| v5-e4b-lora | v5-e4b + LoRA adapter `e4b-sft-v1` | No more solves than v5-e4b | - | Dropped |
| v5-e4b-lora2 | v5-e4b + LoRA adapter `e4b-sft-v2` | No more solves than v5-e4b | - | Dropped |
| v5-e4b-lora4 | v5-e4b + LoRA adapter `e4b-sft-v4` | No more solves than v5-e4b | - | Dropped |
| v5-e4b-t07 | v5-e4b at temperature 0.7 | 9 vs 8 of 61 practice tasks | - | Temperature stayed 0.2 |
| v5-e4b-t10 | v5-e4b at temperature 1.0 | Sampling test | - | Temperature stayed 0.2 |
| v6-e4b-blockedit | v5-e4b with edits done by a "block-edit" skill script | Small test: 2 vs 3 of 24; E4B could not drive the skill | - | Dropped |
| v7-e4b | v5-e4b + more rules about re-reading after an edit | Built when E4B work stopped | - | Never run |

The LoRA adapters learned some habits (for example, re-reading a file after a failed edit) but did not make the model fix more tasks. The adapter weights are not in this repo.
