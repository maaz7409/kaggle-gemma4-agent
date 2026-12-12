> **About this file.** These are our raw working notes, written day by day during the competition (7-27 November 2026)
> and kept as they were. They are dense and full of shorthand, and some early guesses were corrected later in the same file.
> The notes stop before the final results; for those, and for a simpler summary, see [results.md](results.md) and
> [versions.md](versions.md). Names like `panda21105/...` and `maazk10/...` are our private Kaggle notebooks and datasets.

# Status

Updated 2026-11-24 20:00 UTC.

## Facts the design rests on

From the harness README, the harness source (swegemma 0.2.11 / adk_submission 0.2.13 copies in
public repos), and public competitor logs. "Host" = Kaggle staff on the forum, as reported by a
competitor; not read first-hand.

- Scorer runs test tasks **sequentially**; if the whole run passes **12 h it errors** (host, early Oct;
  a fix to score unfinished tasks as 0 was "planned", not confirmed).
- `eval_config.yaml` fields read: `timeout_seconds`, `max_tool_calls`, `max_time_minutes`, `max_turns`.
  Default is no limit. `max_time_minutes` is a hard `asyncio.timeout` around the agent loop; the
  working-tree diff is still extracted and graded after a timeout.
- Public LB = 58 tasks; hidden set about 120-129 split evenly public/private. **None of the training
  repos (fastapi, rich, requests, httpx) is in the test set** (Ryan Holbrook, staff, 2026-10-09, forum
  747248); every hidden task validates with its gold patch. Checked 2026-11-10; earlier notes here
  wrongly assumed the same 4 repos.
- 31B decodes ~25 tok/s single-stream on the scorer. An 8 min / 28 call config took ~7.8 h for 129
  tasks. E4B ran 129 tasks in ~75 min.
- Loop exits only after `submit_patch`; otherwise up to 3 nudges. The diff is extracted either way.
- Edits to tests / conftest / pytest.ini / pyproject.toml / setup.cfg / tox.ini are stripped.
- ADK interpolates `{name}` in instructions from session state; prompts must avoid braces.
- Competitor measurements (single source, treat as hints): literal shell examples in the prompt raise
  malformed tool-call names (31% vs 5%); long prompts with stacked rules cut the edit rate;
  `max_output_tokens: 16384` caused context-overflow errors, 8192 fixed them; 34 of 35 solves never ran
  a test; a 129-task local rate maps roughly 1:1 to the public LB.
- Training tasks: median gold patch 12 changed lines; 43/129 change <= 5 lines; 37 touch >1 source file.

## Read from the official wheels (gemma-4-developer-agent-wheelhouse, 2026-11-07)

- Scorer stack: google-adk 1.36.1, google-genai 2.11.0, swegemma 0.2.11, adk_submission 0.2.13,
  vllm 0.19.1. ADK 1.36.1 pins litellm 1.83.7-1.83.14; the local venv uses 1.83.14.
- ADK's LiteLlm forwards only temperature / max tokens / top_p / top_k / stop / penalties, but
  `adk_submission` bridges `thinking_config` into vLLM `extra_body.chat_template_kwargs.enable_thinking`
  and `thinking_token_budget`. Defaults if unset: max_output_tokens 16384, thinking_budget 4096 (on).
- A task counts as resolved only if every test file touched by test_patch exits 0 (plus JUnit checks).
- `write_file` rejects `/tmp` paths (workspace only). Scratch files at the repo root are harmless to
  grading because only the targeted test files run.

## Local rig (tools/localeval.py)

- Official harness + Docker sandbox (`swebench-sandbox:latest` built from docker/Dockerfile.public),
  model = `gemma-4-31b-it` on the Gemini API (native `gemini/` route; the OpenAI-compat route leaks
  thoughts into content and rejects vLLM fields).
- Gemini always thinks and rejects any budget or level, so thinking A/Bs cannot run locally.
- Free tier is slow (~25 s per call, some 503/500s absorbed by retries); run tasks concurrently.
- Windows host bug: the harness resolves tool paths with pathlib, so `/workspace` became
  `C:\workspace` and read_file / edit_file / write_file broke. Patched in the rig to POSIX rules.
- `--oracle` grades the gold patch per task to find what the local environment can solve.
- Further local-environment fixes (all in the rig or tools/build_sandbox.sh): the cached release of
  the repo under test shadows the workspace (site-packages precedes the .pth entries), so leave
  that wheel out; the newest-wheel injection breaks old snapshots (starlette 1.6), so install the
  repo's pins after it; add missing test wheels; park pygments 2.21.
- Gold sweep: 111/129 pass locally (fastapi 61/67, rich 42/48, requests 7/13, httpx 1/1). The 18
  failures are environment residue (network-only requests tests, pygments rendering, starlette).
  Null sweep: 2/129 pass unpatched (fastapi_14851, fastapi_14077). Valid tasks (gold pass, null
  fail): 109, listed in evals/valid.txt (fastapi 61, rich 42, requests 5, httpx 1).
- Gemini free tier limit: 16k input tokens per minute for gemma-4-31b. The rig waits on a shared
  limiter (14k/min). Throughput is ~2.4 calls/min, so a 36-task run takes ~8 h.
- Dev set: evals/dev36.txt (dev40 minus four gold failures; all 36 are valid). v1 baseline started 2026-11-07 01:20 UTC.
  It was stopped at 03:26 UTC (the host killed it, low on memory) after 5 finished tasks:
  1 resolved (requests_7315); fastapi_15280 had an empty patch. Not restarted.
- Time estimates from runs before 2026-11-07 03:30 UTC count rate-limiter waits as tool time and
  overstate scorer time (v1-dev36 printed 58.7 h for 129). The rig now logs the queue time ("tq")
  and leaves those waits out. Model-only time for the 8 started v1 tasks ranged 1.3-10.1 min.

- v3 smoke test (2026-11-07 22:45 UTC, Gemini): requests_7315 resolved in 10 tool calls with a
  well-formed edit_file call (v1 needed 11); rich_4076 was cut off when the host stopped all local
  runs for low memory (Ollama's llama-server had reloaded, about 7 GB).

- v3 vs v4 on dev18 (Gemini, 2026-11-08 01:55 UTC): **void**. Docker Desktop was quit from its tray
  menu at 04:53 UTC (its log shows a clean GUI /app/quit), so every later sandbox call failed with
  "CreateFile: The system cannot find the file specified". Only 3 tasks finished cleanly in both arms:
  both solved fastapi_14786 and fastapi_14463, and both lost fastapi_15280 to a Gemini rate-limit
  error. No signal either way. Two runs at once also overran the free-tier token limit (each process
  has its own limiter), so the next comparison runs both arms in one process or one after the other.

## Kaggle GPU (tools/gpu_eval.py)

- Builds a private script kernel that runs the official stack (wheelhouse vLLM 0.19.1, TP=4, the
  getting-started flags) on 4x L4 with the subprocess sandbox. Push with
  `kaggle kernels push -p dist/gpueval-NAME -t <cap s>`, with no `--accelerator` flag. On 2026-11-08 a
  script kernel pushed with `--accelerator NvidiaL4X4` got T4 x2 (the kernel's GPU check stopped it
  after 1 min). The kernel is now a notebook with `machine_shape: NvidiaL4` in its metadata, the
  setup competitors' working 4x L4 kernels used, plus the getting-started image and internet off.
  Push exactly once: every push starts a new session, and the CLI cannot cancel one (deleting
  the kernel does).
- GPU quota (Kaggle API `get_accelerator_quota_statistics`, 2026-11-08 11:40 UTC): 21,600 s per week
  for this account, refreshing 2026-11-14 00:00 UTC; TPU 72,000 s. **4x L4 is charged at 2x** (the
  competition's "Upgraded Accelerators" note; our 65 min E4B run was charged 7,812 s). So this account
  gets **3 h of 4x L4 per week**, and 13,788 s (about 1.9 h of 4x L4) are left this week. The earlier
  note of 14,784 s used came from the week before the 2026-11-07 refresh. An account with a 30 h
  quota would get 15 h of 4x L4.
- **Answered 2026-11-08: the 30 h on the Kaggle page is the real weekly quota.** The API's
  totalTimeAllowed (21,600 s) is not enforced: the v5-e4b repeat ran past it (API timeUsed 23,577 s
  at 14:06 UTC) and completed. So this account has 30 h per week, which buys **15 h of 4x L4**; about
  11.7 h of 4x L4 is left until 2026-11-14.
- **Setup cost on 4x L4:** about 7 min (wheel install 1 min, E4B vLLM start 320 s).
- **E4B A/B, 2026-11-08** (kernel gemma4-gpueval-e4b-ab2): v3-e4b vs v3-e4b-anchor on the same 36
  shuffled valid tasks (seed 7), 6 tasks at a time, about 10 min per 12 tasks per variant.

  | | v3-e4b | v3-e4b-anchor |
  |---|---|---|
  | solved | 3/36 | 4/36 |
  | ended with no successful edit (empty patch) | 8 | 3 |
  | edit_file calls ok / not found / matched several | 44% / 35% / 20% (n=123) | 48% / 29% / 21% (n=126) |
  | identical old_string resent after a failure | 17 of 69 | 21 of 66 |
  | single-line old_strings among "matched several" | 10 of 24 | 13 of 26 |
  | tool calls per task, median | 8 | 12 |

  The anchor rule cut empty patches and "not found" a little; the parts about never resending a
  failed old_string and using a distinctive line were not followed. 3 vs 4 solved is noise.
- **E4B A/B 2, 2026-11-08** (kernel gemma4-gpueval-e4b-ab3, same 36 tasks and order as A/B 1; stopped
  after 3 of 4 planned chunks by the budget check, 60 min, about 7,270 s of quota at 2x):

  | | v3-e4b-anchor | v5-e4b |
  |---|---|---|
  | solved | 3/36 | **5/36** (all of anchor's 3 plus fastapi_9555, fastapi_9753) |
  | ended with no successful edit | 3 | **1** |
  | edit_file ok / not found / matched several | 45% / 32% / 23% (n=146) | **57%** / 35% / **6%** (n=125) |
  | tasks with a "matched several" error | 11 | 3 |
  | seconds per task, median | 173 | 122 |

  No command reached either per-command cap (60 s or 180 s), so v5-e4b's gains come from v4's prompt
  lines or chance; the drop in "matched several" has no obvious cause. **Noise floor:** v3-e4b-anchor
  on the same 36 tasks solved 4 in A/B 1 and 3 here (they disagree on one task), so a 2-task gap at
  this size is suggestive, not proof. Quota after this run (API): 15,082 s used of 21,600 s.
- **E4B LoRA loads and applies on the scorer's vLLM stack** (tools/lora_probe.py, kernel
  gemma4-lora-probe v1-v2, 2026-11-08, about 9 min each). The QAT checkpoint has 258 language-model
  projections (42 layers x 7, minus k_proj/v_proj in the 18 KV-shared layers); the other groups are
  audio_tower, embed_audio, embed_vision and vision_tower. Rank-8 adapters on those 258 (17.4M params,
  35 MB) in both tensor-name layouts (`base_model.model.model.language_model.layers.N...` and
  `base_model.model.language_model.model.layers.N...`) were served by adk_submission's VllmServer with
  the scorer's flags. Adapters with lora_B = 0 gave exactly the base answer; adapters with random
  lora_B changed it, so vLLM really applies the weights in both layouts. The public report that E4B LoRA
  cannot load concerns the vision/audio Gemma4ClippableLinear layers, which we leave out.
- **E4B edits stale text:** of 245 "not found" edit_file calls in the 228 real-stack runs, 91 (37%)
  quote the file as it was before the agent's own earlier edit to it (the quote matches the task
  snapshot but not the current file). The prompt rule "read the spot again before editing near it" is
  not followed.
- **SFT export** (tools/sft_export.py, CPU only): from those runs, 353 successful edit calls, 139 steps
  of resolved runs, and 18 repaired failed edits (old_string re-copied exactly from the replayed file
  state; kept only if the official engine applies it once, it matches the block-edit result, the block
  looks like what the model meant (similarity >= 0.85, line count within 1), and the failure was not
  staleness). Output in runs/sft/ (gitignored, built from competition data).
- **What vLLM actually receives** (tools/capture_request.py, offline: the submission compiled with the
  scorer's tools and LiteLLM patch against a fake local server; 2026-11-08):
  - E4B's earlier thoughts are sent back on every request (adk_submission mirrors them into
    `reasoning`, which vLLM 0.19.1 passes to the chat template). The template shows them for every
    turn after the last user message; the harness's "Please continue" nudges are user messages, so
    after a nudge the earlier thoughts disappear from the prompt.
  - The chat template's content format resolves to "openai" (vLLM's own detection logic run on the E4B
    template), so the system text gets a trailing space; tool results are json.dumps(ensure_ascii=False)
    (traces store them ASCII-escaped); tool descriptions are the raw docstrings, indentation kept
    (the scorer runs Python 3.12).
  - With those, tools/sft_tokenize.py reproduces vLLM's prompt token count exactly on the first request
    of all 192 E4B traces (it was 20 tokens short before the docstring fix).
  - **ADK events compaction is on** (threshold 14,336 tokens, last 5 events kept, as in the
    getting-started config gpu_eval copies): vLLM's per-request counts climb to about 14-15k, then drop
    to about 4.7k as E4B's own summary replaces older events. Rendered without compaction the same runs
    reach 44k. The traces do not keep the summaries, so turns after the first compaction cannot be
    rebuilt; gpu_eval now logs every request and response through a proxy (requests.jsonl.gz).
- **E4B writes edit_file keys in sorted order** (as the template shows its earlier calls): new_string
  before old_string in 602 of 706 edits. First edits of a run: old_string first 99, not found 7%; sorted
  87, not found 15% (weak evidence). Later edits are 515 of 520 sorted and fail 44% (staleness and
  retries mixed in), so order cannot be separated from position there.
- **Exact-context SFT data v1** (tools/sft_export.py + sft_tokenize.py on the 192 traces): 317 target
  turns whose rendered prompt equals vLLM's count (197 successful edits, 115 steps of solved runs, 5
  repairs; 142 later turns dropped for compaction), in 122 sequences, 1.39M tokens, 186k trained tokens,
  longest 18k. 61 of the 129 public tasks appear in it; the other 68 (evals/unseen-v1.txt) are kept for
  A/Bs, so an adapter cannot win by remembering a fix.
- **What predicts a failed E4B edit** (839 edit_file calls, all real-stack traces): right after a failed
  edit, edits work 17% of the time (61% not found) against 74% otherwise; after a "not found" E4B retries
  without reading 244 of 356 times (9% of those work) and re-reads first 112 times (29% work); edits whose
  quoted lines were only partly shown before fail 86%; first edits quoting only lines already shown work
  84%; old_string of 11+ lines fails 59% against 19% for one line (which risks "matched several").
- **Adapter e4b-sft-v2** (kernel gemma4-lora-e4b-sft-v2, 45 min): data v2 = 197 edits taught old_string
  first (each its own sequence), 56 synthetic and 7 natural recovery re-reads, 5 repairs, 115 solved-run
  steps; lr 2e-4, full pass (34 updates). **--replicas 4 works**: 1,250-1,400 tokens/s (3.3x the
  sequential split), peak 18.8 GiB per L4, no OOM. Held-out NLL 0.225 -> 0.116.
- **LoRA A/B 2: v5-e4b vs + e4b-sft-v2** (kernel gemma4-gpueval-e4b-lora-ab2, 41 min, the other 32
  unseen tasks): solved 2 vs 1. The taught behaviours took: old_string first 17% -> 100% of edits,
  "not found" 42% -> 31%, re-reads after a failed edit 9 -> 18 (edits that worked after one 3 -> 8). But
  the failures moved: "matched several" 1% -> 9% (shorter old_strings), missing new_string 9 (one run
  closing old_string with `"` instead of the delimiter and resending it), old == new 4; edit ok 54% ->
  48%, empty patches 2 -> 4. **Not shipped.** The recovery re-read is the one clearly useful change.
- **Only 48 of the 68 unseen tasks are valid** (evals/unseen-valid.txt = unseen-v1 and valid.txt). The
  other 20: 18 whose gold patch fails (one solve in 153 real-stack runs on all such tasks, and that on a
  training task) and the 2 that pass unpatched (fastapi_14851, fastapi_14077), which every arm patches
  and which only count whether the patch broke them. **Re-scored on the valid 48** (trace_stats --tasks):
  LoRA A/B 1 1 vs 1 (25 valid of 36), LoRA A/B 2 1 vs 1 (23 of 32), so both adapters tied on solves and
  base v5-e4b's edge in each was a pass-unpatched task; the sweep 0.2 1/48, 0.7 1/48, 1.0 3/48 (0.2's
  edits ok 42% vs 39% and 36%, empty patches 5 vs 10 and 8). E4B solves 1-3 of these 48 per run, so a
  solve count cannot rank arms and the edit numbers decide. Later A/Bs run on the 48 only (30% less GPU).
- **Temperature sweep** (kernel gemma4-gpueval-e4b-temp-ab1, 2026-11-08, 58 min, all 68 unseen tasks,
  shuffle 11, three arms at once, 36 in flight): temperature 0.2 (v5-e4b) 2/68, 0.7 2/68, 1.0 3/68.
  The solved sets barely overlap (0.2: fastapi_14077, rich_3067; 0.7: fastapi_14851, rich_2725; 1.0:
  fastapi_14458, rich_2725, rich_3067): 5 distinct tasks, so at this rate one run per task is mostly
  luck and a one-task edge is noise. The edit numbers favour 0.2: edits ok 46% vs 41% and 42%, empty
  patches 7 vs 11 and 10, no successful edit 5 vs 10 and 8, tool calls written as text 11 vs 21 and
  15. The sampling run's hint (0.7: no empty patches) did not hold. **Temperature stays 0.2.**
- **Adapter e4b-sft-v4 (round 3)**, kernel gemma4-lora-e4b-sft-v4, started 2026-11-08 22:27 UTC: data v4
  (tools/sft_reweight.py on data v3) = no forced key order, edits of one run sharing one context merged,
  the recovery re-reads written twice; 633 sequences, 6.6M tokens, 374k trained (404 edits, 248
  re-reads, 247 solved-run steps, 5 repairs); lr 2e-4, one pass, --replicas 4, 90 min budget.
  Trained the full pass: 76 updates in 86.5 min, about 1,350 tokens/s, peak 19.5 GiB, held-out NLL
  0.236 -> 0.129.
- **LoRA A/B 3: v5-e4b vs + e4b-sft-v4** (kernel gemma4-gpueval-e4b-lora-ab3, 2026-11-09, 40 min, the 48
  valid unseen tasks, shuffle 13): solved 3 vs 2 (noise). The re-read was learned: after a failed edit
  it re-read 89 times against 27 and retried blind 15 times against 42. But the edit after the re-read
  still failed 70 of 83 times (base 16 of 25), edits ok fell 47% -> 36% (both landed about the same
  number of good edits, 67 and 63; the adapter added about 30 failed tries), other errors 1 -> 11, and
  old_string-first went 14% -> 0%. **Not shipped. Three adapters trained on E4B's own runs, none better:
  teaching a behaviour works, but the re-read does not make the next copy exact.**
- **Why E4B's edits miss** (all 1,011 "not found" edits in our real-stack E4B runs, tools/edit_misses.py,
  each old_string checked against what the run had read of that file): 44% have some lines invented or
  altered; 29% quote text that was in an earlier read but has since been replaced by the run's own edit
  (175 re-send an edit that already succeeded, 93 overlap a replaced block); 14% match no line read;
  9% have every line but not contiguous; 3% are the JSON-escaped form; 1% whitespace. The re-sends are
  not compaction: in 163 of 194 logged cases the earlier "status": "ok" was still in the prompt. 82 of
  1,181 successful edits are re-sent as the very next call (79 of 774 runs), and about half of those
  runs then fail further edits, convinced the first one never applied.
- **What E4B sees**: tool results are JSON strings, so a file read arrives as one line with \n and \"
  escapes. 37% of edit calls come after events compaction (14,336 tokens), where 38% work against 50%
  before it (later, harder turns, so partly confounded). 40% of reads are truncated (150 lines or
  10,000 characters); in 189 the character cap cut the text while end_line still names the full range.
  The read caps are harness limits a submission cannot set (eval_config is read for four fields only).
- **Where E4B loses tasks** (base v5-e4b, 88 runs on the valid 48): it patched every source file the
  gold patch touches in 50 runs, some of them in 11, only other files in 25, none in 2, and solved 4.
  **The main loss is a wrong fix in the right file**, which edit mechanics cannot recover.
- **v7-e4b built** (v5-e4b + one prompt passage, not run yet): when edit_file returns "status": "ok"
  the change is in the file, so never resend it and re-read before another edit there; if read_file
  says is_truncated, read on before quoting the cut lines. Targets the re-sends and stale quotes above.
- **GPU quota (API, 2026-11-09 00:55 UTC): 77,954 s used of 108,000 s**, so about 4.2 h of 4x L4 is
  left until 2026-11-14.
- **Sampling run** (kernel gemma4-gpueval-e4b-sample1, 47 min, the 61 training tasks, two arms at once:
  --parallel-arms works, 24 in flight): v5-e4b 8/61, same at temperature 0.7 9/61. The 0.7 arm ended
  with an empty patch 0 times against 5, had 1 run with no successful edit against 6 and edits ok 56%
  against 50%. Its logs give data v3 (404 edits, 124 recovery re-reads, 247 solved-run steps, 6.5M
  tokens, all exact), not trained yet.
- **LoRA A/B 1: v5-e4b vs v5-e4b + e4b-sft-v1** (kernel gemma4-gpueval-e4b-lora-ab1, 2026-11-08, 54 min,
  36 of the 68 tasks absent from the training data, seed-7 order, 12 in flight, one vLLM serving both):

  | | v5-e4b | + e4b-sft-v1 |
  |---|---|---|
  | solved | 2/36 | 1/36 |
  | edit_file calls | 141 | 126 |
  | ok | 37% | 44% |
  | not found | 50% | 48% |
  | matched several | 8% | 5% |
  | empty patch | 3 | 6 |
  | no successful edit | 1 | 3 |
  | model requests | 553 | 638 |

  **No gain: not shipped.** Edits were a little cleaner, but twice as many runs ended with no patch,
  and solves are at noise level (only these 36 tasks; base solved 5.6% here against 11.9% on the
  earlier 84, so this set is harder). This matches the public kit's NO-GO: imitating the model's own
  good turns sharpens them without fixing what loses tasks. Quota after it: 38,877 s used of 108,000 s.
- **Request logs are exact training data** (tools/sft_from_requests.py on that run's requests.jsonl.gz):
  all 1,193 agent requests map to their run, 404 of them after compaction (the summary replaces the task
  prompt, so they are linked through tool-call ids), giving 125 targets that all pass sft_tokenize's
  prompt-length check, compaction turns included. That run's tasks are the held-out A/B set, so its
  data is not trained on.
- **First E4B LoRA training run, adapter e4b-sft-v1** (tools/lora_train.py, kernel gemma4-lora-train v2,
  2026-11-08, 54 min of 4x L4): QAT checkpoint loaded with the official compressed-tensors path (343
  decompressed layers swapped for plain bf16 Linear, 7.46B params), rank 16, alpha 8, lr 1e-4, 8
  sequences per update, 112 train sequences, 10 held-out (4 tasks). Gate: base NLL on held-out targets
  0.176 (the rendering and weights are right; the data is the model's own output). The 45 min budget
  stopped it at update 12 of 14 (86% of one pass): loss 0.23 -> 0.11, held-out NLL 0.176 -> 0.140.
  Throughput about 400 tokens/s (the layers run in sequence over 4 GPUs, one GPU busy at a time); peak
  memory 14/8/8/7.5 GiB, so replicas with the per-layer embedding table on CPU are the next speed-up.
  Adapters at the end and at half (70 MB each) are in the kernel's output. A lower NLL on held-out
  tasks says the model became surer of its own good turns; only the A/B can say whether it edits better.
- **v5-e4b repeat, 2026-11-08** (kernel gemma4-gpueval-e4b-v5rep, the next 48 tasks of the seed-7
  order, **12 tasks in flight**): 5/48 solved; edit_file ok 55%, not found 40%, matched several 4%
  (n=188); 6 empty patches; no task hit the 8 min cap. Chunks of 12 took 6-10 min, against 10-14 min
  at 6 in flight, so 12 halves the cost per task. KV cache peaked at 6%; requests queued once (2).
  **v5-e4b over all 84 real-stack tasks: 10 solved (11.9%).**
- **v6-e4b-blockedit smoke run, 2026-11-08** (kernel gemma4-gpueval-e4b-v6smoke, first 24 tasks of the
  same seed-7 order, 6 at a time): 2/24 solved vs v5-e4b 3/24 on the same tasks; 16 of 24 never landed
  an edit. **E4B could not drive ADK's run_skill_script schema:** of 95 calls, about 40 put the file to
  edit in file_path (which names the skill's script) and 26 put skill_name and file_path inside args;
  ADK rejects both before the script runs. Only about 24 calls reached the script (11 applied an edit;
  the rest were "matches several places", resent without using the line hint). No call used list-form
  args. Verdict: not submitted; a skill-based tool needs E4B to learn the call shape (a LoRA target).
- **vLLM load on 4x L4 serving E4B** (same run, logged each minute): with 6 tasks in flight the KV
  cache was 1-3% used and no request ever waited; about 16-20k generated and 220-360k prompt tokens
  per minute; prefix-cache hit rate 0.8-0.9. Each chunk ended with 2-4 min of no model traffic while
  the last tasks finished and were graded. So concurrency 12+ is safe for the GPU, and bigger chunks
  or overlapping arms recover the idle tail.
- **Why E4B's edits fail** (same 72 runs, 249 edit_file calls, replayed offline against each task's
  snapshot plus the agent's earlier edits):
  - Files are large: median 786 lines; 324 of 370 reads were of files over the 150-line read window.
  - Of 74 "not found" edits that did not match the last read, 41 start on a real line the model had
    read and then drift, 28 quote code never shown, 5 come from grep output. A third of them were in a
    file never read past line 150. Only 1 is an escaping problem.
  - 9 of the 114 edits the harness accepted left the Python file unable to compile.
  - "Matched several places": 50, of which 23 were a single line.
- **Time per E4B task** (4x L4, 6 tasks in flight): agent loop median 142 s, p90 292 s; sandbox setup
  plus grading adds about 4 s; 2 of 72 hit the 8 min cap. 237 output tokens and 8.2k prompt tokens per
  call (median), about 52 tokens/s per stream. Each chunk waits for its slowest task, so only about 4
  of the 6 slots were busy on average.
- **vLLM 0.19.1 gemma4 parser hang** (its source run offline on test strings): inside a list-typed
  tool argument, a bare token followed by `]` loops forever (`_parse_gemma4_array`, bare-value branch
  never advances). A dropped closing delimiter produces exactly that. None of our six harness tools
  takes a list; `run_skill_script` does (`args` may be a list, `positional_args` is one), so any
  skill-based arm must keep args as an object and be checked for list-form calls.

## 31B on the real stack (2026-11-09)

- **The GPU rig could not grade 31 of the 109 valid tasks until 2026-11-09.** Their tests import
  inline_snapshot or dirty_equals, which the public wheel cache lacks (the scorer's private cache is a
  superset: the public Dockerfile copies "open-source public wheels cache only"). Worse, the subprocess
  sandbox never installs test dependencies from the wheel folder (install_test_dependencies returns
  early for it); its venv inherits the kernel's own Python (system_site_packages). CPU gold sweeps
  (tools/gold_sweep.py, no GPU quota): 73-75/129 gold patches pass as gpu_eval graded before, **105/129**
  with the missing test packages pip-installed into the kernel's Python (gpu_eval does this now, from the
  private dataset panda21105/gemma4-test-wheels, and checks three gold patches first). The 102 tasks the
  fixed rig can grade (gold passes, unpatched fails) are evals/rig-live.txt. Every E4B A/B verdict stands
  (dead tasks hit both arms), but their rates were understated: v5-e4b solves 16/162 = 9.9% of the tasks
  the old rig could grade.
- **31B A/B 1: v5 vs v8** (kernel gemma4-gpueval-31b-ab1, 4x L4, 4+4 in flight, 2 chunks of 16 valid
  tasks, shuffle 21, 73 min): v5 9/32, v8 8/32 (paired: only rich_4075 differs). On the 22 tasks that rig
  could grade: 9/22 (41%) vs 8/22. **v8's prompt changes (Python-patch fallback, no resend of ok edits,
  parallel-implementation rule, max_turns 80) gained nothing.** 31B's edits are reliable (edit_file ok
  88-89%, against about 50% for E4B). The losses: half the runs hit the 8 min cap and 7 per arm never
  edited; the first edit comes at call 12-13 (median). The never-edit runs over-investigate: whole-file
  reads, repro.py written and rerun, repeated greps, git log.
- **The time cap did not match the scorer in that run.** The startup benchmark (short prompts) measured
  31 tok/s per stream at 8 in flight, so no stretch was applied; vLLM's own counters during the eval show
  about 8,000 generated tokens/min over 8 running requests, **17 tok/s per stream** (decode slows with
  10-15k-token contexts). A single stream on the same GPUs ran 41 tok/s; the scorer runs one task at a time
  (public reports 25-39 tok/s). So that run's 8 minutes were worth about 4 on the scorer, and both arms'
  timeouts are inflated. gpu_eval now benchmarks with warmed ~10k-token prompts and takes --time-scale.
- **31B A/B 2: v5 vs v9** (v9 = v5 + Gemma's recommended sampling, temperature 1.0 / top_k 64, and
  max_turns 80; Idris's v19 -> v24 changed only this, 0.18 -> 0.24 in one draw each): kernel
  gemma4-gpueval-31b-ab2, the 102 gradable tasks shuffled (seed 22), 4+4 in flight, time cap x2.0,
  3 chunks of 16 in 115 min (WHEELCHECK 3/3 ok). **v5 18/48 (37.5%), v9 16/48 (33.3%)**; paired, 14
  both, only v5 4 (fastapi_9753, fastapi_14605, rich_3676, rich_3772), only v9 2 (rich_2725,
  rich_3063). **Gemma's sampling gains nothing on 31B.** v9 wrote 8 tool calls as text (v5 1).
  With the stretched cap only 1 run per arm timed out; v5's estimated scorer time is 230 s per task
  (rig time / 2), about 8.2 h for 129 plus setup.
- **v5 31B over both A/Bs: 27 of the 70 gradable runs solved (39%).** Losses in A/B 2 (30 unsolved):
  partial files 9, wrong behaviour 8, wrong files 6, empty patch 5, crashes 2.
- **The 30-call cap is what binds, and 31B ignores the harness's budget warnings.** 22 of v5's 48 runs
  used all 30 calls and only 3 of those were solved (15 of the 26 that stopped earlier). Solved runs
  take 11-30 calls, median 17. The capped unsolved runs spend 21 of about 32 calls on greps and reads
  (solved runs 10.5). From call 20 the harness adds `budget_warning: "Only N tool call(s) remaining
  ... Finalize your edits and call submit_patch soon."` to every tool result (swegemma
  tools/base.py, when 10 or fewer remain; get_status and submit_patch are not counted). 31B reads it
  and keeps searching: fastapi_14099 grepped AsyncExitStack 8 times, and fastapi_14246 read 30 times;
  both made their first edit after the cap, where it was refused with BudgetExceeded (all 5 empty
  patches are capped runs). pytest ran in 0.1 calls per run; checks are python scripts and python -c.
- **v10 = v5 + two budget lines**: the first budget_warning ends investigation (edit now at the most
  likely spot, or finish and submit_patch; no grep, find, ls or re-read after it), and never repeat a
  search, batching several in one run_command. 31B A/B 3: v5 vs v10 (kernel gemma4-gpueval-31b-ab3)
  on the 54 gradable tasks A/B 2 did not use (evals/rig-live-rest.txt, shuffle 23), same settings,
  3 chunks of 16 in 126 min. **v10 21/48 (43.8%), v5 18/48 (37.5%)**; paired, only v10 5
  (fastapi_14419, fastapi_14430, fastapi_15589, fastapi_9425, rich_4075), only v5 2 (fastapi_12942,
  fastapi_14791): the right direction, not significant (sign test p = 0.23). The mechanism shows:
  runs with no successful edit 12 -> 7, empty patches 6 -> 4, runs at the 30-call cap 27 -> 19; after
  the first budget_warning v10 searched 53 times and read 88 (v5 94 and 118). Side effect: v10 calls
  submit_patch over and over after the warning (120 vs 61 calls; free in tool calls, one run hit
  max_turns 100). Scorer-time estimate (rig / 2) 261 s per task for v10, 265 for v5: about 9.3-9.5 h
  for 129 plus setup on this harder chunk set (v5 timed out 5 times here, once in A/B 2).
- **v5 31B on the 96 distinct gradable tasks of A/Bs 2 and 3: 36 solved (37.5%).**
- **Where v10 loses (A/B 3 traces, 2026-11-10).** Of 27 failures: wrong files 11, partial files 6,
  wrong behaviour 6, empty patch 4. It is not search: in 23 of the 27 the agent read a gold source file
  (v5: 25 of 30, and 27 of 30 in A/B 2); only 3 never saw one. The failures are slow diagnoses: 15 of
  27 ended at the 30-call cap (solved runs 4 of 21), first edit at call 21 median against 14 for solved
  runs, and solved runs' first edits reach call 24-25, so more calls could convert some. 8 of the 27
  failing patches carry a repro script (3 of them nothing else), which v11 targets. Two of the six wrong
  behaviours are not winnable by prompt: fastapi_14479's statement quotes an error message the
  maintainers then reworded; fastapi_14791 added one field to "required" the PR did not ask for.
- **v12 built** (v10 with max_tool_calls 36, same 8 min; prompt numbers moved to 36 / first edit by 12
  / submit by 30 / budget_warning from call 26). **Not a submission candidate until the scorer's time
  headroom is known:** v3 (30 calls, 8 min) was still pending 10.8 h after submission and v10 12 h
  after; Kaggle reports no run time, and the whole run errors past 12 h. Rig estimate for 36 calls:
  roughly +20-40 s per task (the 40% of runs at the cap spend ~10 s per extra call), +0.7-1.4 h.
- **Repro scripts go with failure.** 31B never used write_file for library code in 106 calls (all
  scratch: repro.py, reproduce_issue.py, test_*.py). Runs that leave a repro file in the patch solved
  7 of 37 against 44 of 123 without (all four arms of A/Bs 1-2); in 3 v5 runs the repro file was the
  whole patch. Likely partly confounded (the model writes repros when it cannot find the bug), but they
  cost about 4 calls per run. v11 = v10 without write_file, checks by one python -c (built, not run).
- **Quota: the API counter is not reliable.** get_accelerator_quota_statistics read 77,954 s used on
  the morning of 2026-11-09, 14,196 s after A/B 2 and 29,399 s after A/B 3 (refresh still
  2026-11-14), but the next push was refused: "Maximum weekly GPU quota of 30.00 hours reached". No
  GPU runs until 2026-11-14 00:00 UTC. A/B 4 (v10 vs v11 on A/B 2's 48 tasks, evals/rig-live-ab2.txt,
  where v5's results already exist) is built as dist/gpueval-31b-ab4 for then.
- **v10 scored 0.17 (10/58), 2026-11-10: the rig-to-LB rule fails for 31B.** Predicted 0.35, drawn
  0.17, below v3's 0.20; the field's 31B lineages repeat at 9-10/58, so v10 is an ordinary draw for the
  field and the rig overstates 31B about 2x (E4B, whose run takes about 75 min, matched). Two
  explanation, checked on the forum 2026-11-10: **the hidden tasks come from other repositories** (staff,
  747248, see Facts). The rig measures fastapi and rich, which 31B likely knows well, so its rate does
  not carry to unseen repos; others report the same gap (about 30% locally on the 129, about 0.2 on the
  board, 752848). **Time is ruled out:** queue time is excluded from the 12 h (staff, 747519/748443),
  so the 12 h between submission and score means nothing, and a run that passes 12 h fails outright with
  Notebook Timeout and no partial score (Nir Aberman, 752017). v10 scored, so it finished; at a decode
  speed that fits 129 tasks in 12 h (25+ tok/s) the replay keeps all 21 of v10's solves. The rest is
  noise: identical bundles have drawn up to 6 tasks apart, so v10's 10/58 and v3's 12/58 are not
  distinguishable.
- **v13 built and pushed** (panda21105/gemma4-agent-v13 v1, CPU kernel): v10 with max_time_minutes 5.
  Worst case 129 x (300 s + overhead) is about 11.5 h, so it cannot run past 12 h. Replay at 34 tok/s:
  20/48 solves and 8.9 h (v10 21/48, 10.1 h); at 15 tok/s: 11/48 but 11.0 h, where v10 would need 15.7 h.
  It was meant to test the time explanation, which the forum has since ruled out: **not recommended**.
- **Rig to leaderboard (superseded 2026-11-10: the hidden repos differ, so this rule does not hold for
  31B).** The 129 public tasks are training tasks; this rule assumed a hidden 129 from the same 4 repos. Counting the rig's ungradable tasks as failures and dividing by 129 matched E4B
  (v5-e4b: about 9.9% x 70/129 = 5.4% predicted, 3/58 = 5.2% drawn). The same rule gives v5 31B
  37.5% x 102/129 = 0.30 and v10 43.8% x 102/129 = 0.35, before regression to the mean (one 48-task
  sample each); a single draw has an SD of about 0.06. v3's 0.20 sits low against it, so treat it
  as a hypothesis the next draw tests.

## Research sweep, 2026-11-10 (17 agents: all 324 forum threads, harness source, public notebooks, our traces)

Raw results: scratchpad wfA_result.json / wfB_result.json (session dd17285a); every claim below was re-checked
against its source by a second agent.

**The hidden set (staff / host statements, forum 744951, 744258, 748428, 743817, 745998, 742882):**
- About 120 tasks, about 60 public (58 exactly) and 60 private, all run in one 12 h run per submission.
- Drawn from **private repositories not publicly available**; none of fastapi / rich / requests / httpx.
  "A variety of repos of varying sizes and domains; some repos have more tasks than others." The harness
  source says 13 repositories in all (4 public, so about 9 private).
- Tests fail before and pass after the gold patch; statements were reviewed and edited far more than the
  training ones; tasks were kept only if a strong commercial model with a simple config solved them or
  missed by one assertion. No hidden task touches an `async def`.
- Same sandbox, different wheels; the package under test is importable in place; the agent can run pytest.
- Inference from the harness source (not staff): the private repos look Google-internal (g3doc / google3
  pruned from the workspace tree, a `cl` field, `fake_gfile`, `*_test.py` with `*Test` classes, protobuf
  compiler, telnetlib shim, "synthetic hardware"). The harness task prompt tells the agent to
  "identify all requested script paths, CLI subcommands, or Python modules", so some tasks add new files.

**The field:**
- No thread describes a method that scores above 0.24, and the #1 team (0.29, 18 submissions) has said
  nothing about its method. The 0.22-0.24 band is mostly the public "Budget-Fit" single-agent recipe
  redrawn: byte-identical bundles have scored 7 to 13 of 58 (and 0.00 / 0.01 collapses happen); a bundle
  claimed at 0.24 re-scored 0.17. Its completed draws average about 10 of 58. Our 0.13 / 0.20 / 0.17 are
  ordinary draws of the same distribution.
- Measured nulls or negatives, on the scorer or in paired local runs: LoRA / SFT (several teams, plus
  15-29% slower serving), sequential pipelines with skills (0.03-0.08), prompt content, sampling,
  thinking-budget size, more time per task inside the feasible range, early-edit rules, edit-tool
  repairs. Thinking on beats thinking off. Local rates are about 2-3x the board for every team that
  reports both.
- The private score is the better of the two selected submissions, each from its own original run.
- Exceeding 12 h fails the whole run with no score. Plain 8 min / 28 call bundles finish in 8.9-11.9 h;
  8 min with 32+ calls, with a LoRA or with a pipeline has overrun.

**What 0.35 needs.** The board shows 0.35+ only at 21 of 58. Plain-binomial upper bounds for "at least one
of the 22 remaining daily draws reaches 21": true rate 0.17: 1%; 0.20: 7%; 0.25: 57%; 0.28: 92% (real
rerun noise is narrower, so these are optimistic). So 0.35 needs a true hidden-set rate of 0.25-0.28,
which nobody has shown, and every remaining slot.

**Harness mechanics that will transfer to unseen repos (source-checked, measured on our 192 31B runs):**
- **Events compaction.** At 14,336 prompt tokens (README value; the scorer's value is not confirmed) ADK
  replaces everything except the last 5 events by a summary written from text and thought parts only:
  file contents, command output and diffs are dropped, and **the task prompt itself is replaced by the
  summary** (0 of 430 post-compaction requests in our request log still hold it). It hit 158 of 192
  runs (82%), first at about LLM call 18. Runs with no compaction solved 29 of 34; runs whose first edit
  came after the first compaction solved 9 of 60; edit "not found" errors rise from 5% to 17% after it.
  Each compaction is an extra unbudgeted LLM call of about 45 rig-seconds. Confounded with difficulty
  and with the call cap (every run that used all 30 calls also compacted), so it needs a paired A/B.
- **The 30-call cap is ours and it binds; time does not.** 86 of 192 runs reach the cap and solve 17%
  against 55% below it; 22 runs had their first edit refused past the budget. The harness default is 100
  calls; only the 12 h run is fixed.
- **Patch size decides the rig rate.** Gold of 12 changed lines or fewer: 64 of 98 solved; larger: 9 of
  94; over 100 lines: 0 of 24. Tasks whose gold creates a new file: 0 of 4 per arm.
- A session ends at the first text-only reply after any submit_patch; after a submit, later edits are
  not graded unless submitted again; with no submit the working tree is graded, even after a timeout.
- `{problem_description}` (always set) and `{hints}` (only when non-empty) are session state and are
  interpolated into the instruction; a missing key without `?` raises KeyError on every task.
- read_file returns no line numbers (150 lines / 10,000 chars); run_command keeps the first 5,000
  chars of each stream and repeats output on a non-zero exit.

**Retracted:** "repro scripts go with failure" (runs using a script workflow 4-7 times solved 40 of 69
against 10 of 64 with none; v11, which removes write_file, would also hurt new-file tasks: do not use
it); the rig-to-board rule (its E4B match was coincidence); "it is not search" holds only where the
workspace layout in the prompt already lists the gold file (89 of 94 rig tasks).

**Candidates built 2026-11-10:** v14 = v10 + the issue text kept in the system prompt through
`{problem_description?}` + a re-read-before-edit rule for after a summary. v15 = v14 with
`include_thoughts: false` (thinking stays on; earlier thoughts are not replayed, about a third of context
growth). Both checked offline (statement with braces renders verbatim; a missing key renders empty).
**A/B 4** (v14 vs v15, the 48 tasks of A/B 3, where v10 drew 21 and v5 18) runs on the teammate's quota:
kernel maazk10/gemma4-gpueval-31b-ab4, pushed 14:04 UTC.

**A/B 4 result (127.5 min, about 4.3 h of the teammate's quota):** on the 48 tasks of A/B 3 (same order):

| arm | solved | paired |
|---|---|---|
| v14 | 22 | vs v10: 5 only v14, 4 only v10; vs v5: 6 / 2 |
| v10 (A/B 3) | 21 | vs v5: 5 / 2 |
| v5 (A/B 3) | 18 | |
| v15 | 17 | vs v14: 1 only v15, 6 only v14 |

Union of the four arms 26, solved by all four 12. v14 is level with v10 (one task, noise); v15 is worse:
dropping replayed thoughts halved compaction (19 of 48 runs compacted against 37 for v14) but its runs
without compaction solved only 14 of 29 (v14: 10 of 11). So the replayed reasoning is worth more than the
context it costs, and compaction is a marker of hard runs more than a cause. Scorer-time estimate: v14 260 s
per task (9.3 h for 129 plus setup), the same as v10. v14's change (issue text kept through compaction)
should matter more where statements are long and compaction strips the task prompt; that is untested on
the rig's short PR texts.

**Out-of-distribution proxy set, 2026-11-10.** tools/ood_mine.py mined 482 candidates from 22 public
Google-exported repositories (commits since 2025-02 that change source and add a test); tools/ood_build.py
validated 198 of them on a Kaggle CPU kernel in the rig's own environment (dependencies pinned to it,
competition-format snapshots without the fix commit, harness grading: gold passes twice, unpatched fails).
86 valid tasks from 10 repos (evals/ood-v1.txt; mobly 14, concordia 13, capirca 13, pyglove 12,
weatherbenchX 10, treescope 9, langextract 7, fiddle 5, etils 2, ml_collections 1). Lost: PerfKitBenchmarker,
langfun, openhtf, xarray-beam, vizier, abseil-py (test dependencies or flag parsing). Gold size mix: 32 of
86 at 12 lines or fewer (the fastapi/rich rig: 51%). Rebuilt identically under maazk10 (86 of 86).

**Calibration (kernel maazk10/gemma4-gpueval-ood-cal1, v14 alone, 8 in flight, 108 min, about 4 h of the
teammate's quota): v14 solved 42 of 86 (49%).** That is about 2.5-3x its expected board rate, the same gap
every team reports, so this proxy does not reproduce the board's level either. By gold size: 12 lines or
fewer 23 of 32 (72%), 13-60 lines 19 of 45 (42%), over 60 lines 0 of 9. By how much of the fix's new
identifiers the statement already names: 30% or more 20 of 30, 10-30% 13 of 32, under 10% 9 of 24.
Per repo: concordia 11/13, capirca 7/13, mobly 6/14, weatherbenchX 5/10, treescope 5/9, langextract 4/7,
fiddle 2/5, pyglove 1/12. Failures: wrong behaviour 22, crashes 14, empty patch 7, breaks import 1; only one
session timeout; scorer-time estimate 238 s per task.
Reading: unfamiliar code alone does not explain the board; task difficulty (larger changes, curated
statements that do not spell out the fix) does most of it. The proxy's hard slice (gold over 12 lines, or
statements naming under 10% of the fix's identifiers) is the closest analogue of the hidden set; report
future A/Bs on it as well as overall. Whether proxy gains rank like board gains is still unknown.

**v16 on the proxy's hard slice, 2026-11-15** (kernel panda21105/gemma4-gpueval-ood-v16: v16 alone, the
same 60-task order and settings as the calibration, 65 min of runs, about 2.2 h of our quota). The run
stopped before its third chunk to stay inside the time cap, so 48 of 60 tasks ran, and 14 of those were
void: the task build's added_packages.txt pins nasbench==1.0, which has no wheel, and pip -r installs all
or nothing, so ply, reactivex and libcst were missing (capirca 7, concordia 4, fiddle 3; each failed at
test collection). **On the 34 clean tasks: v16 14, v14 14** (1 solved only by v16, 1 only by v14). The
failure mix barely moves: empty patch 1 vs 3, partial files 6 vs 6, crashes 6 vs 4, wrong behaviour 6 vs
7. Reading: v16's lines (read the sibling test file, copy the sibling's pattern, make every listed change)
change nothing measurable, so v16 is dropped. tools/gpu_eval.py now installs only the pins that have a
wheel, logs the rest, and stops the run if that install fails. Board on 2026-11-15: #1 0.29, then a
cluster at 0.24 (14/58).

**Where v14 loses on the proxy (calibration run, 86 tasks), split by the 30-call cap.** 32 runs reached
the cap and solved 14; 54 stopped earlier and solved 28. Empty patch 7 of 7 at the cap, partial files 4 of
8, wrong behaviour 2 of 16 (14 stopped with calls left). The 14 early wrong-behaviour runs are mostly near
misses on one detail the tests check: an error message's wording, timeout=10 against 5, a leading space in
a command, -T 1 against -T "1", "Recursive" against "recursive", a repr with = against >=. None of those
details is in the proxy statement (raw commit messages of 60-400 characters). The hidden statements were
edited to be complete (staff), so this class is mostly a proxy artifact, and the proxy cannot rank prompt
changes aimed at precision. A higher call cap is not an option: 32+ calls at 8 min have overrun the 12 h
run on the board (forum).

## Looking for a bigger change, 2026-11-15

**Repeat noise is small** (forum 753524): one team's same-config repeats scored 0.17 / 0.17 and 0.18 /
0.18; from 200+ runs of one config they measure about 1 task SD per 7-task rep, about 2 tasks on a 58-task
draw. So the board's top (0.29, then 0.24) is consistent with everyone at a true 0.17-0.22 plus selection,
and repeat draws of one bundle cannot reach 0.35: that needs a true rate near 0.33. The same team: a
154-run replay of a call-cap raise was null (net -1), and 35 of 38 multi-file practice tasks were never
solved by any model or config.

**Best-of-N has a low ceiling.** On the 48 rig tasks of A/B 3/4 (v5 18, v10 21, v14 22, v15 17), an oracle
that picks the better of two arms gets 23.2 on average, of four 26. A real selector gets less, and
within the 12 h budget the attempts would also be weaker. Not pursued.

**The gap is change size.** Rig tasks by gold size (4 arms): 12 lines or fewer 16.8 of 28 single-file
tasks per arm (60%); everything larger 2.7 of 20 (13%). The practice set is 66 small, 28 mid (13-40), 25
large (41-200), 10 huge. If the hidden set had the rig's per-size rates, the board's 0.19 would mean only
about 20% small tasks there. v14 on mid tasks (rig + proxy, 42 runs): 18 solved, failures mostly wrong
behaviour; on large tasks (30 runs): 3 solved, 29.4 calls used on average, first edit at call 18.7, 25
lines written against a gold of hundreds; failures mostly partial files and empty patches at the cap.
The trajectories show repeated searches and re-reads after history summaries. evals/rig-midlarge.txt
holds the 43 gradable practice tasks of 13-200 lines for A/Bs on this class.

**Explore sub-agents (v17).** The scorer runs one task at a time, so vLLM serves one stream (about 41 tok/s
against about 136 tok/s aggregate at 8 streams). ADK 1.36 runs the function calls of one model response
concurrently (asyncio tasks; sync tools in a thread pool behind the harness's tool lock), and an AgentTool
runs its agent in its own session with no history compaction, so the ParallelAgent compaction crash (ADK
issue 7324, not backported to 1.x) cannot occur there. v17 = v14 + an explore AgentTool (run_command and
read_file), first response to hold three explore calls, cap 40. Smoke run (panda21105/gemma4-gpueval-v17smoke,
8 rig tasks, 4 in flight, about 1.2 h of quota): 3 of 8 solved (v14 1 of 8 on the same tasks), but the
mechanism failed. Gemma never put two calls in one response (0 of 3,815 v14 steps did either), one
explore ran up to 37 tool calls despite a limit of 6 in its prompt and used the root's budget, and the
root still searched on its own: first edit at call 30-42 in five of eight runs. The explore answers do
not appear in the trace JSON (only in the session log). No callback registry is passed to the compiler
on the scorer, so nothing can cap one agent's calls.
**v18: three fixed explorers in a ParallelAgent inside one explore AgentTool**, each saving its report
through output_key into session state, which AgentTool forwards to the root, so the reports render in the
root's system prompt and survive compaction. A local run with a scripted fake model confirmed the
mechanics (branches concurrent, tool calls serialised, reports in the root prompt). Smoke run
(panda21105/gemma4-gpueval-v18smoke, same 8 tasks, about 1 h of quota): 2 of 8. The explorers ignored their
5-call limit (7-23 calls each), used the whole 40-call budget in 7 of 8 runs, and the explore phase took
160-350 s. **Sub-agents with tools are not usable here: Gemma does not keep a call limit and nothing in
the harness enforces one.** Next: v19, a repo-search skill whose locate.py does one capped search per
call (definitions with code, source uses, tests that mention each term).

**v19 = v14 + a repo-search skill** (skills/repo-search/scripts/locate.py, run through run_skill_script
in the sandbox, one counted tool call, read-only, output capped at 9,000 characters): for up to six
names, messages or paths it prints each definition with its code, the library lines that use it and the
tests that mention it. Smoke run (maazk10/gemma4-gpueval-v19smoke, same 8 tasks, about 1 h of the
teammate's quota): 3 of 8, 23.8 tool calls per run against v14's 27.9 on the same tasks; the skill ran
correctly in the sandbox, but Gemma used it 0-3 times per run and still made 8-18 run_command calls,
read files in small overlapping windows and looped on repro scripts. The submission notebook
panda21105/gemma4-agent-v19 v1 is built and its output matches the local bundle byte for byte.
**v20** = v19 + locate v2 (for a parameter or attribute it shows the enclosing function; each use is
tagged with its function; docs/examples/scripts hits listed apart; a repeated term answers "already
shown", logged in .git so concurrent rig tasks do not share it) + "read 100-150 lines in one call, never
the same lines twice". Not run yet.
Dropped: a regression-check skill. Of 82 unresolved v14/v10 runs with failing tests, only 3 failed
purely on pre-existing tests the gold test patch does not touch (13 mixed, 66 only on the patch's tests).

**A/B 5 (launched 2026-11-16 04:31 UTC, A/B 4 settings: arms side by side, 4 tasks each, chunks of 16,
time-scale 2.0):** maazk10/gemma4-gpueval-ab5ml runs v14 and v19 on the 43 mid/large tasks
(evals/rig-midlarge.txt, shuffle 5); panda21105/gemma4-gpueval-ab5rig runs v19 and v16 on A/B 3's 48
tasks in order, paired with A/B 4's v14 22/48. About 5 h and 4.4 h of quota.

**A/B 5 results.** Both kernels stopped after 2 of 3 chunks (the chunk start cutoff of 120 min was too
tight), so 32 tasks each. Quota: about 3.5 h of the teammate's (96 min) and 3.3 h of ours (91 min).

| set (32 tasks) | v19 | v14 | v16 | paired v19 vs v14 |
|---|---|---|---|---|
| mid/large (evals/rig-midlarge.txt, shuffle 5) | 7 | 2 | - | 6 only v19, 1 only v14 (two-sided sign test p = 0.13) |
| A/B 3 rig, first 32 in order | 16 | 15 (A/B 4) | 15 | 2 / 1 (v10 in A/B 3: 16) |

v19's six extra mid/large solves include gold patches of 71 and 127 lines (fastapi_14459, rich_3180).
Time is unchanged: mid/large mean 25.8 calls and 583 s per run for v19 against 26.1 and 605 s for v14;
rig 24.7 calls, 568 s (v14 in A/B 4: 24.4, 540 s). On the 11 mid/large tasks that A/B 4 also ran, v14
solved 1 then and 0 now, v19 2. First change that moves the mid/large class without costing small tasks.
Caveat: v19 called the skill in only 17 of its 32 mid/large runs (always as the first call when it did),
and 4 of its 7 solves never called it (with the skill 3 of 17, without 4 of 15). So the gain is not
clearly the skill's; it may be the reworded step 2 or noise around v14's low 2/32. A/B 6 gives v19 a second
draw on the same tasks. v21 = v20 with locate made the mandatory first call.

**A/B 6 (maazk10/gemma4-gpueval-ab6ml, v19 vs v20) and A/B 7 (panda21105/gemma4-gpueval-ab7ml, v14 vs v21),**
same settings and the same mid/large order; both again stopped after 2 of 3 chunks (gpu_eval needs about
1.25x the longest chunk left: use --budget-min 170 for three chunks). About 3.3 h of quota each. On the
same 32 tasks, six draws:

| draw | solved | calls | rig s/run |
|---|---|---|---|
| v14 (A/B 5) | 2 | 26.1 | 605 |
| v14 (A/B 7) | 4 | 26.8 | 616 |
| v19 (A/B 5) | 7 | 25.8 | 583 |
| v19 (A/B 6) | 6 | 26.6 | 593 |
| v20 (A/B 6) | 5 | 27.2 | 588 |
| v21 (A/B 7) | 7 | 26.8 | 597 |

**The skill family averages 6.25 of 32 per draw against v14's 3.0** (union of draws: 9 vs 5).
fastapi_14459, fastapi_14485 and fastapi_14605 were solved by 2-3 of the four skill draws and by neither
v14 draw; the reverse happens only for rich_3676 (one v14 draw). The gain replicates and costs no calls
or time. Inside the family v19, v20 and v21 are level (v21 makes its first edit earliest, at call 12.4
against 15.6 for v19). Failure mix of the family: wrong behaviour and partial or wrong files, about half
at the call cap; read_file still about 10 calls per run and run_command 11-12.

**Four parallel runs, 2026-11-16 21:10-23:52 UTC (about 3.3-4.8 h of quota each; all 3 chunks ran):**

| run | result | reference |
|---|---|---|
| ood-v21 (maazk10): v21 on the 60 proxy hard tasks, cal1 settings | 23/60 (4 only v21, 4 only v14) | v14 23/60 |
| ab9ml (maazk10): v3 vs v23 on all 43 mid/large | v3 7, v23 2 | first 32: v3 4, v23 2 |
| ab8rig (ours): v20 vs v21 on A/B 3's 48 | v20 17, v21 19 (small 16 and 18 of 30) | v14 22 (small 20), v10 21; v21 vs v14 1 / 4 |
| ab10ml (ours): v21 vs v22 on all 43 mid/large | v21 9, v22 6 | first 32: v21 8, v22 5 |

Mid/large, first 32 tasks, all draws: v14 2 / 4, v3 4, v19 7 / 6, v20 5, v21 7 / 8, v22 5, v23 2.
**Reading: the skill family's mid/large gain is real on fastapi/rich but does not carry over.** On the
Google-repo proxy v21 ties v14 in every size band (0-12 lines 3 vs 4, 13-40 18 vs 17, over 40 2 vs 2)
and runs about 18% longer per task (582 s vs 491 s); on the small-heavy rig it is 2-3 tasks under v14's
single draw. On v3's base the skill hurts (v23 2 vs v3 4 on the first 32). The notes echo agent (v22)
adds nothing. So no version so far shifts the band on all three sets; the board's v3 12 / v10 10 / v14 9
are within one band. Best measured candidates stay v14, v19-v21 and v3, level within noise.

## Where things stand, 2026-11-24

**v3 on the proxy's hard slice** (maazk10/gemma4-gpueval-ood-v3, same 60 tasks and settings as v14 and v21,
79 min, about 2.6 h of the teammate's quota): **19/60**, against v14 23 and v21 23. Paired against v14: 3 only
v3, 7 only v14 (sign test p = 0.34); against v21: 2 / 6. The v3 redraw scored 0.17 on the board. So the
board favours v3 (12 and 10 against 9 and 9 for v14 and v19) and both proxies favour v14, each by about one
standard error: no measured difference between any of our 31B configs.

**Forum, 2026-11-15 to 11-24 (staff posts unless marked):**
- The 0.29 was a metric exploit. The metric was patched and the involved submissions rescored (Ryan Holbrook,
  760126, 11-18); the team is off the board. **Top of the board is now 0.24 (14/58), held by 17 of 6,646
  teams**; 141 at 0.22, 652 at 0.20 (ours, rank 532), 1,301 at 0.18, 1,206 at 0.17. Ties break to the earlier
  submission.
- Run-to-run noise (participants): a public audit of 141 scored versions puts the pooled SD at about 1.6 tasks;
  one byte-identical bundle drew 0.24, 0.17 and a no-score; the most-run public config averages 10/58. A team
  that published 10 configs with per-task local records drew its only 0.24 with a config below its own
  median (coltondowning notebook). The 0.24 block's median submission count is about double the 0.17 block's.
- A faulty scorer GPU (since 2026-10-12) made about 125 submissions finish COMPLETE with 0.00 and
  total_bytes 3,230; they are being rerun (761004, 11-24). Our seven submissions report 84-119 KB, so none
  was hit.
- Queue: about 8-9 h waiting plus 2-2.5 h scoring on 11-19; participants report 26-32 h end to end by
  11-23, and a pending submission blocks the next one. Whether a submission still pending at the deadline
  counts is unanswered. Competition metadata: maxPendingSubmissionsPerTeam 1; kernelsPublishingDisabledDeadline,
  teamMergerExplicitDeadline and prohibitNewEntrantsExplicitDeadline are all 2026-11-25 23:59 UTC.
- vLLM 0.19.1's gemma4 tool parser can loop forever when an argument holds a bracketed list element
  (`ids:[test_x[1]]`), stalling the server for every later task (participants, 760830). Our tools take
  strings only; run_skill_script's args list is the one list argument we have used (v19-v23).
- run_skill_script writes its code to `.adk_exec_*.py` inside /workspace while it runs (760886); locate.py
  uses git grep, which skips untracked files.

**Broken files at the end of a run.** 19 of 1,154 31B runs on the GPU rig (1.6%) end with a SyntaxError or
IndentationError in the graded file (v3 4 of 60 on the proxy, v21 4, v14 0 of 86). In 14 of the 19 the
breaking edit was the last counted call, at the call cap, so no check could follow; 6 of the 14 tasks were
solved by another arm. Worth under one task per board draw; no free tool can check syntax (get_status reports
the budget only, submit_patch only takes the diff).

**Where the proxy runs lose, by call bucket** (v14, v21, v3, v16 on the proxy; 266 runs). Runs that reach the
30-call cap without testing after their last edit: 64 runs, 14% solved (rig arms: 56 runs, 7%); at the cap but
tested after the last edit 58%; stopped early and tested 51%, untested 40%. The capped failures are lost in
exploration, not in editing: 10.6 searches and 15.2 reads out of 31.6 counted calls, against 5.0 and 7.9 for
solved runs, with 3.5 edits in both. The trajectories re-read the same files after each history summary (fiddle:
two files read four times each), and in 65 of 388 runs (17%) the agent tried to edit only after the cap, when
the edit was refused; 29 of those never landed an edit.
**Why: compaction.** The scorer's App sets events compaction at 14,336 prompt tokens with the last 5 events kept
(harness README 7.2; not changeable from a bundle). The first request is about 3.4k tokens and each 150-line
read adds 1.5-2k, so compaction comes after about six reads (1.2-1.7 compactions per proxy run), file contents
are dropped from the summary, and the agent reads again. Re-reads that overlap an earlier read by half or more:
2.7-3.4 per run. Field data rules out the obvious alternative: muhammedidris28's public run records (10 configs
with board draws) show 40-call configs at 0.15-0.17 against 0.24 for their 28-call config, and two 40-call
configs overran 12 h.

**v24: the agent inside an AgentTool, which has no compaction.** AgentTool (ADK 1.36.1) runs its agent with a
plain Runner and InMemorySessionService, so the App's compaction config does not reach it; it inherits the
harness plugins (retries, tool-error handling) and copies session state, so {problem_description?} and
{hints?} render in its instruction; its tool calls count against the same 30-call budget and the 8-minute cap
covers it. The root (thinking off, which the bridge maps to enable_thinking false) calls solver once, then
submit_patch; it calls solver again only if the patch is empty. The solver is v14's prompt without the
summary rules, plus a first command that lists the source directories, since the harness's workspace tree goes
to the root only. vLLM needs prompt + max_output_tokens <= 32,768, so the solver's output cap is 4,096 (prompt
room about 28.6k). Replaying v14's proxy traces without compaction, 25-33% of runs would pass 28.6k, around
call 25-28, mostly after their edits; an overflow becomes an error result for the root (ToolErrorPlugin), which
then submits the working tree. Offline check with a scripted model under the harness's compaction config
(threshold lowered to 2,000): the solver's history grew to 19 contents with no summary, the issue text was in its
instruction, and both submit_patch calls ran. Running 2026-11-24 20:25 UTC: maazk10/gemma4-gpueval-ood-v24 (the
60 proxy hard tasks, cal1 settings) and panda21105/gemma4-gpueval-rig-v24 (A/B 3's 48 tasks in order). The
submission notebook panda21105/gemma4-agent-v24 v1 is built and matches the bundle byte for byte.

**v24 results (2026-11-24, all three runs complete): no-compaction does not raise the solve rate.**

| set | v24 | references on the same tasks |
|---|---|---|
| proxy hard slice (60) | 23 | v14 23, v21 23, v3 19; paired vs v14 3 / 3 |
| A/B 3 rig (48) | 20 | v14 22, v10 21, v21 19; paired vs v14 3 / 5 |
| mid/large (43, shuffle 5) | 6 | v21 9, v3 7, v22 6; paired vs v21 2 / 5 |

The mechanism worked as designed: re-reads fell from 2.65 to 2.15 per run on the proxy and from 2.62 to 1.17 on
the rig, and runs got 8-12% shorter (proxy 452 s against 491, rig 460 against 521). Solves did not move. The
solver hit the 32k context in 11 of 60 proxy runs, 2 rig and 2 mid/large, always near the call cap; the root
then called the solver again in a fresh context, which found the earlier patch in the tree and spent its
remaining calls confused. Only one of those 15 runs cost a solve (langextract_474e728b, which v14 solves); the
rest are tasks the references also fail, so a fixed overflow would put v24 at about 24/60. **Compaction
amnesia is not what limits the solve rate.**

**The proxy is decided by the task, not the config.** Over the four arms on the hard slice (v14, v21, v3, v24),
32 of 60 tasks were never solved, 16 were solved by all four and only 12 split. Reading never-solved tasks
against their gold patches: some are unwinnable from the statement (mobly_79dc57ca's test pins an exact
`date -Is` command and `-T "1"` quoting; concordia_f219cf15's statement says the filter "returns True for
events it wants filtered" and the tests keep them), but others failed on a check the agent never ran:
weatherbenchx_8f9bbb77 changed only a docstring (a timedelta coordinate still raised AttributeError), and
treescope_8a48e5a7 rendered `Array((7,) ...)` where the test compares with JAX's own `repr` showing (1001,).
Running code after the last edit goes with solving: on the proxy 62% of such runs solve against 28% for runs
that never execute anything; within the same task (tasks with both kinds of run, across all arms) verified
runs solve 35% vs 26% on the proxy, 49% vs 34% on the rig and 16% vs 9% on mid/large. Part of that is
selection (verified runs make their first edit 3-4 calls earlier), so the size of a causal effect is unknown.

**v25 = v14 + a required behaviour check.** Step 5 now says: after the edit, one run_command on a python3 -c
snippet that drives the changed code through the issue's scenario with the issue's names and values and prints
the result; when the issue says the result should match something existing (another function, a library's
repr, a documented format), print both and compare; a docstring or comment change alone never resolves an
issue; fix and check once more if it differs; pytest -x -q on the module's test file when there is no runnable
scenario. The budget line asks for the check by call 20, and after budget_warning an edited run checks once
before submit_patch. Nothing else changed. Submission notebook panda21105/gemma4-agent-v25 v1 pushed
2026-11-25 05:57 UTC (before the 11-25 23:59 kernel-publishing cutoff). Running 05:58 UTC with v24's settings:
maazk10/gemma4-gpueval-ood-v25 (proxy hard 60), panda21105/gemma4-gpueval-rig-v25 (A/B 3's 48),
panda21105/gemma4-gpueval-ml-v25 (mid/large 43); about 2.7 h of the teammate's quota and 4.2 h of ours.

**v25 result: no gain, probably a small loss** (runs 88.7, 76.0 and 65.7 min, so about 3.0 h of the
teammate's quota and 4.7 h of ours). Same tasks and order as the reference arms:

| Set | v25 | earlier arms |
|---|---|---|
| Proxy hard (60) | 21 | v14 23, v21 23, v24 23, v3 19 |
| Rig (48) | 19 | v14 22, v10 21, v24 20, v21 19 |
| Mid/large (43) | 3 | v21 9, v3 7, v24 6 |

Total 43 of 151 against about 49.5 for the family, about two run-to-run SDs low. Paired with v14 on the
proxy: 1 task only v25 solves, 3 only v14 solves; on the rig 0 and 3. The instruction did not change
behaviour: runs that execute code after their last edit were 58% of edited runs on the proxy (v14 60%,
v24 53%), 60% on the rig (v14 67%) and 52% on mid/large (v21 59%). What did change is that the first edit
came later in all three sets: call 14.6 on the proxy against 12.3-12.7, 12.9 against 12.0 on the rig and
16.3 against 13.9-14.6 on mid/large. Empty patches rose with it (proxy 9 against 5, rig 5 against 3,
mid/large 10 against 5-9), mostly runs whose only edit came at the call cap and was refused with
BudgetExceeded. The three proxy tasks v14 solves and v25 loses look like ordinary variance: one repeated the
same grep six times, one made its edit at call 25 and lost the rest to a failed old_string, and one did run
its checks (through scratch files it then deleted) and was still wrong. Time per task rose 13% (556 s
against 491 s on the proxy, so about 280 s scored, 10 h for 129 tasks). Conclusion: Gemma 4 31B does not
follow a mandatory check step, so the correlation between checking and solving cannot be turned into a gain
by prompting; the side effect is a later first edit. v25 is not a candidate, and neither is v26.

**v26 = v3 + the same check** (budget line and step 5 as in v25; v3 has no budget_warning sentence).
Submission notebook panda21105/gemma4-agent-v26 v1 pushed 2026-11-25 before the cutoff; its zip holds the
same files as dist/v26/submission.zip (sha1 per file). Not run on the GPU: v25 shows the mechanism does not
work, so it is not worth quota.

**Repeat runs of v3 and v14 on the hard proxy (2026-11-27).** No new notebook can be published after the
11-25 cutoff, so the open question is which existing config takes the last draws and the finals: v3 leads
the board (0.20, 0.17, 0.17) and v14 leads every GPU set (proxy 23 vs 19 on one run each). Second runs of
both on the same 60 tasks and settings (maazk10/gemma4-gpueval-ood-v3b and -v14b, the exact submitted
bundles, pushed 21:07 UTC, about 3 h of the teammate's quota each) double the paired evidence.

## Leaderboard reference points (from public logs)

- **Small-model board** (host notebook ryanholbrook/gemma-4-developer-agent-small-model-leaderboard,
  2026-11-07 23:57 UTC, 741 teams): #1 amunozo 0.12 (7/58); 15 teams at 0.10 (6/58); 68 at 0.08
  (5/58); 183 at 0.06 (4/58); the rest at 3/58 or lower. **2026-11-08 23:58 UTC, 791 teams:** 1 at
  0.12, 15 at 0.10, 73 at 0.08, 206 at 0.06, 221 at 0.05, 178 at 0.03, 64 at 0.01, 33 at 0. Each row is
  a team's best small-model draw, so teams with many submissions sit higher than one draw would put
  them. (This pull predates our first E4B submission; main board 2026-11-09 07:36 UTC: team "Anshul
  Patil" #472 on v3's 0.20.)
- **v5-e4b (E4B) scored 0.05** (ref 58145278, 3/58). Nothing broke: it is what our real-stack runs
  predict. On the valid tasks v5-e4b has 16 solves in 228 runs (7.0%): 10 of 84 on the first 84 of the
  seed-7 order (5/36 on A/B 2's tasks, which picked it, so biased up; 5/48 on the repeat) but 6 of 144
  in the four later runs on the 48 unseen valid tasks (4.2%; 3 of 75 on the 25 never run before the
  SFT split, 3 of 69 on the 23 that were). At 7% a 58-task draw averages 4.1 solves and lands at 3 or
  fewer 41% of the time; at 10%, 16%. **So the earlier "about 10%" was optimistic; E4B is nearer 4-7%.**
  With 0.05 we tie the 221 teams at 0.05: 295 teams are above, 275 below, so the middle of the board.
  The top band (0.08-0.10) is 2-3 tasks ahead, about one SD of a single draw. Prize is decided on the private set; this
  board is tracking only. Pull it with
  `kaggle kernels output ryanholbrook/gemma-4-developer-agent-small-model-leaderboard -p <dir>`.
- Main board 2026-11-08 11:06 UTC (5,094 teams): #1 Yurnero 0.29; 11 teams at 0.24; 68 at 0.22;
  387 at 0.20. v1's 0.13 ranks about 3,429.
- **v3 (31B) scored 0.20** (ref 58109050, most likely 12/58), against v1's 0.13 (8/58): the delimited
  edit_file example and named parser bug, at the top of the public single-agent range (0.18-0.20).
  One draw has an SD of about 2 tasks, so the gain is likely real but its size is not known.
- The best-documented public E4B effort (Gemma_Competition) drew 0.03 (2/58) on 2026-10-30 from a
  pack that averaged 8% over 129 local tasks.
- Main: #1 0.29 (17/58) on 2026-11-02; 0.24 cluster of four teams; public single-agent configs 0.18-0.20.
- 2026-11-07 18:00 UTC: #1 Yurnero 0.29; eleven teams at 0.24; then 0.22. Kaggle appears to truncate
  scores (17/58 = 0.293 shows as 0.29), so v1's 0.13 is most likely 8/58.
- v1 at 0.13 is an ordinary draw: the public config family it matches ("Budget-Fit") scored 8-11/58
  over 8 public draws (mean 9.6, SD about 1.6 tasks). Identical files have scored 0.15 to 0.22.
- Public competitor evidence (2026-11-08, summarised in docs/PLAN.md): only mechanism fixes moved the
  board. The largest: 140 of 329 real-Kaggle edit_file calls lost old_string because the vLLM gemma4
  parser drops a value with commas or colons when its closing delimiter is missing. Thinking-off
  configs averaged 5.9/58, so v1-nothink was dropped. Scorer decode measured at 25-39 tok/s; the
  Budget-Fit family averages about 300 s per task, about 10.8 h for 129.

## Submissions

| # | date | version | change | public LB |
|---|---|---|---|---|
| 1 | 2026-11-07 02:11 UTC | v1 (kernel panda21105/gemma4-agent-v1 v1, ref 58076084) | 31B single agent, own prompt, 8 min / 30 calls, think 4096, out 8192 | 0.13 |
| 2 | 2026-11-08 00:18 UTC | v3 (kernel panda21105/gemma4-agent-v3 v1, ref 58109050) | v1 + delimited edit_file example and named parser bug, thinking 1024. Why: strongest public mechanism evidence (edit_file corruption 26-64% to under 1%); smoke test passed (requests_7315 solved, real tool calls on both tasks) | 0.20 (most likely 12/58; v1 8/58) |
| 3 | 2026-11-09 00:19 UTC | v5-e4b (kernel panda21105/gemma4-agent-v5-e4b v1, ref 58145278), E4B | v3-e4b-anchor + v4 harness-fact prompt lines + per-command cap 60 s. Why: won real-stack E4B A/B 2 on the same 36 valid tasks (5 vs 3 solved, a superset; no-edit endings 1 vs 3; edits ok 57% vs 45%). Nothing tested since beat it: LoRA adapters v1 and v2 tied on the valid unseen tasks, temperatures 0.7 and 1.0 edited worse. Kernel output checked file by file against the local build | 0.05 (3/58) |
| 4 | 2026-11-10 00:03 UTC | v10 (kernel panda21105/gemma4-agent-v10 v1, ref 58178663), 31B | v5 + act on the harness budget_warning (stop investigating; edit or submit) + no repeated searches. Why: best measured 31B config, real-stack A/B 3 v10 21/48 vs v5 18/48 on the same tasks (5 vs 2 discordant, p = 0.23); v8 and v9 tied or lost to v5. Rig-to-LB rule predicts about 0.35 (one draw SD about 0.06). Kernel output checked file by file against the local build | 0.17 (most likely 10/58; scored 12:02-12:14 UTC, about 12.0-12.2 h after submission) |
| 5 | 2026-11-15 09:54 UTC (ref 58379324) | v14 (kernel panda21105/gemma4-agent-v14 v1), 31B | v10 + the issue text kept in the system prompt through {problem_description?} + re-read before editing after a history summary. Why: best measured arm, rig A/B 4 22/48 vs v10 21/48 on the same tasks (5 vs 4 discordant, not significant); same time per task as v10. Kernel output checked byte for byte | 0.15 (most likely 9/58; scored after more than 18.5 h pending) |
| 6 | 2026-11-16 06:14 UTC (ref 58419007) | v19 (kernel panda21105/gemma4-agent-v19 v1), 31B | v14 + repo-search skill (locate.py: definitions with code, library uses and tests for up to six terms in one call). Why: A/B 5 mid/large 7/32 vs v14 2/32 (6 vs 1 discordant), rig 16/32 vs 15/32, same calls and time per task as v14. Kernel output checked byte for byte | 0.15 (most likely 9/58, the same as v14; scored after about 21 h pending) |
| 7 | 2026-11-17 03:47 UTC (ref 58454847) | v3 redraw (kernel panda21105/gemma4-agent-v3 v1, the same bundle as ref 58109050), 31B | Unchanged v3. Why (team's choice, 2026-11-17): v3 holds the best board draw (0.20) and every later version scored lower (v10 0.17, v14 0.15, v19 0.15); a second v3 draw shows whether that decline is real or noise. Kernel output re-checked against submissions/v3 byte for byte | 0.17 (most likely 10/58; v3's two draws 12 and 10) |
| 8 | 2026-11-24 19:48 UTC (ref 58848180) | v3 draw 3 (kernel panda21105/gemma4-agent-v3 v1, same bundle), 31B | Unchanged v3. Why: best mean on the board (11/58 over two draws against 9 for v14 and v19); nothing measured since separates the configs (see 2026-11-24 below), and the queue now takes 20-32 h, so the open slot was used at once | 0.17 (most likely 10/58; v3 over three draws: 0.20, 0.17, 0.17, mean about 10.5/58) |
| 9 | 2026-11-27 10:48 UTC (ref 58997044) | v14 draw 2 (kernel panda21105/gemma4-agent-v14 v1, same bundle as ref 58379324; kernel output checked against dist/v14 on 11-25), 31B | Unchanged v14. Why: v14 is best or tied-best on every GPU proxy (hard 23/60, rig 22/48) and v24/v25 did not beat it, but it had one board draw (0.15) against three for v3, so a second draw lets the finals be picked by config mean. The 11-25 and 11-26 slots were lost: v3 draw 3 was still pending at 12:53 UTC on 11-25 and no session was running when it scored | pending |
