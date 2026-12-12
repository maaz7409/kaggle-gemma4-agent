# Results

Final result: **146th of 7,142 teams, private score 0.18 (silver medal).**

## How scoring worked

- The hidden set had about 120 tasks, split into two halves of 58. The public half set the leaderboard during the competition. The private half decided the final ranking.
- A score is the share of tasks solved, cut off (not rounded) to two decimals. So 0.17 is 10 of 58 and 0.18 is 11 of 58.
- Each team picks two submissions at the end, and the better private score of the two counts.
- We got one submission a day. Near the end, each one took more than a day to score.

## All 10 submissions

![Public vs private for all 10 submissions](img/scores.png)

| # | Date (2026) | Version | Public | Private | Final pick? |
| --- | --- | --- | --- | --- | --- |
| 1 | 7 Nov | v1 | 0.13 | 0.13 | |
| 2 | 8 Nov | v3 | 0.20 | 0.13 | Yes |
| 3 | 9 Nov | v5-e4b (small E4B model) | 0.05 | 0.03 | |
| 4 | 10 Nov | v10 | 0.17 | **0.18** | **Yes (this one counted)** |
| 5 | 15 Nov | v14 | 0.15 | 0.17 | |
| 6 | 16 Nov | v19 | 0.15 | 0.10 | |
| 7 | 17 Nov | v3, same files again | 0.17 | 0.12 | |
| 8 | 24 Nov | v3, same files again | 0.17 | 0.18 | |
| 9 | 27 Nov | v14, same files again | 0.15 | 0.17 | |
| 10 | 30 Nov | v3, same files again | 0.17 | 0.17 | |

## What the leaderboard told us (not much)

- **The same agent scores differently every run.** The four v3 submissions are the exact same files. They scored 0.20, 0.17, 0.17 and 0.17 on public, and 0.13, 0.12, 0.18 and 0.17 on private. The model's answers vary from run to run.
- **Public and private barely agreed.** Across our nine 31B submissions, the correlation between public and private tasks solved is about 0.06, which is close to zero.
- **Our best public score was a lucky draw.** v3's 0.20 public came with 0.13 private.

## Our final pick was mostly luck

We left Kaggle's default choice, which takes the two best public scores:

- **v3** (0.20 public) scored 0.13 on private.
- For the second slot, **four submissions were tied at 0.17 public** (v10 and three v3 reruns). The default took **v10**, which scored **0.18** private.

If the tie had gone to the 17 Nov v3 rerun, our final score would have been 0.13. Our own plan had been v3 (best public) + v14 (best on our tests), which would have given 0.17.

## Our own tests vs the board

On our two main test sets (48 practice tasks and the 60 Google-style tasks, see [testing.md](testing.md)), v14 was the best or tied-best version. On the 60 Google-style tasks it solved 23 and 22 in two runs, against 19 and 19 for v3. On the board, v14 scored 0.17 private both times, and v10 scored 0.18 once. Given the noise, v3, v10 and v14 are about level: each solves somewhere around 9 to 11 of 58.

The numbers for every version are in [versions.md](versions.md).
