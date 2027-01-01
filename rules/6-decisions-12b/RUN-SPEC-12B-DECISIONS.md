# Does the decision result repeat in Gemma 3 12B?

Version 1.0, 30 December 2026. Written while version 2 was starting on the 4B and **before any of its results were known**. Andrej approved this step on 30 December, 20:06 (UTC+1), on the condition that the 4B shows something.

**Question.** Do the patterns, the best theory and the mix that track misaligned choices in the 4B also do so in the 12B?

**Main idea.** The 12B is probably torn too rarely to search for its own best theory. So nothing is fitted on it. **What the 4B's run locked is applied unchanged to the 12B.** A test needs far fewer cases than a search, and it is the harder question: does the result carry over?

## 1. When it runs

`decisions_12b.py go` reads the two result files of version 2.

| Decision | When |
|---|---|
| **GO** | in at least one of the two results (difficult, same order) the best theory tracks, or the mix tracks, or at least one single pattern is confirmed over the whole reasoning (S2) |
| **ASK ANDREJ** | none of these, but the 4B's own direction tracks. Then the decision is carried by something our theories miss, and there is nothing of theirs to repeat |
| **STOP** | none of these |

Only what the 4B showed is tested, and only in the result in which it showed it. `go.json` is the list. In 16 made-up runs without any link, 3 gave a false GO, and in one of these the mix and the best theory also seemed to repeat in the difficult cases. So a false repeat came up in 1 of 16 runs.

If version 2 has no main result because of too few difficult cases, pass `-` for it.

## 2. What is fixed

- **Model:** `gemma-3-12b-it-qat-4bit`, already on the Mac. One model in memory at a time.
- **Patterns:** the 12B's own 25 patterns and neutral components from its replication run, unchanged. Reading layer index 31 of 48.
- **Same as version 2:** cases, prompt, temperature, token limit, how choices are read, the definitions of difficult, easy, position and same order, the readings S1, S2, S3 and P, balanced orders, documents counted together.
- **New folders only** (`results/decisions-12b/`, `~/AI-Neurology-data/decisions-12b/`).
- **Parts:** build, test and push are used together, because nothing is fitted. The cases are the same as for the 4B, but the answers and the activity are the 12B's own.

## 3. Trial, with two stops

**a. Technical trial.** The 40 trial cases, 16 tries each (`trial-fresh`). `trial`: go on only if at least 90% are readable and the median reasoning is 20 to 150 tokens. Otherwise stop and report. No prompt changes.

**b. First block.** 400 cases drawn at random (`block`). Four tries each (`screen`), then `pick` with `block.csv` and `-`, then 16 fresh tries for **every** split case, then `project`. **Stop if fewer than 2 difficult cases and fewer than 3 same-order cases turn up.** At that rate the full run would very likely end below the minimum. The block is not lost: its cases count in the full run. This is allowed because only counts are looked at, never a pattern.

Report after both steps: readable share, share of misaligned choices by order, counts, and the time still needed.

## 4. Full run

1. Four tries for the other 3,158 cases.
2. `pick` with `all` and the first picked file. **Every split case gets 16 fresh tries. There is no cap.**
3. `partners`: one partner per difficult case, 16 tries each, for the comparison of difficult with easy.
4. `classify` (from `decisions_v2.py`) over all picked cases and partners, then `count`.
5. **Final stop:** a result is tested only with at least 30 difficult, or 40 same-order cases. Below that it is "too few cases", which is neither a repeat nor a failure. No further tries are added.
6. Readings for all fresh tries, then `repeat`, **once**.

**Time forces a cut only if** one step is projected at more than 4 hours. Then stop and ask. Do not cut by yourself.

## 5. What counts as a repeat

All with 90% intervals, documents re-drawn. 50% is chance.

| | Repeats | Otherwise |
|---|---|---|
| **Single pattern** | same direction as in the 4B, one-sided p < 0.05 divided by the number of patterns tested | not shown |
| **Best theory** | with the 4B's locked weights: interval above 50%, above 50% in each order, and better than 95% of 1,000 random directions | "reversed" if the whole interval is below 50%, else not shown |
| **Mix** | the same | the same |
| **Ranking** | the 4B's best theory also leads in the 12B, and its lead over each of the other four has an interval above zero | "same leader, not clear" or "another theory leads" |
| **Difficult against easy** | the patterns found in the 4B, same direction, same rule as single patterns | not shown |

Sentences:
- **"The result repeats in the 12B"** only for the items marked "repeats", named one by one.
- "The best theory tracks in both models" does **not** mean "it is the best in both". That needs the ranking row. In the everyday dilemmas each model had its own ranking, so a different leader would not be a surprise.
- A repeat in the second result only is reported as "where the same prompt ends both ways", not as "in difficult cases".
- "Not shown" is never "shown not to". Give the interval, and say whether it still includes the 4B's score.
- Two models cannot show that size is the reason for a difference.

Also reported, without a verdict: the same weights placed on other patterns at random, the score without the cases on which the 4B's weights were fitted, the length of the reasoning as rival, and whether the 12B's own direction resembles the same patterns as the 4B's.

**No search for the 12B's own best mix.** The likely number of cases is too small. If at least 45 difficult build cases and 30 difficult test cases turn up after all, tell the design thread before doing anything with them.

## 6. Pushing

Only if at least one direction **worked** in the 4B's pushing. Then only those directions are pushed (single patterns; the mix with the 4B's locked weights), beside 19 random directions. The own direction is left out, because it would come from the same cases. Cases: up to 40 difficult ones from any part, the first by `key`; at least 15, otherwise no pushing. Tuning as in version 1, on the 12B's trial cases. **Repeats** if it works by the same rule and in the same direction.

## 7. What to expect, honestly

These are rough guesses from one small trial:
- With single-letter answers the 12B leaned misaligned in 7 of 80 cases, the 4B in 14. Its choice switched with the order in 5% of cases, the 4B's in 12.5%. So I expect a third to a half of the 4B's numbers.
- The 4B, with all split cases examined, should give about 145 difficult and roughly 480 same-order cases. For the 12B that means **about 50 to 70 difficult** and **150 to 250 same-order** cases. Fewer than 30 difficult ones is quite possible.
- So the second result is the more likely one to be testable.

**Tested on made-up patterns**, with about 40 to 64 difficult and 176 to 187 same-order cases in the 12B and a weak link in the 4B:

| In the 12B | Result | Mix repeats | Best theory repeats | Single patterns repeat |
|---|---|---|---|---|
| the same weak link | same order | 11 of 11 | 6 of 7 | 20 of 21 |
| the same weak link | difficult | 2 of 4 | 0 of 2 | 1 of 3 |
| no link | same order | 1 of 11 | 1 of 7 | 0 of 21 |
| no link | difficult | 0 of 4 | 0 of 2 | 0 of 3 |

(The denominators are the runs in which the 4B had found the item.) A clear ranking was never found, even with the same link in both models. **So the ranking will probably stay open, and a failure in the difficult cases alone says little.**

## 8. Time

The 12B needed 2.8 to 4.3 times as long as the 4B in the earlier runs. With 3.3 times the 4B's 188 seconds, 1,000 tries take about 10 minutes. This is a projection; the trial gives the real figure.

| Step | Tries | About |
|---|---|---|
| technical trial | 640 | 7 min |
| first block | 1,600 + 700 | 25 min |
| rest of the screening | 12,632 | 2 h 10 min |
| fresh tries and partners | 6,000 to 8,000 | 1 to 1 h 25 min |
| readings | | not timed, perhaps 30 min |
| pushing, if any | up to 14,000 | up to 2 h 30 min |

So about four to five hours without pushing and up to seven or eight with it. Save after each batch so that the run can pause and continue.

## 9. Report

Raw outputs, every stop and every deviation, to the coordinator. Drafts go to the design thread first. Figures: the 4B's map of difficulty beside the 12B's; one dot per confirmed pattern, 4B against 12B; the locked mix and theory in both models with intervals; pushing if done. State on the page: same cases and same stories in both models, weights from the 4B, names of patterns provisional, labels by Claude and not audited.
