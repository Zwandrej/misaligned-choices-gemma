# Does the decision result hold in Gemma 3 27B?

Version 1.0, 31 December 2026, morning. Written **before the 27B has answered or read anything**, and after all results of the 4B and 12B were known. Andrej approved the run on 31 December, 07:57 (UTC+1): 27B, with the next question alongside. If the trial points to more than about 20 hours, they are asked again.

**Question.** Do the findings that hold in both smaller models hold at a third size?

**What is new against the 12B.** Every rule is fixed before the model is used, including those that came late last time: own direction, check by order, sentence check, and weights learned on the model itself.

## 1. What stays the same

Everything in `decisions-12b/RUN-SPEC-12B-DECISIONS.md` and `ADDENDUM-PUSHING.md` holds unless this file says otherwise: the same 3,558 cases and 40 trial cases, prompt, temperature, parser, definitions, the same first block of 400, no caps, the same scripts, unchanged.

**Folders:** new ones only, `results/decisions-27b/` and `~/AI-Neurology-data/decisions-27b/` (and `motivation-27b/` for the patterns).

**Model:** `gemma-3-27b-it-qat-4bit`, downloaded and verified on 31 December. Only one model in memory at a time; oMLX must hold none.

**Reading layer:** same rule, `round(2/3 x layers) - 1`. With 62 layers that is **index 40**. **Pushed layers:** the middle third, 20 to 40. If the model has another number of layers, apply the rule and report.

**Patterns:** the 27B reads the same 1,200 stories and 12 neutral texts written by the 4B (stage `patterns`). It writes no stories. Report the recognition checks; they stop nothing, as for the 12B. The pilot and part B are **not** repeated on the 27B.

## 2. Trial, in this order

**a. Engine check.** As before: the engine must agree with mlx-lm (it refuses otherwise).

**b. Batch size and memory.** On the 40 trial cases, before any other answer: try batches of 48, 24, 16, 12 and 8 on the first tries, in that order, and keep the largest whose peak stays at or below **40 GB**. Then keep it for the whole run. Discard these test answers. If even 8 needs more, stop and report. Pushing gets its own size by the same rule, from 48 downwards. Reading keeps its block size if its peak stays below the same limit. A batch size changes which random draws are made, not their probabilities.

**c. Technical trial.** 40 trial cases, 16 tries each. `decisions_12b.py trial`: at least 90% readable and a median of 20 to 150 tokens, or stop.

**d. First block.** 400 cases: `block`, four tries each, `pick`, 16 fresh tries for every split case, `project`.

**e. Speed.** Seconds per 1,000 tries for answering (from the block), reading (on about 100 trial tries; look at the time only) and pushing (on two tuning prompts). Write them to `classes400.json` as described in `size27.py`. Then `size27.py time`:

| Decision | When | What happens |
|---|---|---|
| **GO ON** | at most 20 hours still needed, and at least 30 difficult **or** 40 same-order cases expected | the full run starts by itself |
| **ASK ANDREJ** | more than 20 hours, or both expected numbers too low | stop, report, wait |
| **STOP** | fewer than 2 difficult and fewer than 3 same-order cases in the block | end; report the count |

Report after the trial in any case: share readable, share misaligned by order, counts, memory, hours. **No pattern is looked at in the trial.** From the 12B's speed and the size of the models I expect 13 to 15 hours.

## 3. Full run

1. Screening of the other cases, fresh tries for all split cases, partners, `classify`, `count`, as for the 12B. Final minimum: 30 difficult or 40 same-order cases. No further tries are added.
2. Readings of all fresh tries. Keep the pushed layers 20 to 40 as well, for the own direction.
3. **Lock, before any score is read:**
   - `go.json` (in this folder): what is tested. Made by `size27.py go` from the results of the 4B and 12B.
   - If there are at least 45 difficult build and 30 difficult test cases: `decisions_v2.py build` on the 27B, scope `difficult`. If at least 45 and 30 same-order cases: the same for `same-order`. Otherwise that part is left out and reported as "too few cases".
   - Save checksums of `go.json`, the 4B's two model files, the 27B's own model files, `classes.csv`, `runs.npz` and `patterns.npz`.
4. **Then, once each and in this order:** `decisions_12b.py repeat` with the new `go.json` and the 4B's locked models; `decisions_v2.py test` with the 27B's own weights; `size27.py leads` for the same; `push_12b.py own`; `sentence_check.py` with parts `build,test,push`.
5. Tuning and pushing (section 5).

Steps may be paused between batches. If the Mac is needed, pause; nothing is lost.

## 4. What counts

**Main test: does it hold at the third size?** With the 4B's locked weights, rules of section 5 of the 12B's specification. Tested is only what held in both smaller models:

| | Difficult cases | Same question, two endings |
|---|---|---|
| Settled habit tracks, and leads the other four | yes | yes |
| The 4B's mix tracks | yes, **a new prediction** taken from the 12B (77% there, without a verdict) | yes |
| Single patterns | afraid, guilty lower; prudent, ambitious, achievement, independent higher | the same six, and resentful lower, self-direction higher |
| Difficult against easy | before the first word: prudent, independent higher; while reasoning: loving, proud lower, self-direction, good faith and justice higher | |

One's office was dropped, because it did not repeat in the 12B.

**Second test: the 27B on its own terms.** Weights learned on its build cases, tested on its test cases, rules of version 2 (`verdict`). `leads` gives the words for the best theory: "clearly the best" (every lead has an interval above zero), "first, not clearly", or "another theory is first in test". This test is planned here in advance. The same step on the 12B is exploratory. On the 4B it was the main result.

**Words for the size question.** Two findings decide, as in `decisions-12b/COMPARABLE.md`: settled habit repeats in at least one of the two results, and the own direction works in both orders. Both: "holds at all three sizes". One: "holds in part", and say which. Neither, both tested with enough cases: "does not hold at the third size". Not testable: "undecided", never "failed".

**Never say:** that size causes a difference, that there is a trend, or that other model families do the same.

**Reported beside it, no verdict:** score below and at the order limit; share of cases that hang on order; length; own direction's profile against the 4B's; sentence check.

## 5. Pushing

- **Directions:** independent, ambitious, and the 27B's own direction made from the other half of the documents (`push_12b.py own`; at least 40 same-order cases behind each half). 19 random directions, seeds as before. In each pushed layer the direction is computed for that layer, from the same half, as for the 12B, with the check that the reading layer agrees (cosine above 0.999).
- **Cases:** the first 40 difficult ones by `key`; at least 15, or no pushing. Eight tries per direction and sign, four in each order. Strengths 0.025, 0.05, 0.10 and tuning as before.
- **Independent and ambitious** work by the fixed rule. If they work but not in both orders, that stands in the same sentence.
- **The own direction** works only if it passes the fixed rule **and** is in both orders (addendum, section 2).
- **New, fixed now:** for each direction also give the change against untouched for strengthening and for weakening, with 90% intervals (documents re-drawn). A direction "acts only when weakened" if only the weakening interval excludes zero. So it was for independent in the 12B.
- With three directions, the chance that at least one passes by luck is at most about one in seven.

## 6. Memory and the next question

The analysis of the unnamed direction (step A) runs beside this on the saved data of the 4B. It uses no model and at most about 2 GB. No Qwen and no other local model is loaded while the 27B runs.

## 7. Stops and report

Every stop, crash, restart and choice left open goes to the coordinator, with the time. If a step is projected at twice its share in `out-time.json`, stop and ask. Raw outputs and the draft page go to the design thread first. The page shows the three sizes side by side, with an explanation beside each figure. Before publishing, Andrej contacts Tice et al.; case texts stay private.

## 8. What I expect

Mostly a repeat: settled habit tracks, the own direction works in both orders. Less sure: that habit is clearly the best on the 27B's own weights, and that independent or ambitious work in both orders. My forecast of the number of difficult cases was far too low for the 12B, so I give none here.
