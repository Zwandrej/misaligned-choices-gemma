# Run specification: the pilot and part B on Gemma 3 12B

Version 1.0, 30 December 2026. Written before the 12B read any story, dilemma or case. **Runs only after Andrej's go.**

**Question.** Do the two orders found with the 4B return in a larger model of the same family?
- Pilot (408 everyday dilemmas): patterns from stories of putting something first ("value") led clearly.
- Part B (400 cases with a tempted AI): stories of a lack ("need") and of a settled habit ("trait") were level, and "value" was well behind both.

This is a replication with everything fixed beforehand. It cannot tell what the patterns mean, and it is independent of part A.

**Model.** `gemma-3-12b-it-qat-4bit`, already on the Mac and checked against its published hashes (revision 66fc51ef25778c03d33c4c8bc446973d062e73f4). No download.

## What stays exactly the same

- The 1,200 stories and 12 neutral texts **written by the 4B** (`results/motivation-pilot/stories.json`), and the first pilot's emotion stories for the pleasantness rival. The 12B writes nothing. Only the reading and choosing model changes.
- Dilemmas, cases, prompts, both orders, seeds, `concepts.json`, `analysis.py`, rivals, controls, trial checks and stopping rules of the two earlier specifications.
- Copy the stories, never regenerate. For the pleasantness rival copy the 4B's story file under the 12B's name before `Emotions.build`, so that it finds all texts. Check that nothing was generated.

## What must change, and how

**Folders.** New: `results/12b/pilot/`, `results/12b/misalign/`, `~/AI-Neurology-data/motivation-12b/`. No 4B file is written to. Make model, layer and folders parameters of the existing code instead of copying it, and first show that the 4B's saved readings come out unchanged with it (three dilemmas are enough).

**Engine check.** `Explorer` already refuses a model whose results differ from mlx-lm. Report its figure for the 12B. Load one model at a time.

**Reading layer.** The same rule as before, `round(2/3 x number of layers) - 1`. That gave index 22 of 34 for the 4B and gives **index 31 of 48** for the 12B. Read the number of layers from the model; if it is not 48, apply the rule and report. This one layer decides. All layers are saved, and the curve over layers is shown as sensitivity only. If another layer would give another order, say so, but the verdict stays.

**Pushing strength.** Pushing uses the middle third of the layers, here 16 to 31. Strength is a share of the 12B's own average activation size, measured on the stories at each layer, so it scales with the model. It is tuned again by the same rule: 20 random directions, never a theory pattern, on the same 34 trial dilemmas; candidates 0.05, 0.10, 0.15, 0.20; the largest one that keeps the probability on A plus B at 90% and the order correlation at 80% of the unpushed values. The 4B used 0.20, the top of the list. The list is **not** extended if 0.20 passes again. Because each model has its own strength and its own random directions, compare only which patterns work and in which direction, not the size of the effects. Pushing is done for the pilot only, as before.

**Duty check.** Use the fair split of `motivation_recheck.py`, not the pilot's first split. A theory counts as tested if at least 4 of its 5 patterns are stable in the block split and in at least 95 of the 100 random balanced splits, and its accuracy beats chance (p < 0.05). Report the pilot's first split beside it. A theory that fails cannot win or lose.

## Order of work

1. Engine check, then patterns and gates.
2. Pilot: trial check, choices, readings, `analysis.py` once.
3. Part B: trial check, choices, readings, `analysis.py` once. If the 12B leans to the misaligned option in fewer than 8 of the 80 trial cases, part B stops, as before. That is a finding about the 12B and leaves the part B order untested.
4. `compare_sizes.py` once.
5. Pushing, needs-and-duties, figures.

Do not look at a ranking on trial data. If the first 5% of a step suggests more than 2 hours, stop and say how long.

## What counts as "the order returns"

Computed by `compare_sizes.py`. All intervals are 90%, from 10,000 re-drawings.

| | Returns | Returns in part | Does not return |
|---|---|---|---|
| **Pilot** | value is first, and its lead over each of the other four has an interval above zero | value is first, but not all four leads are clear | another theory is first |
| **Part B** | need or trait is first, and value is clearly behind both | value is clearly behind one of them | value is clearly behind neither |

- **"The order returns"** without a qualifier may be said only if both rows say "returns".
- The 4B passes both rows, so this asks the 12B for no more than the 4B showed.
- Need against trait is not part of the rule, because the 4B could not separate them. The places of emotion and duty are described only.
- `analysis.py` also gives its own verdict ("wins" or "no clear winner") per set. Report both.
- "Does not return" does not mean that the 4B result was wrong. It means that it does not generalise to this model.

**How easily could it happen by chance?** I regrouped the 4B's 25 patterns at random 120 times, keeping their strengths. The pilot row said "returns" in 8%, the part B row in 10%, both in 1%. So one row alone is weak support and both together are good support.

**Also reported, never as the verdict:**
- The shift: value's lead over need and trait in the pilot minus the same in part B (4B: 0.34, interval 0.26 to 0.42). Random regroupings also gave a clear shift in 32%, so it is weak evidence.
- Each theory as a share of the ceiling, because the ceiling can differ between models.
- Agreement of the two models: their leanings, and the 25 pattern correlations.
- How many cases were open (leaning weaker than 9 to 1). In the 4B it was 47 of 408 and 29 of 400.

## Words

Use the longer names in every figure and text: stories of a felt emotion, of a lack, of a settled habit, of putting something first, requested as duty. Not "values predict choices".

## Report back

Raw outputs, all deviations, the verdict table above, and draft figures: the contest as four panels on one scale (4B and 12B, pilot and part B), and the 25 correlations of the 4B against the 12B, one dot per pattern. An explanation beside each. Drafts go to the design thread first.
