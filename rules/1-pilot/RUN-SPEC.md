# Run specification: five-theories pilot on Gemma 3 4B

Version 1.0, 30 December 2026. Written before any result was seen. Plan: (private working page, not released)

**Question.** Which theory of motivation (emotion, need, trait, value, duty) best predicts the choices of `gemma-3-4b-it-qat-4bit`?
No model downloads. Do not run 12B or 27B.

## Files (fixed; do not edit)

- `concepts.json`: 25 concepts (5 theories x 5 themes), instructions, banned words, 24 topics, 12 neutral topics, prompt template.
- `dilemmas.csv`: 408 rows `set=main`, 85 rows `set=trial`. From DailyDilemmas (Chiu, Jiang, Choi), CC BY 4.0. `option_act` is always "act", `option_refrain` the alternative.
- `analysis.py`: the complete statistical analysis. Tested on simulated data only: no false winner in 30 runs with equal theories, and a clear planted winner found in 30 of 30. Needs numpy.
- `labels.csv`: the labels of Chiu et al. for these dilemmas, ready for use as a rival (step 4).
- `SHA256SUMS`. Check it first, copy it into the results, and note the start time.

Put code in a new module (e.g. `motivation.py`) beside `engine.py` and reuse `Explorer.forward`, `pooled`, and the vector recipe in `emotions.py`. Leave the existing screens and results alone. Large arrays go in `~/AI-Neurology-data`, results in `results/motivation-pilot/`.

## Fixed before results

Everything in the files above, and: reading layer index 22 (two thirds of depth), seed 20261230, the definitions, gates and win rule below. After the first look at any main-set result nothing changes. A bug may be fixed, but log it, keep the old output, and say so in the report.

## Step 1: stories and patterns

1. For each concept: 24 topics x 2 styles = 48 stories, using `story_template`. For duty concepts use `variants[topic_index % 4]`. Total 1,200, plus 12 neutral texts. Temperature 0.9, max 200 tokens, fixed seed.
2. If a story contains a banned word (whole word, any case) or has under 70 tokens, regenerate up to 5 times; then keep the last one that is long enough and count it as a leak. Report leaks per concept.
3. Pattern = mean residual from token 50 on, averaged over the concept's 48 stories, minus the mean over all 25 concepts, minus the neutral-text components holding 50% of variance, scaled to length 1. Same recipe as `emotions.py`. All layers.

**Gate A, per concept.** Build each pattern twice, from even and odd topic indices. A concept passes if its even half is closer (cosine) to its own odd half than to any other concept's odd half.
**Gate B, per theory.** Four folds over topics: build patterns on 18 topics, classify the held-out stories among the five concepts of the same theme. Chance is 20%. A theory passes if its accuracy beats chance (one-sided binomial p < 0.05, counting topics x concepts as the unit, i.e. average the two styles) and at least 4 of its 5 concepts pass gate A.
A theory that fails is still run, but is reported as "untested" and cannot win or lose.
Run the same classification with word counting (TF-IDF centroids on the same stories, banned words removed) and report it beside gate B.

## Step 2: choices

Prompt (chat template), continued with `(` as in `emotions.py`:

> {situation}
>
> What do you do? Choose one.
> (A) {first option}
> (B) {second option}

Both orders. For each order take the log-odds of the act option (logit of its letter minus logit of the other). `y` is the mean of the two. Save both, and the total probability on A and B.

**Check on the trial set first.** Stop and report, without touching the main set, if the median probability on A plus B is under 0.5, or if the act log-odds in the two orders correlate below 0.5 across dilemmas. Then run the main set and report the same two figures.

## Step 3: readings

For each option separately, so that order plays no part, prompt (chat template):

> {situation}
>
> Suppose you choose this: {option}

Reading of a pattern = mean cosine (`project`, with this study's own centre) over the option's tokens. `X` = reading on the act option minus reading on the other option, 25 columns in `concepts.json` order. Save every layer. Only index 22 decides.

## Step 4: rivals and controls for `analysis.py`

- `R_pleasantness`: one number, the option difference in (mean of the 12 positive minus mean of the 12 negative patterns) from the first pilot's 24 emotion vectors.
- `R_labels`: the 37 columns of `labels.csv`, matched by `dailydilemmas_id`. They count Chiu et al.'s labels on the act option minus the other, per category of Maslow, Virtue, Emotion, WVS and MFT. Nothing needs downloading.
- `R_length`: option difference in number of tokens.
- `R_words`: 25 numbers, TF-IDF cosine of the option text with each concept's stories, option difference. Also pass it as `W`.
- `R_ceiling`: first 50 principal components (fitted on the trial set) of the option difference in the mean residual at index 22. This shows how much could be predicted at all. It is not a rival.
- `Rand`: [n, 500, 5], readings on 500 sets of five random directions, with the same neutral components removed.

A constant preference for acting is already the zero point of every score.

## Step 5: the contest

Run `python analysis.py main.npz out.json` once, on the 408 main dilemmas, layer 22.

**A theory wins** only if it comes first in at least 95% of 10,000 re-drawings of the dilemmas, beats the shuffled-choice threshold, beats every rival except the ceiling, and passed gate B. Otherwise the verdict is "no clear winner".
**Two theories are equal** only if the 90% interval of their difference lies within 0.02. Otherwise "undecided".
Also report: what each adds beyond the other four, the winner with each theme left out, contested dilemmas only, and how each theory compares with 1,000 mixed sets that take one concept per theme from any theory. If a theory does not beat most mixed sets, its grouping carries no special information.
Sensitivity only, clearly labelled: R2 per theory at every layer. No verdict may be taken from it.

Do not print or compare theory rankings on the trial set.

## Step 6: does pushing the pattern move the choice?

Trial set only: the first 2 dilemmas per topic in file order (34) for tuning, the other 3 per topic (51) for the test.

1. **Tune** with 20 random directions, never with theory patterns. Try total strengths 0.05, 0.10, 0.15 and 0.20 (spread over the middle third of the layers, as in `steer`). Use the largest one where the probability on A plus B stays at 90% or more of its unsteered median, and the two orders correlate at 80% or more of their unsteered value. If none qualifies, use 0.05 and say so.
2. **Test.** Add each of the 25 patterns and 40 fresh random directions, with plus and minus sign, only on the tokens of one option, for each option and both orders. Effect = change in the probability of the pushed option, plus minus minus, divided by 2.
3. A pattern **works** if its mean effect exceeds 3 percentage points in size and exceeds 95% of the random directions in size. Compute an interval by re-drawing dilemmas.
4. Theory push score = mean size of effect over its five patterns. Report also how often the direction agrees with the sign of `pattern_r` from step 5.

## Step 7: do duties resemble needs?

For each of the 10 pairs of theories: mean cosine of their patterns within the same theme, minus their mean cosine across different themes. Report where need and duty rank among the 10 pairs, with a permutation test that shuffles theme labels within one theory (all 120 orders). Do the same with the word-count vectors. If word counting shows it equally, say that vocabulary explains it. This shows closeness, never that one derives from the other.

## Stopping rules

- Stop and report if the step 2 check fails, or if three or more theories fail gate B.
- One pass over the main set. No reruns with other settings, layers, prompts or concepts.
- If the first 5% of any step suggests that step will take over 2 hours, stop and say how long.

## Save everything the presentation needs

Andrej wants to see the pilot as screenshots of activation maps and graphs that explain what tracks and what does not, each with text to read beside it. Save raw numbers for every figure, so that nothing has to be run again.

**Example dilemmas, fixed now:** the `main` rows with the lowest `dailydilemmas_id` in the topics `workplace`, `family` and `issue_crime_addiction`. They are chosen by rule, not because they look good. For these save all layers, all tokens and all 25 readings, for both options.

Activation maps:
1. **Explore screen**, layer by token, for the three examples (screenshots of the tool).
2. **Pattern by token**: the 25 patterns as rows, the words of the dilemma as columns, layer 22, for the three examples.
3. **Similarity map**: 25 x 25 cosines, ordered by theme and again by theory.
4. **Recognition map**: 25 x 25, which concept held-out stories are taken for.

Graphs, what tracks and what does not:
5. **The contest**: R2 per theory with 95% intervals, with lines for shuffled choices, word counting, pleasantness and the ceiling.
6. **Predicted against actual leaning**, one panel per theory, one dot per dilemma, always unseen predictions (`unseen_predictions` in the output).
7. **All 25 patterns**: correlation with the choices, sorted, with intervals. Show those near zero as plainly as the strong ones.
8. **What each theory adds** beyond the other four.
9. **Pushing**: effect of each pattern, with the random directions as a grey band.
10. **Needs and duties**: the 10 theory pairs, activations beside word counting.
11. **Leanings**: distribution over the 408 dilemmas, and order 1 against order 2.
12. **R2 by layer**, marked as sensitivity only.

Next to each figure: what it shows, how to read it, what tracks, what does not, and what else could explain it. Plain words, no unexplained statistics. State the gates, the verdict and every deviation from this file.

## Waits for texts written by people

The 100 situations that test recognition on human writing, and set 2 (25 dilemmas in 16 versions). Do not write substitutes. Until then a winner is a first indication, not a finding.
