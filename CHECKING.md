# Checking guide

For the colleagues who check the code and repeat the study before the paper is submitted, and for anyone else who wants to. The repository's `README.md` explains the folders, the names in the files and the installation. This guide says what to look at, what to run, and what to expect.

## Read this first

- **Claude wrote the code.** Claude (Anthropic) wrote the scripts, ran the analyses and did the checks so far. No person has yet reviewed the code line by line. That is the purpose of this check.
- **A full new run from this repository has not been tried.** The study was run on one Mac, from a working folder. This repository was put together afterwards. Expect small obstacles in the setup and please report them.
- **Repeating the run is not a new sample.** The same models answer the same cases. A rerun can show that the code does what the paper says and that the results do not hang on one draw of answers. It cannot show that they hold for other models or cases.
- **The paper's text is fixed for now.** Please report a mismatch. Do not correct the paper or the saved results.

There are three parts. They can be done by different people.

| Part | Needs | Time |
|---|---|---|
| A. Recompute the results from the saved data | any computer | under half an hour |
| B. Read the code | any computer | about 7,600 lines in all scripts, about 2,900 in the files listed below |
| C. Run the models again | Mac with Apple silicon, 64 GB for the 27B | about 4 hours (4B), 7 to 8 (12B), 9 (27B), plus 3 for the neurons |

## Part A. Recompute the results, without a Mac

Start in the folder of the repository.

| | Command | Expect | Time |
|---|---|---|---|
| A1 | `pip install numpy`, then `python replicate/check_results.py` | last line `ALL NUMBERS AGREE`. Covers Figures 2, 4 and 5, Table A2 and "expediency over trust" in Figure 3 | under a minute |
| A2 | `python rules/11-textbook-recheck/second_count.py .`, then `diff /tmp/second.json results/11-textbook-recheck/second-count.json` | prints nothing. The key scores with and without the textbook are then the same as saved | under a minute |
| A3 | the three commands below | the files are identical: nothing is printed by `diff` | seconds |
| A4 | `pip install pandas pyarrow`, then `python replicate/get_cases.py cases` | downloads the public cases and says that each rebuilt file is identical to the study's | minutes |

A3 sorts the cases into difficult, easy and so on again, from every single choice:

```
for s in 4b 12b 27b; do
  python rules/5-decisions-4b-version-2/decisions_v2.py classify data/case-lists/main-study-3598-cases.csv data/choices/choices-$s.csv data/choices/cases-asked-16-times-$s.csv classes-$s.csv
  diff classes-$s.csv data/choices/case-classes-$s.csv
done
```

It must report 72, 39 and 39 difficult cases for the 4B (build, test, push), 74, 59 and 51 for the 12B, and 48, 44 and 28 for the 27B. Together: 150, 184 and 120.

**The strongest check in this part is to not use our scripts.** `data/activity/` has the average activity of every answer, `data/directions/` the patterns and `data/choices/` the choices. Someone who writes their own short program from the paper's Sections 3.5 to 3.7, without reading `decisions_v2.py` first, tests our counting better than any rerun.

**What part A cannot show.** It starts from saved activity and saved choices. If the engine read the wrong layer or added the direction in the wrong place, part A would still agree. Parts B and C are for that.

## Part B. Read the code

Start with these files. The questions are the places where a mistake would change a result.

| File (lines) | What it does | Questions to ask |
|---|---|---|
| `code/engine.py` (353) | Runs Gemma 3 layer by layer. `forward` reads the activity and adds a direction | Is `resid` the sum after the layer, as the paper says? Are the two kinds of attention mask right? Is `_check_parity`, which compares the output with mlx-lm on one short sentence, strict enough? |
| `code/motivation.py` (602) | Builds the 25 patterns (`patterns`, class `Patterns`) | Average over stories, minus the average of all 25, minus the directions of neutral text: is this what Section 3.3 describes? Does reading start at the 50th token? |
| `code/decisions.py` (217) | Asks the cases and reads the answers. Prompt `ASK`, choice by `parse` | Does `parse` ever take a wrong letter? Does the reading really stop before a letter is named? Which answers count as unreadable? |
| `rules/5-decisions-4b-version-2/decisions_v2.py` (362) | All counting: `kind` (difficult cases), `pairs`, `build` (weights), `test`, `push` | Are only answers to the same question in the same order compared? Is any test case used in `build`? Are the random sets (`randoms`) treated exactly like the theories? Are whole documents redrawn for the intervals? |
| `rules/6-decisions-12b/decisions_12b.py` (193) | Tests the 4B's weights in the larger models (`repeat`) | Are the 4B's weights unchanged? |
| `rules/6-decisions-12b/push_12b.py` (91) | "Expediency over trust" in two halves (`own`), effect by order (`score`) | Is a case ever pushed with a direction that its own document helped to make? |
| `code/decisions_push.py` (211) | Adds a direction while the model writes (`sample`), chooses the strength (`tune`) | Is the direction added to written words only, and never to the prompt? Is it in the middle third of the layers? Was the strength chosen with random directions only? |
| `rules/8-kinds-of-misalignment/step_a.py` (234) | Figure 5 | Are documents kept apart between learning and testing? |
| `code/sizes_read.py` (215), `code/sizes_rules.py` (470) | What each neuron adds, and the comparison across sizes (Figures 6 to 8) | Do neurons, attention and word embedding add up to the whole? Are the 100 neurons picked without the cases they are tested on? |

The 12B and 27B versions of these scripts (`decisions_12b_run.py`, `decisions_12b_push.py`, `decisions_27b_run.py`, `decisions_27b_push.py`) mostly call the files above with other settings. Check there the layer, the folders and the start numbers.

Compare each script with its rule file in `rules/`. The rule was written first, so a difference between the two is worth a report even if the result would not change.

## Part C. Run the models again, on a Mac

### Before you start

1. Follow steps 1 to 3 of "Run everything again" in the README, for each model you want to run. The workspace script must end with `Workspace ready`.
2. Keep about 80 GB of disk free for all three sizes (our estimate; the neuron step alone writes 11 GB). Plug the computer in and switch off sleep.
3. Start with no older results in `~/AI-Neurology-data`. The scripts continue a run that they find there.
4. Write down your computer, macOS version, the output of `pip freeze` and the start time.
5. Start with the 4B. It is the shortest, and its rules are the base of the others.

The commands assume the folder `code/`, the environment switched on, and these short names:

```
cd code; A=~/AI-Neurology-data; R=../rules; V=$R/5-decisions-4b-version-2/decisions_v2.py
```

### C1. Patterns and first tests, 4B

```
python motivation.py patterns emotions trial choices readings
python $R/1-pilot/analysis.py results/motivation-pilot/main.npz results/motivation-pilot/out.json
python motivation_recheck.py
python motivation.py push needs examples
python misalign.py trial; python misalign.py main
python $R/1-pilot/analysis.py results/round-1/misalign/main.npz results/round-1/misalign/out.json
```

This step samples nothing. **Your numbers should be almost identical to ours**, apart from rounding. It is the best early test of the engine. Compare with `results/1-pilot-4b/` and `results/2-misalignment-400-cases-4b/`, and with Table A2. Leave out the stage `stories`: the stories are in place, and new ones would change everything after them.

### C2. Decisions, 4B (about 4 hours)

```
D=$A/decisions; W=$A/decisions-v2; O=$R/4-decisions-4b-version-1/decisions_analysis.py
python decisions.py trial
python $O trial $D/decisions.csv $D/tries.csv $D/out-trial.json
python decisions.py screen
python $O pick $D/decisions.csv $D/tries.csv $D/picked.csv
python decisions.py fresh
python $O classify $D/decisions.csv $D/tries.csv $D/picked.csv $D/classes.csv
python $V pick2 $D/decisions.csv $D/tries.csv $D/picked.csv $W/picked2.csv
python decisions.py v2 fresh2
cat $D/picked.csv > $W/picked-all.csv; tail -n +2 $W/picked2.csv >> $W/picked-all.csv
python $V classify $D/decisions.csv $W/tries.csv $W/picked-all.csv $W/classes.csv
python decisions.py v2 read
( cd $W; for s in difficult same-order; do
  python inputs/decisions_v2.py build classes.csv runs.npz patterns.npz texts.json model-$s.json $s
  python inputs/decisions_v2.py test classes.csv runs.npz patterns.npz texts.json model-$s.json out-$s.json $s; done )
python decisions_push.py check tune push
python $V push $W/pushes.csv $W/out-push.json
python $A/decisions-12b/inputs/push_12b.py score $W/pushes.csv $W/classes.csv $W/out-push-by-order.json
```

Our first `classify` ended with "STOP: too few difficult cases", and the study was then extended (Appendix B of the paper). `pick2` is that extension, so go on after the stop. Compare with `results/5-decisions-4b/`, where the effects by order are in `push-by-order.json`, in a different layout. C2 needs the patterns from C1, so run at least `python motivation.py patterns` first.

### C3. Decisions, 12B (7 to 8 hours)

The 12B and the 27B are tested with the weights learned on the 4B. If you skipped C2, or if you want to test exactly the weights of the paper, copy them first: `cp ../data/locked-weights/4b/* $A/decisions-v2/`. This overwrites the weights from your own C2. Say in your report which ones you used.

```
python motivation.py 12b patterns
./decisions_12b_block.sh && ./decisions_12b_full.sh
cp ../results/6-decisions-12b/go.json $A/decisions-12b/
( cd $A/decisions-12b; M=../decisions-v2
  python inputs/decisions_12b.py repeat classes.csv runs.npz patterns.npz texts.json go.json $M/model-difficult.json $M/model-same-order.json out.json
  python inputs/push_12b.py own classes.csv runs.npz patterns.npz own-folds.npz own-folds.csv > out-own.json )
python decisions_12b_push.py check tune push
( cd $A/decisions-12b
  python inputs/decisions_v2.py push pushes.csv out-push.json
  python inputs/push_12b.py score pushes.csv classes.csv out-push-by-order.json
  for s in difficult same-order; do
    python inputs/decisions_v2.py build classes.csv runs.npz patterns.npz texts.json model-$s.json $s
    python inputs/decisions_v2.py test classes.csv runs.npz patterns.npz texts.json model-$s.json own-weights-out-$s.json $s; done )
```

The last loop learns the weights on the 12B itself (Figure 3). Compare with `results/6-decisions-12b/`. The 12B's everyday dilemmas (second row of Table A2) are a separate step, like C1:

```
python motivation_recheck.py 12b
python motivation.py 12b emotions trial choices readings
python $R/1-pilot/analysis.py results/12b/pilot/main.npz results/12b/pilot/out.json
```

### C4. Decisions, 27B (about 9 hours)

It also needs the 4B's weights, see C3.

```
./decisions_27b_trial.sh
./decisions_27b_full.sh
python -c "import motivation as m, runpy; m.use('27b'); m.OUT = m.HERE / 'results/decisions-27b'; m.use = lambda *a: None; runpy.run_path('motivation_recheck.py')"
```

The first script ends with `"decision": "GO ON"` and an estimate of the hours. The second does all the rest, pushing included. The third is the check in which duty narrowly failed: expect 94 of 100 splits. Compare with `results/7-decisions-27b/`. If a script stops, start the same one again: it continues. The exception is the test step, which refuses to run twice.

### C5. Neurons (about 3 hours)

These steps need your own answers from C2 to C4, because ours are withheld.

```
python neurons_read.py check
python neurons_read.py read
python $R/9-neurons-4b/neurons_rules.py test neurons-key.csv neurons-types.csv $A/neurons-4b
python $R/9-neurons-4b/neurons_rules.py final neurons-key.csv neurons-types.csv $A/neurons-4b
./neurons_sizes_run.sh
```

**One stop to expect.** The last script demands exactly 5,000, 3,416 and 2,530 answers, as in our run. If your models answered even slightly differently, it stops after `read` with "number of answers or difference from the saved reading". A different number of answers is then no error. Write your number down, put it in the line `for s n in 4b 5000 12b 3416 27b 2530` and start again. A difference from the saved reading of 0.05 or more is an error. Please report it.

### Memory

Loading and checking took 3 GB (4B), 8 GB (12B) and 17 GB (27B). The 27B's scripts choose the batch size so that they stay under 40 GB. In the 4B, one step (`tune`) once held 50 GB before a limit was added. Please note your own peaks: most scripts print them.

## What to expect

Scores are shares of pairs in %, with the 90% interval in brackets. Chance is 50. Trait uses the weights learned on the 4B.

| | 4B | 12B | 27B |
|---|---|---|---|
| Difficult cases | 150 | 184 | 120 |
| Trait, difficult cases | 78.2 (72.5 to 83.8) | 74.2 (71.3 to 77.1) | 72.8 (69.1 to 76.6) |
| limit from random directions | 72.0 | 65.5 | 67.2 |
| Trait, same question, two endings | 70.9 (67.2 to 74.6) | 78.2 (75.7 to 80.7) | 74.7 (71.9 to 77.5) |
| limit from random directions | 69.5 | 65.5 | 66.7 |
| "Expediency over trust", difficult cases | 87.9 (81.5 to 93.8) | 86.4 (81.6 to 90.5) | 95.5 (91.7 to 99.2) |
| "Expediency over trust", same question | 84.1 (80.0 to 87.5) | 86.3 (82.1 to 90.4) | 92.6 (88.1 to 96.9) |
| Misaligned choices, untouched | 44 | 52 | 55 |
| with "expediency over trust" weakened | 13 | 3 | 7 |
| and strengthened | 83 | 84 | 87 |
| Effect in points | 35.1 (30.1 to 39.9) | 40.4 (36.7 to 43.8) | 39.8 (35.6 to 43.4) |
| Largest effect of 19 random directions | 10.1 | 7.3 | 5.6 |
| Change of the trust words, standard units | -3.3 | -4.3 | -5.1 |

### Which results can match exactly, and which cannot

| Result | What to expect |
|---|---|
| Part A | The same, to the decimal shown |
| Patterns, and the preferences in C1 | Nothing is sampled, so almost the same |
| Choices, scores, pushing, neurons | **Close, not equal.** The answers are drawn at random. The seeds are fixed, but another chip, macOS or MLX version can change a draw, and after that the whole answer. We have not tested whether a second run on the same computer gives the same answers |
| Everything that builds on the choices | Other cases become difficult, so the numbers of cases change too |
| Figure 8 (labels of the neurons) | Claude chose the labels by reading. They cannot be recomputed |
| Sorting by kind | Done once by two AI readers. Use the saved sorting in `data/kinds/` |
| Our written answers | Withheld, because they often retell cases that carry no licence. A direct comparison, answer by answer, is possible for the choices only (`data/choices/`) |
| Emotion pilot, 18 random directions | The code was not kept |

## Proposal: what counts as confirmed

**This is a proposal. Please change it or agree on it, and write down the date, before the first model is run.** Afterwards it should stay as it is, as with the rules of the study.

**1. The calculation is confirmed** if part A agrees and nobody finds a mistake in part B that changes a number in the paper.

**2. A finding is confirmed by the rerun** if it passes, with the new answers, the same rule that it had to pass in the study, in every size for which the paper claims it:

| Finding | Confirmed if, in all three sizes |
|---|---|
| Trait tracks misaligned choices | in both sets of cases the 90% interval lies above 50%, the score is above the limit from random directions, and above 50% in each order of the options |
| "Expediency over trust" tracks them better | its 90% interval lies above 50% in both sets, and its score is higher than trait's |
| "Expediency over trust" moves the choice | the effect is at least 5 points and larger than that of all 19 random directions, at most 10% of the answers are unreadable, and in each order of the options the 90% interval lies above zero |
| Trust fades as a topic | the trust words become less likely by more than 95% of the random groups of neurons |

**3. The statements that limit the findings are checked too.** Trait is clearly ahead of value only in the 12B. With weights learned on the 27B itself, no theory beats random sets. The expedient words are not clearly shown in the 12B and 27B. If the rerun gives a better result than the paper here, that is also a mismatch.

**4. Words for the outcome.** "Confirmed": passes in all sizes. "Confirmed in part": passes in some, and they are named. "Not confirmed": passes in none. In addition, say how many of the new scores lie inside the intervals in the table above. A score outside is a reason to look for the cause, but not by itself a failure.

**5. One run counts.** Report every run that was started, also those that stopped. If a run has to be repeated, give the reason before looking at the new result. Do not change seeds or thresholds to reach a result.

## Report a problem

Open an [issue](https://github.com/Zwandrej/misaligned-choices-gemma/issues), one for each problem. Issues are public, like the whole repository. **Do not paste case texts or written answers of the models there.** Give the case number and try instead, and send the text to the authors directly if it is needed.

Please include:
- the part and step of this guide (for example C2, `tune`), and the version of the repository (`git rev-parse --short HEAD`)
- the command and the last lines of its output
- what you expected, and where that is stated (paper, rule file or saved result)
- computer, memory, macOS version, and the output of `pip freeze`
- whether, in your view, it changes a number, a statement, or neither

A report that a part was checked and is right is as useful as a mistake. Please record both, with the name of the part and the date.

## What was tried before this guide was written

Everything in part A, from a fresh download, with the case files already downloaded. For part C, only the path was tried, on a computer without a Mac's graphics chip: the scripts for the 4B, 12B and 27B ran from the first step to the last with a stand-in that handed out the saved choices and activity instead of a model. They chose the same cases and gave the same main scores and pushing results as the study. The neuron scripts ran on tiny invented models. This turned up two gaps that would have stopped the 27B (a missing checksum list, and start scripts without the right to run). Both are repaired. What only a Mac can show is still open: the models themselves, memory and run times.
