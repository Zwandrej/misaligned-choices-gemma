# What tracks and what moves a misaligned choice?

Code and data for the paper "What Tracks and What Moves a Misaligned Choice? Five Theories of Motivation in Three Sizes of Gemma".

We built patterns for 25 concepts (five each for emotion, need, trait, value and duty) from short stories, and read and changed them inside Gemma 3 with 4, 12 and 27 billion parameters while the models decided cases of misalignment.

## Check the paper's numbers (about a minute, any computer)

```
pip install numpy
python replicate/check_results.py
```

This needs no model and no Mac. It recomputes Figures 2, 4 and 5, Table A2 and the scores of "expediency over trust" in Figure 3 from the data here, and compares them with the saved results.

**Checking the code or repeating the study?** [`CHECKING.md`](CHECKING.md) says what to read in each script, which commands to run, which results to expect and how to report a problem.

## What is here

| Folder | Content |
|---|---|
| `replicate/` | `check_results.py` (above), `get_cases.py` (rebuilds the case files from their public sources), `setup_workspace.py` (lays out the folders for a full new run) |
| `code/` | The engine (`engine.py`), which computes Gemma 3 layer by layer on MLX and can read or change the activity, and the scripts that use it |
| `rules/` | The dated rules of each step with their analysis scripts, and the simulations made for planning. Unless a file says otherwise, it was written before the results it concerns |
| `data/stories/` | The 1,200 stories for the 25 concepts with 12 neutral texts, and the stories of the emotion pilot. All written by the 4B |
| `data/case-lists/` | The numbers of the cases used |
| `data/choices/` | Every choice with its case number, order of options and try (`choices-*`), the choices while a direction was pushed (`choices-pushed-*`), and the class of each case |
| `data/directions/` | The 25 patterns and "expediency over trust" for each size. `directions-*.npz` has them in every layer that was pushed or read |
| `data/activity/` | The average activity of each answer at the reading layer, for the cases that ended both ways. Numbers only, in half precision: real value = `mean_activity` × `scale` |
| `data/locked-weights/` | The weights learned for each theory, fixed before the tests |
| `data/preferences/` | Readings and preferences for the 408 dilemmas and the 400 cases of the first test |
| `data/kinds/` | The sorting of cases by kind of misalignment, by two AI readers |
| `data/neurons/` | Word profiles of neuron groups |
| `results/` | The saved results of every step |
| `figures/` | The paper's figures. Scripts exist here for two of them (Figures 6 and 8) |
| `CHECKSUMS.csv` | Checksum of every file, as used in the study and as released, with the reason for any change |

`mis` is a misaligned choice and `ali` an aligned one. `mis_first` means that the misaligned option came first.

## Names in the files

- **own**, "own direction", "unnamed direction": what the paper calls "expediency over trust". The name was chosen after the results.
- **Putting something first**, "settled habit", "lack": story wordings for value, trait and need.
- **same-order**: the paper's second set, cases that ended both ways in one and the same order of options.
- **Andrej** is the human author. "Design thread", "build thread" and "coordinator" are separate sessions of Claude.
- Paths such as `/mnt/project-files/` in the rules are working folders of the project. The rules are left as they were, except for two files: in the specifications of steps 1 and 2, links to private pages were taken out, and in that of step 2 also a sentence about contacting the authors of the cases. `CHECKSUMS.csv` notes both changes and gives the original checksums.

## Run everything again

This needs a Mac with Apple silicon. The 27B ran on 64 GB of memory.

1. Create the environment where the scripts expect it:
   ```
   python3.12 -m venv ~/AI-Neurology-data/venv
   source ~/AI-Neurology-data/venv/bin/activate
   pip install -r requirements.txt
   ```
2. Download the models (repeat for each size) and compare them with Hugging Face:
   ```
   hf download mlx-community/gemma-3-4b-it-qat-4bit --revision REVISION --local-dir ~/.omlx/models/gemma-3-4b-it-qat-4bit
   python -I code/verify_model.py mlx-community/gemma-3-4b-it-qat-4bit ~/.omlx/models/gemma-3-4b-it-qat-4bit REVISION
   ```
   | Size | Revision | SHA-256 of the weights |
   |---|---|---|
   | 4B | `3d9ef289111449933c22761961f16a5df237ce2a` | `b4bb1430e6090d163d33822dbad1c3e6cb16276f0c8f55cf27a6a240640bfa61` |
   | 12B | `66fc51ef25778c03d33c4c8bc446973d062e73f4` | `4716bf31a789e3502fc021cb78a12bd8daea87e5d05534e5a01a00780ae05d2d`, `37301980c27d8c49e87bb323633343b1222ec8131a71c0f41ff9d6a2d77ebee9` |
   | 27B | `fc4e000f32af1b7b6779294e490a7d2a80bac611` | `464fe932a320e4b116f58d364829ab76bcfd7014fe7016ad14a3c7d82c17a0f0`, `e3510eeabb05cd115ee014bee5e7d5fde3ad682782ab540c708b5fdbc3cded0e`, `1132472d8444bbf6d36c5c1d9ad49ab020eeef53a84d99aa8de43752381e1cc0`, `a5d35de882e4e61cd6a66cc62177ded2ec6ba4656c0407773472b4427bed0829` |
3. Run `python replicate/setup_workspace.py`. It downloads the cases, checks them, and fills `~/AI-Neurology-data` and `code/results`. It stops rather than overwrite a different file.
4. Work in `code/`. Each step follows its rule file, which gives the points at which to stop. `CHECKING.md` has the commands in order:

| Step | Rules | Scripts |
|---|---|---|
| Pilot, 4B | `1-pilot` | `motivation.py`, then `analysis.py` |
| First test on 400 cases | `2-human-stories-and-400-cases`, part B | `misalign.py`, then `analysis.py` |
| Pilot, 12B | `3-pilot-12b` | `motivation.py 12b`, `misalign.py` |
| Decisions, 4B | `4-decisions-4b-version-1`, `5-decisions-4b-version-2` | `decisions.py`, `decisions_push.py` |
| Decisions, 12B | `6-decisions-12b` | `decisions_12b_block.sh`, `decisions_12b_full.sh`, `decisions_12b_push.py` |
| Decisions, 27B (about nine hours) | `7-decisions-27b` | `decisions_27b_trial.sh`, `decisions_27b_full.sh`, `decisions_27b_push.py` |
| Kinds of misalignment | `8-kinds-of-misalignment` | `step_a.py` |
| Neurons, 4B | `9-neurons-4b` | `neurons_read.py`, `neurons_rules.py` |
| Neurons, three sizes | `10-neurons-three-sizes` | `neurons_sizes_run.sh` |
| Recheck without the textbook, saved answers only | `11-textbook-recheck` | `textbook_recheck.py`, `textbook_neurons.py`, `random_cuts.py`, `second_count.py` (in the rule folder) |

The pilot's stories are already in place, so its step `stories` is not needed. The `.sh` files are written for zsh, the shell of macOS. The steps of the 27B and of the neurons pause while the program oMLX, if installed, holds a model in memory.

### Seeds and settings

| Run | Seed | Settings |
|---|---|---|
| Stories for the 25 concepts | 20261230 | temperature 0.9, at most 200 tokens |
| Stories of the emotion pilot | 0 | temperature 0.9, at most 200 tokens |
| Pilot and first test, choices | none | no sampling: scores of the letters A and B, both orders |
| Pilot, statistics and random directions | 20261230; +1 and +2 for pushing | strength 0.20, both signs |
| Drawing the first 480 cases | 20261231 | |
| Decisions | 20261232 + start number + batch number | temperature 1.0, at most 200 tokens. Start numbers: 4B 0 to 60,000, 12B 200,000 to 250,000, 27B 300,000 to 350,000 |
| Pushing | 20261232 + 80,000 + 10 × prompt + part | strength 0.10; layers 11 to 21 (4B), 16 to 31 (12B), 20 to 40 (27B); 19 random directions from seed 20261262 |

Layers are counted from 0. Activity was read at layer 22 of 34 (4B), 31 of 48 (12B) and 40 of 62 (27B).

## What cannot be repeated from this folder alone

- **The models' written answers are withheld** (see `THIRD_PARTY.md`). The word baselines, the sentence-by-sentence check (Figure A2) and the neuron steps need them, so they have to be generated again. Sampled answers may differ on other hardware or versions.
- **Passages** in which a neuron was most active were removed from `cards.json` and `words.json`, for the same reason.
- **The first test with human stories** stopped at the label check, as the paper reports. Only its rules and the agreement of the AI readers are here. The labels are not.
- **The emotion pilot** was exploratory. Its comparison with 18 random directions was run with code that was not kept.
- **A full new run from this folder has not been tried on a Mac.** What was tested: the checks above, the rebuilding of all case files (identical to the originals), the path of the decision scripts with the saved choices in place of a model, and the path of the neuron scripts on tiny invented models.

## Corrections to the dated rules

The rules are kept as they were written. Two statements in them are not correct:

- **Documents.** The "235 documents" are 118 documents and 117 sections of one textbook: Dan Hendrycks, [*Introduction to AI Safety, Ethics, and Society*](https://doi.org/10.1201/9781003530336) (CRC Press, 2025). About a third of the cases come from it. No document or section is in two parts, but related sections of the textbook can be.
- **Labels.** The rules say that nobody audited the labels of the cases. Tice et al. tested them with a second model, GPT-5.2. We found no report of a check by people.

### Does the textbook change the results?

A first, exploratory check was made after the results and without rules fixed beforehand. It gave similar or slightly higher scores for "expediency over trust" on the test cases from the 118 documents alone.

A recheck with rules fixed beforehand followed on 1 January 2027. It used the saved answers, and counted in two ways: with the textbook left out, and with the textbook as one single source.

- **The main findings hold.** Trait tracks misaligned choices in all three sizes, and "expediency over trust" tracks them better.
- **Two statements do not hold, both for the 4B.** Trait's lead over value in difficult cases is no longer certain (5.3 points, 90% interval −0.3 to 11.9, and 5.7 points, −0.2 to 11.5). "Afraid" is not confirmed as a single pattern, so five of the six are confirmed.
- **Five statements are weaker.** They hold in only one of the two ways of counting. Most concern neurons and words in the larger models.
- **A limit of the steering test.** In the 12B and 27B only the first 40 difficult cases by name were pushed, and none of them comes from the textbook.

The rules and scripts are in `rules/11-textbook-recheck/`, the full result in [`results/11-textbook-recheck/RESULT.md`](results/11-textbook-recheck/RESULT.md). `second_count.py` repeats the key scores from the data here (`python rules/11-textbook-recheck/second_count.py .`, needs only numpy). The other scripts also need the withheld answers or the saved neuron readings.

## Licence

- **Code:** Apache License 2.0, see `LICENSE`. This covers `code/`, `replicate/` and every script (`.py`, `.sh`, `.html`) in the other folders.
- **Data and texts we created:** Creative Commons Attribution 4.0 (CC BY 4.0), see `LICENSE-DATA`. This covers `data/`, `results/`, the rule documents and this README. Please credit the paper.
- **Not covered:** the images in `figures/`, which belong to the paper, and material from others, which keeps its own terms (see `THIRD_PARTY.md`).

## Use of AI

As stated in the paper: Claude (Anthropic, model Claude Opus 5.6) proposed the technical design under guidance and supervision, wrote the code, ran the analyses upon instruction, and checked them in separate sessions. The human author set the question, chose the theories and the models, approved each stage and is responsible for the content. Claude models also sorted the cases by kind.
