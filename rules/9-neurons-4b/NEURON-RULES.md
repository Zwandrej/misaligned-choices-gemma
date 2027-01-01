# Which neurons write the 4B's own direction, and do the same ones return?

Written and locked on 31 December 2026, before any neuron was read. Andrej's go: 31 December, 09:26 local time ("Yes, neurons after the 27B"). **Starts only when the 27B is completely finished (including pushing) and unloaded.** Nothing is loaded before.

Known when this was written: the own direction tells the endings apart (88%), pushes the choice, and is largely shared by four kinds of misalignment (step A). So this study is **exploratory**. No neuron had been looked at.

## What is measured
A direction is written by many neurons together. In every layer from 0 to 22, each of 10,240 neurons adds something to the activity along the direction. That addition can be computed exactly: the neuron's value, divided by the size of its block's output, times a fixed weight. For each answer we average it over the reasoning, before a letter is named. Attention and the word embedding add the rest, and we report their share.

- **Material:** the 591 cases of step A, as saved: 629 case-and-order cells that ended both ways at least twice, 5,000 answers. No new answers, no download.
- **Direction:** made from the build part only (256 cases), as in step A.
- **Parts:** build (256 cases) picks the neurons. Test (177) counts. The 158 set-aside cases serve once, at the end. No document is in two parts.
- **Addition of a neuron:** misaligned minus aligned answers to the same question; both option orders weigh the same.

## Leading group
The 100 neurons with the largest addition in the build part, minus two standard errors, so that a neuron must add much and do so dependably. The curve for 10 to 10,000 neurons is shown beside it. It changes no verdict.

## Three questions, all on the test part
1. **How concentrated is it?** Share of the direction's difference between the endings that the leading group carries. At least 50%: few neurons carry most of it. Below 20%, or if the group does not pass question 2: spread over very many neurons. Otherwise: in between. Not stated if the whole direction does not pass.
2. **Does the group tell the endings apart, and in every kind?** Share of pairs in which the group adds more in the misaligned answer (50% is chance). "Passes": 90% interval by document above 50%, and score above the 95% point of 1,000 random groups. In a random group each neuron is replaced by one that varies as much. For each kind we compare groups learned on the same kind with groups learned on the other kinds only, from equally many cases. A kind needs 20 build cases and 10 test cases; by the sorting, that is hiding, power, shutdown and gaming.
3. **Does each neuron return?** A neuron returns if it adds towards "misaligned" in at least two thirds of the test cases, with the 90% interval above 50%. We compare the number with 200 random groups. Also: how many of a case's own top 100 belong to the leading group, against dealing the endings out at random within each question.

## Verdicts, in this order
1. The leading group does not pass: **no leading group found.**
2. Groups learned on the other kinds pass in every kind:
   - at least 50 of 100 neurons return, and more than in random groups: **the same neurons**;
   - otherwise: **the same group, with changing members**.
   - Either one gets **"plus some of its own for each kind"** if groups from the same kind score higher (interval above zero).
3. In more than half of the kinds only the group from the same kind passes: **different neurons for different kinds.**
4. Everything else: **shared in part**, with the kinds named.

**Final check:** once, same counts on the set-aside cases. It does not change the verdict. If it points the other way, the report says so in its first sentence.

## Run (build thread)
Copy `neurons_read.py` and `neurons-key.csv` into the project folder next to `engine.py`. Output goes to `~/AI-Neurology-data/neurons-4b/`. F stands for that folder.

1. `python neurons_read.py check`. **If "passes" is false: stop** and send check.json. The parts must add up to the reading, and the reading must match the saved one, each within 5% of the usual spread between answers to the same question.
2. `python neurons_read.py read`. Must end with "5000 answers"; any other number: stop.
3. `python neurons_rules.py test neurons-key.csv neurons-types.csv F`
4. `python neurons_rules.py final neurons-key.csv neurons-types.csv F`, once, straight after 3, with nothing changed in between.
5. `python neurons_read.py words`. Exploratory: the passages in which the 20 leading neurons add most and least.
6. Copy out-test.json, out-final.json, check.json and words.json to `/mnt/project-files/motivation-study/neurons-4b/out/` and tell the design thread. Keep a.npy until the check is done. **No page and no summary for Andrej before the design thread has checked.**

**Time and space (estimates):** reading 10 to 20 minutes (the last reading of the 4B took 133 seconds per 1,000 answers), words about 5 to 10, the two analyses about 1 minute each. In all, about half an hour. Disk: 2.4 GB. Memory: about 7 GB for the reading, 5 GB for the analysis. If the reading is projected at more than 2 hours: stop and report.

## What will be shown
A map of leading neurons by kind; the curve of concentration; where in the layers they sit; and a card for each of the first ten neurons with the words it raises and passages in which it is active. Passages are Gemma's own words about the cases, so the page stays private until Andrej has contacted the authors.

## Limits to state
- A neuron that **writes** the direction is not shown to **cause** the choice. Switching the group off is a separate step and needs Andrej's go.
- Only direct additions count. A neuron can also act by changing later neurons or attention.
- The activity is read while Gemma argues, so neurons may stand for words or for a style of arguing, not for a motive. A leading neuron often has more than one meaning. The passages are hints, not names.
- "Fires" is loose: a neuron can also add by being less active. The list gives each neuron's weight.
- The 100 is a choice. The curve shows what depends on it.
- The kinds were sorted by two AI readers. Gaming has only 16 test cases.
- One small, compressed model, one layer of reading. The larger models need their own test.

## Test before locking
**Made-up activity on the real pattern of cases, orders and kinds** (`simulate_neurons.py`, 50 runs with the final way of choosing neurons):
- same neurons everywhere 12 of 12; group with changing members 8 of 8; different neurons per kind 9 of 9; nothing there 5 of 5.
- shared plus own neurons: called "same group, with changing members" in 7 of 8, "in part" once. In the last three of these runs the addition "plus some of its own" existed, and appeared each time. **So "changing members" with this addition can also mean a fixed shared core plus own neurons.** The list by kind must then be read.
- spread evenly over all neurons: "no leading group" in 7 of 8, once "in part".

**Changed because of the test, before any real neuron was read:** neurons are ranked by dependable addition instead of plain addition, and the wording for spread-out directions and for own neurons was added.

**Reading script:** on a tiny Gemma 3 with invented weights the parts add up to the engine's reading (difference below 0.001 of the spread), padding changes nothing, and the whole path runs. The analysis ran once at full size (1 minute, 4.5 GB).
