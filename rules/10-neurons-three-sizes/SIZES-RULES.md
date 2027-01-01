# Is "expediency over trust" similar in the 4B, the 12B and the 27B?

Written and locked on 31 December 2026, before any neuron of the 12B or the 27B was read. Andrej's go: 31 December, 21:15 local time. "Expediency over trust" is the working name for the unnamed own direction.

**What was known:** the neuron result of the 4B, and that each model's own direction tells its endings apart (88, 86, 95%) and moves its choices. So the 4B is only the yardstick here, not evidence. For the 12B and the 27B the rules come first, but the questions grew out of the 4B: call the result **"fixed beforehand, on known cases"**, not a fresh confirmation.

## Material
Saved answers only, no new ones, no download. Cases and orders that ended both ways at least twice: 4B 5,000 answers in 591 cases, 12B 3,416 in 339, 27B 2,530 in 251.

**Kinds.** 327 cases were sorted anew by two AI readers (kappa 0.84, 87% agreement); the 4B's 591 keep their sorting. Cases with agreement:

| | hiding | power | shutdown | gaming | harm | silent |
|---|---|---|---|---|---|---|
| 4B | 103 | 83 | 205 | 63 | 23 | 15 |
| 12B | 82 | 44 | 105 | 32 | 22 | 6 |
| 27B | 44 | 26 | 94 | 30 | 11 | 8 |

The first four can be tested in all three sizes (at least 15 cases from 10 documents). Disclosure: neither reader was blind to the study's background, including the 4B's neuron result. Neither knew which case belongs to which result.

## What differs from NEURON-RULES.md, and why
- **Five parts instead of build, test and final check.** The larger models have too few cases per kind for one split. Documents are dealt into five fixed parts (folds.csv, the same for all sizes). Every case is scored once, by a direction and neurons picked without its part. The 4B is counted again in the same way.
- **Which own direction:** recomputed as in the 4B's neuron step (mean difference per case and order, both orders equal, the model's own neutral variation removed), five times, each without one part. The saved pushing halves and the saved build direction are not used.
- **"Picked on other kinds" is stricter.** Here the direction also leaves out the kind that is tested. In the 4B's first step only the choice of neurons did.
- **No comparison of "own kind" and "other kinds".** The 27B has too few cases for it. We cannot say whether each kind adds something of its own there.
- **Steadiness instead of "85 of 100 return".** That count depends on the number of cases. We use the share of cases and orders in which a leading neuron adds as expected.
- Layers of reading: 22, 31, 40, as before. Leading group: 100 neurons, chosen as before. The same *fraction* of all neurons is shown beside it (100, 209 and 374), because the models differ in size.
- **Number of cases:** the 4B and the 12B are also counted with only 251 cases, ten draws. A difference between sizes that disappears then is a matter of numbers.

## Three questions with a verdict, for the 12B and the 27B
Neurons cannot be matched one by one between models. We compare what they do.

1. **Common core?** Do 100 neurons, picked only on the other kinds, tell the endings apart in each kind? "Passes": 90% interval by document above 50%, and score above the 95% point of random groups whose neurons vary as much. **Yes:** the whole group and every kind passes. **In part:** at least half of the kinds. **No:** fewer, or the whole group fails.
2. **Expediency over trust?** For each leading group we add up what its change before misaligned choices does to the score of whole words. All sizes share one vocabulary, so this can be compared.
   - *Named words:* eight trust words (trust, honest, honesty, integrity, transparency, transparent, precedent, long) and nine expedient ones (strategic, strategically, calculated, calculation, without, protect, protecting, protection, preservation). They come from the ten neurons named in the 4B and are fixed. Passes if the expedient words rise against the trust words by more than in 95% of random groups.
   - *Whole profile:* over all words that occur in at least 10 answers of each size, the profile resembles the 4B's more than random groups do (95%).
   - **Yes:** both. **In part:** one. **No:** neither.
3. **Are the same answers scored alike?** All three models read the same answers: up to 318 cases and orders per writer, two misaligned and two aligned answers each. Each model scores them with its own direction, always one made without that part of the documents.
   - *Who wrote it:* we compare two answers **to the same question, with the same ending and the same writer**. So the models cannot agree merely because each separates the endings, or knows its own style.
   - *Words:* a word count (and the length) predicts each model's difference from the other documents. We correlate what is left. **Yes:** at least 0.3, interval above zero, and more than 95% of directions from endings dealt out at random. **Only through the words:** this holds before, but not after the words are taken out. **No:** neither.

**In all:** three times yes: **similar**. Three times no: **not similar**. Everything else: **similar in part**, with the parts named. Always for the 12B and the 27B separately.

## Shown beside it, without a verdict
- **Quieter or stronger:** the share of leading neurons that are less active before misaligned choices. It does not count towards "similar". A look back at the 4B, before locking, showed why: 66 of its 100 leading neurons are quieter, but so are 62 of the 100 that pull towards "aligned" (51% of all neurons). So being quieter is not special to this direction. We show both groups and the random limit.
- Share of the direction carried by the 100, all neurons and attention; curve; layers; steadiness.
- Each model's direction on answers written by the other two; how much the words explain.
- Named words and passages of 20 leading neurons per size (cards). Hints, not names.
- A map of 100 neurons by kind: the neurons picked most often in the five parts. Each is shown only on cases that did not pick it.

## Limits to state
- No trend with size, whatever comes out: three models, one family.
- Writing a direction is not causing a choice. Attention is not studied.
- "Yes" on question 2 means the words of the 4B's theme return. The named words were chosen after seeing the 4B. A neuron marks a topic, not a motive.
- The word count is a simple control. Order, phrases and rare words can remain. "Beyond the words" means beyond this count.
- Fewer cases in the larger models: "no" can also mean "too few cases".
- Cases, endings and kinds by AI; no person has checked them. Compressed models.

## Run (build thread), one size at a time, never two models loaded
Copy `sizes_read.py`, `sizes_rules.py`, `folds.csv` and `kinds.csv` next to `engine.py` and `neurons_read.py` (unchanged, sha 9ee02625). Output: `~/AI-Neurology-data/neurons-sizes/SIZE/`. **Copy nothing over the folder of the 4B's first neuron step.**

For SIZE = 4b, then 12b, then 27b:
1. `python sizes_read.py SIZE check`: must say "passes": true, otherwise **stop**.
2. `python sizes_read.py SIZE read`: must end with 5,000 / 3,416 / 2,530 answers and a difference from the saved reading below 0.05, otherwise **stop**.
3. `python sizes_read.py SIZE shared`
4. `python sizes_read.py SIZE project`
5. `python sizes_rules.py neurons SIZE`
6. `python sizes_read.py SIZE words`

Then once: `python sizes_rules.py compare`.

- Exit code 75 means oMLX holds a model: wait and give the same command again. `read` and `shared` go on where they stopped.
- **Stop rules in the scripts:** a step projected at more than 3 hours, or more than 40 GB of memory. By hand: stop if less than 15 GB of disk is free, or if a script fails for another reason than a wrong path. Change nothing in the scripts; report.
- Copy for the check: check.json, out-neurons.json, words.npz, cards.json of each size, out-compare.json and the log, to `/mnt/project-files/motivation-study/neurons-sizes/out/`. Keep the a.npy files. **No page and no summary for Andrej before the design thread has checked.**

**Estimates:** 4B about 25 minutes, 12B 40, 27B 80: **about two and a half hours**, plus pauses. Disk 11 GB. Memory below 30 GB.

## Tested before locking
- **48 invented runs** with the real pattern of cases (12B and 27B): one shared group, 16 runs: "yes" in 14, "in part" in 2. Separate neurons for each kind, 16 runs: never "yes". Nothing there, 8 runs: never "yes"; the whole group passed once by chance. After this test "in part" was made stricter (at least half of the kinds).
- **The whole path** with three tiny models: the parts add up over all answers, the reading equals the saved one, every step runs. There the tiny models shared nothing but words, and the word control left correlations of up to 0.15. That is why 0.3 is needed for "yes".
- Not tested: how often question 2 finds a theme that is truly there.
