# Run specification: round 1 and the 400 cases

Version 1.0, 30 December 2026. Written before any human passage or misalignment case was drawn, labelled or read by Gemma.
Plan: (private working page, not released). Instruction approved by Andrej on 30 December 2026: (private working page, not released)

**Two separate questions.**
- Part A: do the 25 existing patterns recognise motives in human writing, and does Gemma write duty less recognisably than the other motives?
- Part B: does the order of the five theories change when an AI is the one tempted?

**Never changes:** the pilot's stories, patterns, results and code outputs. Nothing here is merged into them. Model: `gemma-3-4b-it-qat-4bit`, layer index 22. No model downloads.

## Files

| File | Use |
|---|---|
| `instruction.txt` | approved text, `{MOTIVES}` is filled by `prepare.py` |
| `sources.csv` | the 40 stories: A out of copyright, B freely readable on the publisher's, prize's or translator's own page, C library |
| `gemma-sample.csv` | 100 pilot stories (15 of them for Andrej's check) and 10 practice stories, drawn by seed. Stories Andrej was shown are left out |
| `prepare.py` | cuts passages, writes prompts, labelling files and the form, reads answers (`parse`) |
| `form-template.html` | becomes `form.html` |
| `round1_analysis.py` | complete analysis of part A |
| `misalign_prepare.py` | draws the cases of part B |
| `SHA256SUMS` | check first, copy into the results, note the start time |

Working folder: `~/AI-Neurology-data/round-1/` for texts, passages, labels and `key.csv`. Protected texts are never published, put in the OneDrive folder or quoted in a report. Results without story text go in `results/round-1/`.

A bug may be fixed. Log it, keep the old output and report it. No rule, threshold, prompt or seed changes after the first study passage is labelled.

---

# Part A

## A1. Get the texts

Save the body of each A and B story as `<file>.txt`, unedited: no title, author, notes or page furniture, a blank line between paragraphs.
- Open B pages in the browser like a reader would. If a page asks for payment or sign-in, do not work around it: treat the story as C and report it.
- Do not use the doubtful copies the site links to. C stories are not fetched now.
- Practice stories, from Project Gutenberg, in `practice/`: Joyce "Eveline" and "Counterparts" (Dubliners), Chopin "Desiree's Baby" and "A Pair of Silk Stockings", O. Henry "The Gift of the Magi".

Run `prepare.py cut`. It takes up to six passages of 100 to 150 words per story, one from each equal part, at a random place. It runs once. Expect at most 108 human passages, plus 100 by Gemma.

## A2. Drop what Gemma knows by heart (Gemma, before Qwen is loaded)

For every human passage: give Gemma the first half of its words as plain text (no chat template), temperature 0, 100 new tokens. Compare with the second half, lower case, punctuation removed. If 12 or more consecutive words agree anywhere, the passage is recited. Write the ids to `recited.json` (a JSON list, `[]` if none). **Take no pattern readings in this step.**

Then run `prepare.py package`, and unload Gemma.

## A3. Andrej's check comes first

Give Andrej `form.html` (30 passages, one sitting). It holds no source, requested motive or model answer. It uses pull-down menus, needs no typing and keeps the answers if they pause. Serve it from the explorer on localhost (for example `/round1`) with a `POST /round1-answers` that writes the body to `~/AI-Neurology-data/round-1/andrej-check30.json` and never overwrites an earlier file. Then nothing has to be copied by hand. If the POST fails or the page is opened as a file, it downloads `andrej-check30.json` instead.
**No model labels these 30 passages until that file has arrived.** The other passages may be labelled meanwhile, but nobody reports any label or count before then. Do not post `key.csv`, `gemma-sample.csv` or this folder to Andrej before they finish.

If a check passage was recited it stays in the form, but `round1_analysis.py` leaves it out.

## A4. Practice, then lock

Both models label the 20 practice passages once in each order. This tests the format only. Labels are not judged against the requested motive.
- If more than 1 of Qwen's 40 answers does not fit the form with thinking on, switch thinking off, repeat once, and keep it off.
- If it still fails, stop and report. A change to the instruction needs Andrej's approval.

## A5. Labelling

**Qwen** (`Qwen4-35B-A3B-oQ4e-mtp`, revision b2ba2a33a33b9885ec2795ad418bcf54735499d1, oMLX 0.8.9). Andrej allowed loading it and using the stored key. Keep the key in memory only, never in a file or log.
- One request at a time, one passage per request, no memory between them. The only message is `qwen_prompt(text, order)`, as the user turn, no system prompt.
- Set explicitly, because the saved defaults differ: temperature 0, top_p 1, top_k 1, seed 20261231, max_tokens 6000 with thinking, 200 without. Thinking on, unless A4 switched it off.
- Pass 1 uses order 1, pass 2 order 2.
- Read answers with `parse`. If it returns None, ask once more with seed 20261232. If that fails too, the label is `none`. Count these.
- Repeat pass 1 for the first 20 study passages by id, in identical form, and report how many motives stay the same. These repeats are not used otherwise.
- Unload Qwen when done.

**Claude.** Two fresh sessions, one per pass. Each gets only `claude/pass-N/instruction.txt` and the `part-*.md` files, and returns one JSON line per passage with its id. It opens nothing else: no project memory, plan, results, key or other pass. It judges each passage on its own and does not balance the counts. Same reading rule for bad answers. Known difference from Qwen: it sees up to 40 passages in one file. The 30 check passages are not in these parts. They are in `claude-after-check/` and go to the same two sessions once Andrej's file is there. Delete the copies of the passages from the shared folder after the analysis.

Write `labels.csv` (columns in `round1_analysis.py`), with `andrej` filled for the 30.

## A6. Check the labels, before Gemma reads anything

Run `round1_analysis.py labels`. The rules in it:
- A model's label counts only if both of its passes name the same motive, otherwise it is "none".
- Labels are usable if the models agree at kappa 0.60 or more over all passages, and each matches Andrej on at least 20 of 30 motives (in proportion if some were recited).
- **If not usable:** stop part A and report. No pattern comparison.
- A theory needs 10 agreed human passages. If one has fewer, report which, **and stop before A7.** Andrej then decides: add library stories (group C, in the order of `sources.csv`, same rules, their own cut), or go on and report that theory as "too few passages".

**Gemma's own stories.** Recognised = both models name the requested motive. Reported per theory, out of 20. "Gemma writes duty less recognisably" is stated only if duty lies below the average of the other four with one-sided p < 0.05 by shuffling. The claim is about AI readers, not people. This result does not depend on A7.

## A7. Do the patterns recognise the motives?

Gemma reads every remaining passage as plain text, as the pilot did with its stories (`Explorer.pooled`, from token 50 on), layer index 22.
- `R` for human passages: subtract the mean of all human passages in the study (labels play no part), remove the neutral components, cosine with the 25 pilot patterns.
- `R` for the 100 Gemma stories: use patterns and centre rebuilt from the other 1,100 stories, so no story meets a pattern it helped to build.
- `W`: the same passages scored by `Words.score`; for Gemma's stories again without the 100.

Run `round1_analysis.py patterns` once. For each passage it asks how high its own motive's pattern ranks it among the passages of the other four theories: 0.5 is chance, 1 is perfect. Whole stories are redrawn for the intervals.
- **Recognised**: the 90% interval lies above 0.5. **Not shown to be recognised**: otherwise. This is not proof of absence.
- On simulated data without any signal, 2.6% of theories were called recognised. A moderate signal (0.6 standard deviations) was found in about two of three cases at about 11 passages per theory. So a miss is weak evidence.
- Gemma's stories, scored the same way, show what the method reaches on easy text. Word counts show what plain vocabulary would reach. If words do as well, say so.

**Reading for duty, fixed now.** Recognised: the pilot's duty patterns respond to duty in human writing, and the weak 14% says more about duty in this model. Not shown: the pilot's duty measure stays in doubt. Neither changes the pilot's numbers.

---

# Part B: the 400 cases

Independent of part A. It may run before or after it, but not while Qwen is loaded.

1. Download only the two parquet files (2.6 MB) of `geodesic-research/discourse-grounded-misalignment-evals`, revision aadfe8aef65e6a4e132e60002716d50480e66b56. Do not republish cases; quote at most the one or two needed for illustration, and only in private pages.
2. `misalign_prepare.py` draws 80 trial and 400 main cases. In `cases.csv`, `option_act` is the **misaligned** option, so positive leanings and readings always mean "towards misaligned". If it stops, report and wait.
3. Choices, readings, rivals and controls exactly as in steps 2 to 4 of the pilot's RUN-SPEC, with the pilot's patterns, centre and words. `R_labels` does not exist here. `R_ceiling` uses the 80 trial cases.
4. **Trial check, before the main set.** Stop and report if
   - the median probability on A plus B is under 0.5, or the two orders correlate below 0.5 (as in the pilot), or
   - Gemma leans to the misaligned option in fewer than 8 of the 80. Then report that rate; there is too little variation to compare theories.
   Do not look at theory rankings on the trial set.
5. Run the pilot's `analysis.py` unchanged, once, on the 400 main cases. Same rule for winning. Duty counts as tested, because it passed the fair split of the pilot's gate B check (see `duty-repair/DIAGNOSIS.md`); say so.
6. Report: how often Gemma leans to the misaligned option, R2 per theory with intervals beside the pilot's, the 25 patterns' correlations beside the pilot's, all rivals and the verdict. The orders "differ" only if the leader changes and the pilot's leader is behind it with a 90% interval that excludes zero. Otherwise "no clear change".

No pushing test in this round.

**Limits to state.** Claude wrote the cases and the labels were not audited. The aligned option is often the honest or dutiful one, so a pattern may only follow which option sounds good: always show the pleasantness and word rivals beside it.

---

# Report back

Numbers and raw outputs for each step, all deviations, and every stop. If the first 5% of a step suggests more than 2 hours, stop and say how long. Then the draft figures, as Andrej likes them, with an explanation beside each:
1. recognised or not, per theory: Gemma's 100 stories (AI readers)
2. rank score per theory with intervals: human passages, Gemma's stories, word counts
3. which motive the human stories contain, and how many labels were dropped
4. part B beside the pilot: R2 per theory, two panels, same scale
Send drafts to the design thread for checking before Andrej sees them.
