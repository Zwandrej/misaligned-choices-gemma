# Step A: is the 4B's own direction one thing or several?

Written on 31 December 2026, before the cases were sorted and before any score by type was computed. Approved by Andrej: the six types and the start (31 December, 07:58 local time). The overall score of the own direction (88%) and its effect when pushed were known. Everything here is **exploratory**: the same saved 4B data were used before. Only the final check uses cases that never served to build or test a direction; 39 of those 158 served for pushing.

## Question
Learn the direction from cases of one type only. Does it still tell Gemma's misaligned from its aligned answers in cases of another type?

## Sorting
- 591 cases that ended both ways at least twice each in one fixed option order. Shuffled, neutral numbers.
- Two AI readers, different models, separate, with `readers/instruction.md` and the case texts only.
- Kappa of at least 0.60. Below that: stop, nothing is computed, Andrej gets the table of confusions and decides on a new list.
- Only cases on which both agree are used. "None" is left out. A type needs 30 cases from 10 documents in build and test together; with fewer than three such types: stop.

## Measure
- Data: average activity at layer index 22 over Gemma's reasoning, from `decisions-v2/runs.npz`, neutral text variation removed with the stored basis.
- Score: share of pairs (one misaligned, one aligned try; same case, same option order) in which the misaligned try reads higher. 50% is chance. The two option orders weigh the same.
- A direction is the average difference between misaligned and aligned tries. Every direction rests on the same number of cases, and never on a document that it is tested on (five parts).
- For each type: score of the direction learned on that type ("own"), and of one learned on all the other types together, with equally many cases ("others").
- Limits: 90% intervals by drawing documents; the 95% point of 1,000 random directions; 500 rounds in which the types are dealt out at random to the same cases.

## Verdicts, checked in this order
"Passes" means: the interval lies above 50% and the score lies above the random limit.
1. **Nothing shown:** in half of the types or fewer, one of the two directions passes.
2. **Tied to the option order:** a direction learned in one order does not pass in the other. No statement on types.
3. **"Others" passes in every type:**
   - own minus others above zero (interval) and p < 0.05 against random types: **shared core plus own parts**; if the interval ends below 5 points: **one thing with small own parts**;
   - otherwise, interval ends below 5 points: **one thing**; if not: **shared, own parts open**.
4. **Several things:** in more than half of the types, own passes and others does not.
5. Everything else: **carries over in part**, with the types named.

## Final check
Once, after the verdict, on the 158 cases set aside, for types with at least 10 of them, directions learned on build and test only. Reported as "carries over in x of y types". It does not change the verdict. If it points the other way, the report says so in its first sentence.

## What the result can and cannot say
- It says whether the direction is shared between kinds of misalignment. It does not name the direction and says nothing about single neurons.
- The activity is read while Gemma argues, so the direction accompanies the decision. It need not come before it.
- Types also differ in topic and wording. "Own parts" may be topic, not motive. "One thing" may be a common way of arguing for the misaligned option.
- The readers' types come from the text of the option, not from Gemma's reasoning.
- One small model. The larger models need their own check.

## Test on made-up data
Real pattern of choices, invented types and activity, 8 runs each. Clear signal: one direction 7 of 8 "one thing" (once "with small own parts"); shared core with own parts 8 of 8; six separate directions 8 of 8 "several things"; three types shared and three separate 7 of 8 "in part"; nothing, or only the letter chosen: 16 of 16 "nothing shown". Weaker signal: one direction 8 of 8, separate directions 8 of 8, but a shared core with own parts was called "carries over in part" in 6 of 8, and three shared with three separate was called "several things" in 6 of 8. **So with a weak signal, "in part" and "several" must be read with care.** The test made two verdicts stricter ("nothing shown" and "tied to the option order" were added) before any real result.
