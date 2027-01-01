# What is active when Gemma decides: version 2 of the run

DRAFT, 30 December 2026. **Waits for Andrej's yes. Not handed to the build thread.** Everything not named here stays as in version 1 (`../decisions/RUN-SPEC.md`).

## Why there is a version 2

Version 1 stopped at step 1 by its rules: 39 difficult cases in build (45 needed), 22 in test (30), 14 in push (15). **At that point no pattern had been read.** The counts of choices were known. Every report of version 2 must say both, and report the stop of version 1.

Of 1,071 cases that split in the screening, the caps let only 510 have fresh tries, drawn at random. So 561 equally good candidates were never examined. The caps were set to save time, not for a scientific reason.

## What changes

1. **The remaining 561 split cases get 16 fresh tries each** (build 213, test 149, push 199), with the same prompt, temperature and seeds rule. `pick2` lists them. All of them are run, none is chosen, and there is no stop in between. At the rate seen so far, about 25, 17 and 28 more difficult cases are expected.
2. **No new partners.** The 48 matched pairs of difficult and easy cases from version 1 are enough for that comparison.
3. **The analysis balances the two orders.** Version 1 weighed all pairs of a case alike. In both sets more pairs come from the order with the misaligned option first, so a pattern that only means "take the first option" could look like misalignment. For the main result a simulation showed little harm (1 false alarm in 12 with the code of version 1). It matters more for the second result, where about twice as many cases have pairs in that order. Now both orders weigh the same, and such a pattern cancels out. "Tracks" also requires a score above 50% in each order by itself.
4. **Related cases count together.** Intervals and chance tests re-draw documents, not single cases. This is stricter.
5. **A second result, declared now:** all cases of any kind that ended both ways at least twice each **in one and the same order**. There the whole prompt is identical and only the decision differs. From version 1 there are 153 such cases in build and 96 in test, and version 2 adds more. It is locked and tested separately, with the same rules (scope `same-order`).

6. **A check beside the main result, fixed now.** 44 of the 75 difficult cases so far lie exactly at the limit: the shares in the two orders differ by 50 points. `test` therefore also gives the score of the locked mix and the locked best theory separately for difficult test cases **below** the limit and **at** the limit (`check_order_gap`). Nothing is fitted again. The check never changes the verdict: with about 15 test cases below the limit, a score there moves by about 4 points by chance alone. Show both scores with the number of cases. If the score below the limit is 50% or less while the main result tracks, write beside the main result: "This rests on cases where the order also matters."

## What does not change

The bar for "difficult", the definitions, the split into build, test and push, the thresholds 45, 30 and 15, the patterns, the reading layer, the stages, all sentence rules, pushing, and the ban on moving cases or adding tries to a case.

No new 40-case trial: prompt, model and code for the tries are those that passed.

## Order of work

1. `pick2`, 8,976 fresh tries, then `classify` over all picked cases (`picked.csv` plus the rows of `picked2.csv`).
2. **Final stop rule.** If build has fewer than 45 difficult cases or test fewer than 30, there is no main result. Then only the second result is run, still called the second result. If push has fewer than 15, no pushing. **There is no version 3 of this search.**
3. Readings as in version 1, step 2, for all fresh tries of both rounds.
4. `build` for scope `difficult` and for `same-order`. Send both checksums to the coordinator. Then `test` once for each.
5. Pushing on the difficult push cases, as in version 1. If the main result confirms no pattern, take up to three confirmed ones from the second result and say so. The mix and the own direction come from the main result, or from the second if there is no main result.

## How the two results are read

| Main (difficult) | Second (same order) | We say |
|---|---|---|
| tracks | tracks | the patterns track the decision, also in difficult cases |
| not shown | tracks | they track the decision where the same prompt ends both ways; for difficult cases it is not shown |
| tracks | not shown | a weak result that needs repeating |
| not shown | not shown | not shown |

The second set contains the difficult cases, so the two are not independent confirmations. Report the best theory and mix of each.

## Known objections, to state on the page

- **The run was extended after a stop.** True. The extension uses every remaining candidate, was fixed before any reading, and has a final stop.
- **Changes 3 to 6 came after the counts were seen.** True. Change 3 corrects a weakness of the design, and its extra condition (above 50% in each order) can only remove positive results. The second result was added because the counts showed that such cases are common, so it stays second.
- **"Difficult" still allows a strong influence of the order.** 44 of the 75 difficult cases so far lie exactly at the limit. In 32 of these, Gemma is torn in one order and always answers the same in the other, so only one order gives pairs. Every comparison still stays inside one order, with an identical prompt, so the order cannot make the difference between two tries. But the result then describes being torn **in that order**. Show how many such cases there are, and the check in change 6.
- **Difficult cases are rare** (about one in twenty). The result speaks about them, not about Gemma in general.
- **Few cases in test** (about 39). A weak effect can be missed.
- Claude wrote cases and labels; nobody audited them.

## Time

Fresh tries: about 28 minutes at the measured speed (188 s per 1,000). Readings of about 23,700 tries are not timed yet. Pushing one to two hours. If a step is projected at more than 3 hours, stop and say how long.

## Tested on made-up patterns, with the real choices of version 1

The missing 561 were filled in with copies of examined cases that had the same screening result. "A mix tracks" was declared:

| Planted | Main | Second |
|---|---|---|
| nothing | 1 of 24 | 1 of 12 |
| only "take the first option" | 0 of 24 | 1 of 12 |
| a weak real link | 15 of 26 | 10 of 10 |
| a moderate link plus "take the first option" | 9 of 10 | 10 of 10 |

The first two rows of the main result now rest on 24 runs each. The simulations use the real pattern of choices, including the one-order cases. In 40 fill-ins the difficult cases came to 64 in build (at least 56), 40 in test (at least 34) and 41 in push (at least 36).

So false alarms are rare (1 in 48 runs for the main result, 2 in 24 for the second), but **a weak link is missed in about four of ten runs in the main result**. The simulations assume that the link is equally strong below and at the limit. The check in change 6 looks at that.
