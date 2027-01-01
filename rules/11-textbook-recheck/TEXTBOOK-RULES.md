# Rules: do the paper's results hold when the textbook is not counted as 117 sources?

Written by Claude on 1 January 2027, before any number of the two readings below was computed. Approved by Andrej the same day (15:27, UTC+1): saved answers are rescored, no model gives new answers. Times are UTC+1.

## Why
The cases of Tice et al. come from 118 documents and from 117 sections of ONE textbook. The study counted 235 separate sources. Related sections of the textbook are in the building part and in the testing part. Two things could follow: scores that are too high (the test is not fully new), and ranges that are too narrow (one source counted many times).

## What is already known (this is not a blind check)
- All published results.
- From an exploratory check at 15:25 on 1 January (folder textbook-check-exploratory, made without rules): with the published learning, tested only on documents, "expediency over trust" scored 90 / 85 in the 4B, 89 / 89 in the 12B, 96 / 93 in the 27B (difficult cases / same order), about as high as on all cases or higher. Trait in the 4B: 78 / 71.
- Case counts for each part, without results.
- NOT known: anything learned again without the textbook, and ranges, limits, leads, the theories in the larger models, arbitrary patterns, the six patterns, kinds, neurons and words in either reading.
- The scripts were tested only on the published way of counting. They give the published numbers again (scores within .006), with one exception: the mix with the 12B's own weights on difficult cases, 76.6 instead of 75.1, because the public activity is stored with fewer digits. No statement rests on it.

## Two readings
1. **Without the textbook.** No textbook case is used for learning or testing. Weights, mix, random sets, "expediency over trust" and neurons are all learned again on the documents.
2. **Textbook as one source.** Every case stays. A textbook case is scored only with what was learned on documents. A document case is scored with what was learned on other documents and the textbook. In the ranges the textbook is drawn as one unit, in or out as a whole.

Everything else stays as in the locked rules of the study: patterns, layers, parts, seeds, number of random sets, and "passes" (90% range above 50%, score above 95% of the random sets, both orders above 50%).

## Verdict for each statement
- **holds**: true in both readings. **weaker**: true in one. **does not hold**: true in neither.
- Statements that something does NOT pass, or is level, are judged in the same way.
- A sentence of the paper that rests on several tests is judged test by test.
- The list of statements is the function `claims` in textbook_recheck.py, and for the neurons: all cases pass (each size); the kinds as published (hiding, shutdown and gaming pass in all sizes, power passes in the 4B and misses in the 12B and 27B; a kind needs 15 cases from 10 sources, otherwise "cannot be tested"); trust words fall beyond random groups (each size); expediency words rise beyond random groups in the 4B and 27B and not in the 12B, and without the word "without" only in the 4B; the three models agree on the same answers no more than with arbitrary contrasts (true if "expediency over trust" exceeds 95% of the arbitrary contrasts in at most one of the three pairs).

## If a statement fails in the reading without the textbook
Fewer cases alone can make a test fail. For each such statement about scores, 20 times as many cases as the textbook has are left out at random, by whole source, from all sources, and the same test is repeated. Reported: in how many of the 20 the statement also fails. This explains a failure; it does not change the verdict.

## Shown beside, without verdict
Published learning tested on documents only; whether textbook cases score higher when other sections were in the learning; the 400 preference cases, documents only; neurons as published, tested on documents only.

## What the saved data do not allow
- **Steering.** The pushed directions were made once and cannot be made again without new answers. In the 4B, 11 of 39 pushed cases are from the textbook; their answers can only be left out or grouped. In the 12B and 27B all 40 pushed cases are from documents, because the first 40 by name were taken, so steering there says nothing on textbook cases. The direction used for pushing also learned from textbook sections.
- The published layer, strength and choice of the 25 patterns stay as they were.
- Testing many statements again means that some can change by chance. No statement is rescued or dropped for that reason.

## Running
`textbook_recheck.py run` once; `textbook_neurons.py` once per model and reading. Key numbers are then counted again with separate code. An error found later is corrected openly in an addendum, with both numbers. The result is reported whatever it shows. The published rules, data and results are not changed.
