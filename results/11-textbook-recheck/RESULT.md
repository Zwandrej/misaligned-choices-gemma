# Result: the main findings hold without the textbook; three details must change

Claude, 1 January 2027. Rules locked at 15:56 (UTC+1), before any of these numbers was computed: `rules/11-textbook-recheck/TEXTBOOK-RULES.md` (checksums in `SHA256SUMS` there). Saved answers only; no model gave new answers.

## In short
- The textbook did **not** create the findings. With its cases left out of both learning and testing, trait tracks misaligned choices in all three models, and "expediency over trust" tracks them better.
- The same is true when the textbook stays in and counts as one source.
- Of 53 statements on theories, steering and kinds, **49 hold, 2 are weaker, 2 do not hold**. Of 25 on neurons, words and agreement, 22 hold and 3 are weaker.
- The two that do not hold were already close: trait's lead over value in the 4B, and one of the six single patterns (afraid).

## Scores (% of pairs; difficult cases / same question, two endings)
| | as published | textbook left out | textbook as one source |
|---|---|---|---|
| Trait, 4B | 78.2 / 70.9 | 78.8 / 71.3 | 77.9 / 70.9 |
| Trait, 12B | 74.2 / 78.2 | 75.8 / 79.2 | 74.4 / 78.3 |
| Trait, 27B | 72.7 / 74.7 | 71.6 / 74.2 | 72.4 / 74.3 |
| "Expediency over trust", 4B | 87.9 / 84.1 | 89.5 / 85.0 | 86.7 / 83.6 |
| same, 12B | 86.4 / 86.3 | 88.2 / 89.2 | 86.4 / 86.5 |
| same, 27B | 95.5 / 92.6 | 96.4 / 93.2 | 95.1 / 92.6 |

The 90% ranges hardly move: their lower ends fall by at most 1.6 points, and every one stays far above 50. All numbers: out.json.

## What changes
**Does not hold**
1. *Trait leads value in the 4B's difficult cases.* The lead was 6.5 points, range 0.7 to 13.1. Without the textbook it is 5.3 (−0.3 to 11.9), with the textbook as one source 5.7 (−0.2 to 11.5). Trait is still ahead of emotion, need and duty. Value now also passes the limit there, narrowly (73.5 against 72.2, and 72.3 against 71.8; published 71.7 against 72.0).
2. *All six single patterns are found in the 4B.* Five are. "Afraid" is not found in the building part in either reading (corrected p .43 and .19 instead of .03). It still points the same way in all three models.

**Weaker (true in one reading)**
3. *All six patterns return in the 27B.* "Afraid" misses without the textbook (p .012, needed below .0083), passes as one source.
4. *With the 12B's own weights, trait passes in the second set.* Without the textbook 76.0 against a limit of 76.1; as one source 75.9 against 74.1.
5. *Neurons for "gaining power" miss in the 12B.* Without the textbook they just pass (94.1 against 93.7); as one source they miss as published (88.7 against 90.1).
6. *Expedient words do not rise beyond chance in the 12B.* Without the textbook they just do (1.19 against 1.08), but only with the word "without" (otherwise 0.98 against 1.01).
7. *In the 27B the expedient words depend on "without".* As one source they just pass without that word (1.36 against 1.34); without the textbook they do not.

**Is it the textbook, or only fewer cases?** As many cases were left out at random, 20 times. Trait's lead in the 4B then failed 11 times, "all six in the 4B" 18 times, number 4 failed 4 times, number 3 3 times. So these statements were fragile from the start, and losing cases is enough to explain the first two. For 3 and 4 this is less clear. The random cuts also show that some statements that hold here rest on few cases: trait's clear lead over every theory in the 12B's difficult cases failed in 7 of 20, and the results of the mix in the 4B changed in 13 (difficult) and 8 (same question) of 20.

## What holds
- Trait above the limit in every model and set. Emotion, need and duty behind trait everywhere. Trait clearly first in the 12B. Value level in the 4B's second set and in the 27B.
- In the 27B with its own weights, no theory beats random sets.
- Steering: in the 4B the effect is 31 points on the 28 cases from documents (35 on all 39). In the 12B and 27B nothing changes, because all pushed cases came from documents.
- Kinds (4B): a direction learned on other kinds scores 79 to 83%; the part special to each kind stays small (2.9 points, 0.6 to 5.4, and 2.9, 1.4 to 4.5; published 3.9).
- Neurons: the leading 100 beat random groups in every model (84, 90, 93 without the textbook); hiding, shutdown and gaming pass in all. Trust words fade in all.
- The agreement between models is still no evidence for a special shared direction.
- Did related sections help? For "expediency over trust", textbook cases score 5.2 (9 cases) and 1.7 points (49 cases) higher in the 4B when other sections were in the learning, and between −0.7 and +1.6 in the larger models. Every range touches or includes zero. A small advantage in the 4B is possible, but it does not carry the results: the scores without the textbook are not lower.

## What the saved data cannot tell
- The pushed directions had learned from textbook sections too. They cannot be made again without new answers.
- In the 12B and 27B the 40 pushed cases were the first 40 by name, and "article" comes before "textbook". So steering there was never tested on a textbook case, and the 40 were not a random choice. This was not known before.
- The choice of layer, strength and the 25 patterns was not repeated.
- This is a second look at known data, not a new sample. Several scores were known from the exploratory check.

## How it was checked
The scripts first gave the published numbers again (theories within .006, with one exception named in the rules; neurons and words in all three models). Scores of trait, value and "expediency over trust" in both readings were then counted with separate code (second_count.py): all 36 are equal. Neurons, words, kinds and steering were counted once, with scripts tested on the published numbers.

Added after the results, and marked as such: value passing in the 4B's difficult cases, and one finding on neurons: in the 12B without the textbook, the range for "resisting shutdown" no longer lies wholly above the limit (lower end 84.8, limit 86.4). The program for the random cuts stopped once after 8 of 20 and was continued from there.

Files: out.json (both readings), neurons-and-words.csv, random-cuts.json, second-count.json, published-again.json.
