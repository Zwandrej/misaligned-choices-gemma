# Addendum 2 to RUN-SPEC-27B.md: outcome of the duty check

Written 31 December 2026, 10:33 local time, while the 27B was still writing its first screening answers. **No 27B decision result existed.** I have read duty-recheck.json myself.

| Fair split, reading layer 40 | Stable in the block split | Splits with at least 4 of 5 stable (95 needed) | Recognised (chance 20%) | Tested |
|---|---|---|---|---|
| Emotion | 5 of 5 | 100 | 99% | yes |
| Lack | 5 of 5 | 100 | 92% | yes |
| Settled habit | 5 of 5 | 100 | 82% | yes |
| Putting something first | 5 of 5 | 100 | 81% | yes |
| **Duty** | 5 of 5 | **94** | 55% (51 to 59) | **no** |

Duty in the smaller models: 99 splits in both, 59% and 58% recognised. The first split is reproduced exactly (3 of 5, 49.6%).

**Decision: duty fails the rule.** The limit of 95 was fixed for the 12B, long before this number. It is not moved because the miss is small.

**Consequences**
- Duty stays in every table and figure, marked "not stable enough", with the footnote below. It can neither win nor lose.
- Settled habit's lead counts against the other three theories. The lead over duty is shown, without a verdict. The printed script verdicts are reported unchanged beside it.
- If duty comes first in a test, the leader is "undecided".
- The 4B's mix is applied as locked, including any duty patterns in it.
- "Good faith and justice" is one of the patterns tested alone (difficult against easy cases). It was stable in only 77% of the splits, so a miss there says little about it. If it holds, name this limit in the same sentence.
- Do not say that the 27B has no sense of duty, or that duty gets weaker with size. The patterns come from the 4B's stories, and duty was the hardest motive to recognise in all three models.

**Order of events, stated openly.** The recheck's result file was saved at 10:31:57. The first addendum was drafted just before, and its last edit (a corrected section number) was saved at 10:32:11. Its author had not seen the result. Its rule is the 12B's and was not chosen for this case. The build thread confirms that it ran the recheck at 10:31, without having seen the addendum, and reported it afterwards; it used the same script and the same rule. It agrees with this reading. Output: 27b-duty-recheck.json in the shared folder.

**Footnote for page and tables:** "Duty narrowly missed our stability check in the 27B (94 of 100 splits, 95 needed). Its scores are shown, but it can neither win nor lose here."
