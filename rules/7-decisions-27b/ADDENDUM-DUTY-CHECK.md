# Addendum to RUN-SPEC-27B.md: the duty check

Written 31 December 2026, 10:32 local time (UTC+1), by the design thread. The full run had just started (first screening answers). The 27B's recognition result with the old split was known (duty 3 of 5 patterns stable, 50% recognised, failed). **No 27B decision result existed.** The locked specification and scripts are unchanged.

**What was wrong.** Section 1 says "Report the recognition checks" without naming the split. That is my omission. The 12B's specification had fixed the fair split of `motivation_recheck.py`, because the first split tests duty on sub-duties that are missing from the learning half. The first split gave the 4B almost the same false alarm (3 of 5, 52%).

**What it changes in the run: nothing.** The patterns are made from all stories, and the recognition checks neither stop the run nor remove a theory. So no reading, weight or test depends on it. Only the words about duty do.

**Rule, taken unchanged from RUN-SPEC-12B.md, "Duty check".** It applies to all five theories. A theory counts as tested if
- at least 4 of its 5 patterns are stable in the block split,
- at least 4 of 5 are stable in at least 95 of the 100 random balanced splits, and
- its accuracy beats chance (p < 0.05).

The first split is reported beside it. Mark: "fair split added after the first check had failed, by the rule already fixed for the 12B".

**What follows for the words**
- **Duty passes:** its scores are read like those of the other theories.
- **Duty fails:** it can neither win nor lose. "Habit leads the other four" becomes "habit leads the other three; duty could not be tested". If duty comes first in a test, the leader is "undecided". The same holds for any other theory that fails.
- The verdicts printed by the locked scripts are reported as they come out, with this sentence beside them.

**How to run it.** `motivation_recheck.py`, logic unchanged, on the saved `motivation-27b/pool.npz`. `use("27b")` points to `results/27b/pilot`, while the 27B's story file and checks are in `results/decisions-27b`: set the output folder there, in a small wrapper and not in the script, and make sure that layer index 40 is read. First show that "original" reproduces the saved gates.json (duty 3 of 5, 49.6%); if not, stop. It is only computing on saved data, but the file takes several GB of memory. If that could disturb the 27B, wait until the run has finished: no step needs the answer earlier.
