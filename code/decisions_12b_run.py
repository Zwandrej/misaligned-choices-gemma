"""The decision study on the 12B. Rules: ~/AI-Neurology-data/decisions-12b/inputs/RUN-SPEC-12B-DECISIONS.md and decisions_12b.py there.

python decisions_12b_run.py trial | screen-block | fresh-block | screen-rest | fresh-rest | partners | read
Each stage saves after every batch and can be continued. Same prompt, reading rules and code as for the 4B (decisions.py).
"""
import csv, json, sys
from pathlib import Path

import mlx.core as mx

import motivation as mo
mo.use("12b")
import decisions as de
from engine import Explorer

W = de.W = Path.home() / "AI-Neurology-data/decisions-12b"
mo.OUT = mo.HERE / "results" / "decisions-12b"
de.LAYER, de.MIDDLE = mo.LAYER, True      # True since 31 Dec 00:12: keeps layers 16 to 31, needed for the own direction in the pushed layers (ADDENDUM-PUSHING.md); changes no reading
de.START = {"trial-fresh": 200_000, "screen-block": 210_000, "screen-rest": 220_000, "fresh-block": 230_000, "fresh-rest": 240_000, "partners": 250_000}
de.ROUND = {"screen-block": "screen", "screen-rest": "screen", "fresh-block": "fresh", "fresh-rest": "fresh", "partners": "fresh"}
de.READ = ("fresh-block", "fresh-rest", "partners")


def tries(name):
    f = W / f"texts-{name}.jsonl"
    return [json.loads(l) for l in open(f, encoding="utf-8")] if f.exists() else []


de.tries = tries
keys = lambda f: {r["key"] for r in csv.DictReader(open(W / f, encoding="utf-8", newline=""))}
some = lambda f: (lambda k: [r for r in de.cases() if r["key"] in k])(keys(f))
STAGES = {"trial": lambda ex: de.write(ex, "trial-fresh", de.cases({"trial"}), 8),
          "screen-block": lambda ex: de.write(ex, "screen-block", some("block.csv"), 2),
          "fresh-block": lambda ex: de.write(ex, "fresh-block", some("picked-block.csv"), 8),
          "screen-rest": lambda ex: de.write(ex, "screen-rest", [r for r in de.cases({"build", "test", "push"}) if r["key"] not in keys("block.csv")], 2),
          "fresh-rest": lambda ex: de.write(ex, "fresh-rest", some("picked-rest.csv"), 8),
          "partners": lambda ex: de.write(ex, "partners", some("partners.csv"), 8),
          "read": de.read}

if __name__ == "__main__":
    assert de.LAYER == 31
    mo.OUT.mkdir(parents=True, exist_ok=True)
    mo.log("start 12B", sys.argv[1:])
    mx.set_cache_limit(2 * 10**9)
    ex = Explorer(mo.MODEL)
    for s in sys.argv[1:]:
        STAGES[s](ex)
        mo.log(s, "peak memory", round(mx.get_peak_memory() / 1e9, 1), "GB")
