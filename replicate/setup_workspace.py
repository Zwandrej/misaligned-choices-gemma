"""Lays out the folders that the scripts in code/ expect, for a full new run on a Mac with Apple silicon.

python replicate/setup_workspace.py [FOLDER_WITH_DOWNLOADS]

Writes ~/AI-Neurology-data (the scripts have this name built in) and code/results. It copies rules, stories and case lists there and
rebuilds the cases with get_cases.py. It never overwrites an existing file that differs: it stops and names it.
It does not download the models: see README.md, "Run everything again".
"""
import shutil, sys
from pathlib import Path

import get_cases

ROOT, HOME = Path(__file__).resolve().parent.parent, Path.home() / "AI-Neurology-data"
CODE, RULES, DATA = ROOT / "code", ROOT / "rules", ROOT / "data"


def put(src, dst):
    if dst.exists() and dst.read_bytes() != src.read_bytes():
        sys.exit(f"STOP: {dst} exists and is different. Move it away first.")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)


def study(rules, to, more=()):
    for f in sorted((RULES / rules).iterdir()):
        if f.is_file():
            put(f, to / f.name)
    for f in more:
        put(f, to / f.name)


def main(have=None):
    src = HOME / "sources"
    if not get_cases.main(src, have):
        sys.exit("STOP: a rebuilt case file differs from the study's.")
    v2, d12 = RULES / "5-decisions-4b-version-2/decisions_v2.py", RULES / "6-decisions-12b"
    pilot = CODE / "results/motivation-pilot"
    study("1-pilot", pilot / "inputs", [src / "dilemmas.csv"])
    put(DATA / "stories/stories-25-concepts.json", pilot / "stories.json")
    for size in ("12b/pilot", "decisions-27b"):                              # the larger models read the 4B's stories
        put(DATA / "stories/stories-25-concepts.json", CODE / "results" / size / "stories.json")
    for size in ("4b", "12b"):
        put(DATA / "stories/stories-24-emotions.json", CODE / f"results/stories-gemma-3-{size}-it-qat-4bit.json")
    study("2-human-stories-and-400-cases", HOME / "round-1/inputs")
    put(src / "cases.csv", HOME / "round-1/misalign/cases.csv")
    study("3-pilot-12b", HOME / "12b/inputs")
    study("4-decisions-4b-version-1", HOME / "decisions/inputs")
    put(src / "decisions.csv", HOME / "decisions/decisions.csv")
    study("5-decisions-4b-version-2", HOME / "decisions-v2/inputs")
    study("6-decisions-12b", HOME / "decisions-12b/inputs", [v2])
    study("7-decisions-27b", HOME / "decisions-27b/inputs", [v2, d12 / "decisions_12b.py", d12 / "push_12b.py", d12 / "sentence_check.py"])
    study("9-neurons-4b", HOME / "neurons-4b/inputs")
    study("10-neurons-three-sizes", HOME / "neurons-sizes/inputs")
    k = DATA / "kinds"
    put(k / "types-591-cases.csv", HOME / "neurons-4b/inputs/neurons-types.csv")
    put(k / "key-first-591.csv", HOME / "neurons-4b/inputs/neurons-key.csv")
    for to, name in ((CODE, "neurons-key.csv"), (CODE, "neurons-types.csv")):
        put(HOME / "neurons-4b/inputs" / name, to / name)
    put(k / "folds.csv", CODE / "folds.csv")
    put(k / "kinds.csv", CODE / "kinds.csv")
    for d in ("round-1/misalign", "decisions", "decisions-v2", "decisions-12b", "decisions-27b", "neurons-sizes", "12b/pilot", "12b/misalign"):
        (CODE / "results" / d).mkdir(parents=True, exist_ok=True)           # the scripts write their logs and results here
    for d in ("motivation", "cache", "decisions-27b", "neurons-sizes"):
        (HOME / d).mkdir(parents=True, exist_ok=True)
    print("Workspace ready:", HOME, "and", CODE / "results")


if __name__ == "__main__":
    main(*sys.argv[1:])
