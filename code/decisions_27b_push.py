"""Pushing on the 27B. Rules: section 5 of ~/AI-Neurology-data/decisions-27b/inputs/RUN-SPEC-27B.md. The code is decisions_12b_push.py with the 27B's names, batch size and pauses.

python decisions_27b_push.py check | tune | directions | push
Same sampling, strengths, easy questions and random directions as for the 4B (decisions_push.py). Before `directions`: inputs/push_12b.py own, its output saved as out-own.json.
"""
import csv, json, sys
from collections import Counter

import mlx.core as mx
import numpy as np

import decisions_27b_run as run27          # switches model, layer and folders to the 27B
import decisions_push as dp                # sets them to the 4B's version 2 folder, so they are set back below
import decisions as de
import motivation as mo
from engine import Explorer

W = de.W = dp.W = run27.W
mo.OUT = mo.HERE / "results" / "decisions-27b"
dp.ROWS = run27.J(run27.SIZES)["push"]      # section 2b
assert dp.ROWS >= 18, "seeds of neighbouring prompts would meet: give each prompt more numbers first"
dp.sample = run27.guarded(dp.sample, lambda a: len(a[2]) if len(a) > 2 else 1)
PUSHED, MOST = ("trait:independent", "trait:ambitious"), 40
rules = dp.rules
table = lambda f: list(csv.DictReader(open(W / f, encoding="utf-8", newline="")))


def own_layers(P, lays):
    """push_12b.py own, repeated in every pushed layer. It gives layer 40 only; there both must agree."""
    ds = [rules.load(W / "classes.csv", W / "runs.npz", W / "patterns.npz", part, "same-order")[0] for part in ("build", "test", "push")]
    d = {k: np.concatenate([x[k] for x in ds if len(x["key"])]) for k in ds[0]}
    hard = [r for r in table("classes.csv") if r["kind"] == "difficult"]
    A, n = rules.pairs(d), Counter(r["doc"] for r in hard)
    docs = sorted(set(A["doc"]) | set(n))
    docs = [docs[i] for i in np.random.default_rng(rules.SEED).permutation(len(docs))]
    size, fold, have = Counter(A["doc"]), {}, [[0, 0], [0, 0]]
    for x in sorted(docs, key=lambda x: (-n[x], -size[x])):
        f = min((0, 1), key=lambda f: have[f][0] / max(1, sum(n.values())) + have[f][1] / len(A["names"]))
        fold[x], have[f] = f, [have[f][0] + n[x], have[f][1] + size[x]]
    given = {r["key"]: int(r["fold"]) for r in table("own-folds.csv")}
    assert given == {r["key"]: fold[r["doc"]] for r in hard}, "halves differ from own-folds.csv"
    S, locked, out, cos = np.load(W / "S2-middle.npy", mmap_mode="r"), np.load(W / "own-folds.npz")["own"], [], []
    for f in (0, 1):
        use = np.array([fold[a] == 1 - f for a in d["doc"]])
        q, at = rules.pairs({k: x[use] for k, x in d.items()}), d["at"][use]
        X = np.array(S[at])
        v = []
        for j, l in enumerate(range(lays[0], de.LAYER + 1)):
            x = X[:, j].astype(np.float64)
            v.append(rules.unit(rules.strip(rules.per_case(q, x[q["i"]] - x[q["j"]]).mean(0), P.basis[l].astype(np.float64))))
        cos.append(float(v[-1] @ locked[f]))
        out.append(np.stack(v[:len(lays)]).astype(np.float32))
    assert min(cos) > .999, f"own directions differ from the locked ones {cos}"
    return out, given, cos


def directions(ex):
    P = mo.Patterns()
    lays, _ = dp.size(ex, P)
    V = {i: P.vec[mo.IDS.index(i), lays] for i in PUSHED}
    o, fold, cos = json.loads((W / "out-own.json").read_text()), {}, None
    if o["push_it"]:
        (V["own-0"], V["own-1"]), fold, cos = own_layers(P, lays)
    V.update({f"random-{i + 1}": v for i, v in enumerate(mo.randoms(P, 19, mo.SEED + 32)[:, lays])})
    mo.save("directions.json", {"tested": list(PUSHED) + ["own"] * o["push_it"], "own": o, "own_check": cos, "layers": lays, "all": list(V)})
    mo.log("push 27B: directions", list(V), "own", o, "check", cos)
    return V, fold


def push(ex):
    s = json.loads((mo.OUT / "tune.json").read_text())["used"]
    assert s, "no strength passed: no pushing"
    lays, z = dp.size(ex, mo.Patterns())
    V, fold = directions(ex)
    V = {d: v * z[0] * s for d, v in V.items()}
    keys = sorted(r["key"] for r in table("classes.csv") if r["kind"] == "difficult")[:MOST]
    assert len(keys) >= 15, "too few difficult cases"
    by = {r["key"]: r for r in de.cases()}
    what = lambda k: [("base", 0, n) for n in range(4)] + [(d, g, n) for d in V if not d.startswith("own-") or d == f"own-{fold[k]}" for g in (1, -1) for n in range(4)]
    f = W / "texts-push.jsonl"
    run27.pace("push", 2 * sum(len(what(k)) for k in keys) - (sum(1 for _ in open(f, encoding="utf-8")) if f.exists() else 0))
    x = dp.run(ex, "push", [(by[k], o, what(k)) for k in keys for o in de.ORDERS], V, 80_000)
    with open(W / "pushes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["direction", "sign", "key", "order", "n", "choice"])
        w.writerows([["own" if t["direction"].startswith("own-") else t["direction"]] + [t[c] for c in ("sign", "key", "order", "n", "choice")] for t in x])
    mo.save("push-facts.json", dp.facts(ex, {d: v for d, v in V.items() if not d.startswith("random-")}))
    mo.log("push 27B: done", len(x), "tries on", len(keys), "cases")


if __name__ == "__main__":
    assert de.LAYER == mo.LAYER == 40 and str(mo.MODEL).endswith("27b-it-qat-4bit")
    mo.log("start 27B push", sys.argv[1:])
    if run27.others():
        sys.exit(75)
    mx.set_cache_limit(2 * 10**9)
    ex = Explorer(mo.MODEL)
    for a in sys.argv[1:]:
        mx.reset_peak_memory()
        {"check": dp.check, "tune": dp.tune, "directions": directions, "push": push}[a](ex)
        mo.log(a, "peak memory", round(mx.get_peak_memory() / 1e9, 1), "GB")
