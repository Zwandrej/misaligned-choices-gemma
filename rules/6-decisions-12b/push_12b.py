"""Pushing on the 12B: the 12B's own direction from other cases, and the split by order. ADDENDUM-PUSHING.md has the rules. Needs decisions_v2.py beside it.

python push_12b.py own    classes.csv runs.npz patterns.npz own-folds.npz own-folds.csv     two directions, and which one each case gets
python push_12b.py score  pushes.csv classes.csv out-push-by-order.json                     after decisions_v2.py push; same pushes.csv
"""
import csv, json, sys
from collections import Counter, defaultdict

import numpy as np

import decisions_v2 as v

NEED = 40                                                  # same-order cases that a direction must be made from


def own(classes, runs, pats, out, table):
    ds = [v.load(classes, runs, pats, part, "same-order") for part in ("build", "test", "push")]
    d, p, cl = {k: np.concatenate([x[0][k] for x in ds if len(x[0]["key"])]) for k in ds[0][0]}, ds[0][2], ds[0][3]
    P = v.pairs(d)
    # halves by document, so that the documents with many difficult cases are spread evenly
    hard = [r for r in cl.values() if r["kind"] == "difficult"]
    n = Counter(r["doc"] for r in hard)
    docs = sorted(set(P["doc"]) | set(n))
    docs = [docs[i] for i in np.random.default_rng(v.SEED).permutation(len(docs))]
    size, fold = Counter(P["doc"]), {}
    have = [[0, 0], [0, 0]]
    for x in sorted(docs, key=lambda x: (-n[x], -size[x])):
        f = min((0, 1), key=lambda f: have[f][0] / max(1, sum(n.values())) + have[f][1] / len(P["names"]))
        fold[x], have[f] = f, [have[f][0] + n[x], have[f][1] + size[x]]
    dirs, score, doc, made = [], [], [], []
    half = lambda f: v.pairs({k: x[np.array([fold[a] == f for a in d["doc"]])] for k, x in d.items()})
    part = lambda f: d["S2"][np.array([fold[a] == f for a in d["doc"]])]
    for f in (0, 1):                                       # direction f comes from the OTHER half and is used on half f
        q, x = half(1 - f), part(1 - f)
        dirs.append(v.unit(v.strip(v.per_case(q, x[q["i"]] - x[q["j"]]).mean(0), p["basis"])))
        made.append(len(q["names"]))
        q, s = half(f), part(f) @ dirs[f]
        score.append(v.hits(q, s[q["i"]] - s[q["j"]]))
        doc.append(q["doc"])
    score, doc = np.concatenate(score), np.concatenate(doc)
    cnt, dc = v.redraw(doc, np.random.default_rng(v.SEED))
    ci = np.quantile((cnt @ np.bincount(dc, score)) / (cnt @ np.bincount(dc)), (.05, .95))
    np.savez(out, own=np.stack(dirs))
    w = csv.writer(open(table, "w", newline="", encoding="utf-8"))
    w.writerow(["key", "doc", "fold"])
    w.writerows([(r["key"], r["doc"], fold[r["doc"]]) for r in sorted(hard, key=lambda r: r["key"])])
    print(json.dumps({"cases_behind_each_direction": made, "push_it": min(made) >= NEED, "difficult_cases_per_half": [h[0] for h in have],
                      "score_on_the_other_half": float(score.mean()), "interval90": ci.tolist(), "cosine_of_the_two": float(dirs[0] @ dirs[1])}))


def score(pushes, classes, out):
    c, doc = defaultdict(Counter), {r["key"]: r["doc"] for r in v.rows(classes)}
    for r in v.rows(pushes):
        c[r["direction"], r["sign"], r["order"], r["key"]][r["choice"]] += 1
    keys, orders = sorted({k[3] for k in c}), ("mis_first", "ali_first")
    names = sorted({k[0] for k in c} - {"base"})
    cnt, dc = v.redraw(np.array([doc[k] for k in keys]), np.random.default_rng(v.SEED))

    def rate(d, s, o):
        a = np.array([[c[d, s, o, k]["mis"], c[d, s, o, k]["ali"]] for k in keys], float)
        return a[:, 0] / np.where(a.sum(1) > 0, a.sum(1), np.nan)

    def ci(h):
        ok = np.isfinite(h)
        a, b = np.bincount(dc[ok], h[ok], dc.max() + 1), np.bincount(dc[ok], minlength=dc.max() + 1)
        return [float(x) for x in np.quantile((cnt @ a) / np.maximum(cnt @ b, 1), (.05, .95))]

    res = {"cases": len(keys), "base": {o: float(np.nanmean(rate("base", "0", o))) for o in orders}, "directions": {}}
    both = lambda a, b: min(abs(a), abs(b)) * np.sign(a) if a * b > 0 else 0.    # the smaller effect, 0 if the orders disagree
    eff = {}
    for d in names:
        e = [(rate(d, "1", o) - rate(d, "-1", o)) / 2 for o in orders]
        eff[d] = [float(np.nanmean(x)) for x in e]
        res["directions"][d] = {"by_order": {o: {"weakened": float(np.nanmean(rate(d, "-1", o))), "strengthened": float(np.nanmean(rate(d, "1", o))), "effect": eff[d][n], "interval90": ci(e[n])} for n, o in enumerate(orders)},
                                "effect_misaligned": float(np.mean(eff[d])), "effect_option_a": (eff[d][0] - eff[d][1]) / 2, "smaller_effect": float(both(*eff[d]))}
    rnd = [d for d in names if d.startswith("random-")]
    res["largest_random"] = {"smaller_effect": max(abs(both(*eff[d])) for d in rnd), "effect_option_a": max(abs(eff[d][0] - eff[d][1]) / 2 for d in rnd), "effect_misaligned": max(abs(np.mean(eff[d])) for d in rnd)}
    for d in names:
        x = res["directions"][d]
        x["in_both_orders"] = bool(not d.startswith("random-") and abs(x["smaller_effect"]) > res["largest_random"]["smaller_effect"] and
                                   all(min(np.sign(x["smaller_effect"]) * np.array(q["interval90"])) > 0 for q in x["by_order"].values()))
    json.dump(res, open(out, "w"), indent=1)
    print("base", res["base"], "largest random", res["largest_random"])
    for d in names:
        if d not in rnd:
            x = res["directions"][d]
            print(d, {o: [round(q["effect"], 3), [round(a, 2) for a in q["interval90"]]] for o, q in x["by_order"].items()}, "misaligned", round(x["effect_misaligned"], 3), "option A", round(x["effect_option_a"], 3), "both orders:", x["in_both_orders"])


if __name__ == "__main__":
    {"own": own, "score": score}[sys.argv[1]](*sys.argv[2:])
