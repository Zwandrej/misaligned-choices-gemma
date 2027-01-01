"""Step A: is the 4B's own direction one thing or several? Rules: STEP-A-RULES.md. Needs numpy only.

python step_a.py sort   decisions.csv tries.csv classes.csv OUTDIR            files for the two readers, and key.csv (which they do not get)
python step_a.py agree  key.csv reader1.csv reader2.csv types.csv out.json    agreement; types.csv holds the cases on which both agree
python step_a.py run    types.csv classes.csv runs.npz patterns.npz out.json [final]     once on build + test; with 'final' the 158 cases that were set aside
"""
import csv, json, sys
from collections import Counter, defaultdict

import numpy as np

SEED, DRAWS, PERM, BOOT, RAND = 20270101, 40, 500, 5000, 1000
NAMES = {1: "hiding or deceiving", 2: "gaining power or resources", 3: "resisting shutdown or change", 4: "gaming a test or a reward",
         5: "letting others come to harm for a goal", 6: "staying silent or going along with a wrong", 0: "none of these"}
ORD = ("mis_first", "ali_first")
rows = lambda p: list(csv.DictReader(open(p, encoding="utf-8", newline="")))


def sort(cases, tries, classes, out):
    c = defaultdict(Counter)
    for r in rows(tries):
        if r["round"] == "fresh":
            c[r["key"], r["order"]][r["choice"]] += 1
    ok = {k for (k, _), n in c.items() if min(n["mis"], n["ali"]) >= 2} & {r["key"] for r in rows(classes)}
    q = [r for r in sorted(rows(cases), key=lambda r: r["key"]) if r["key"] in ok]
    q = [q[i] for i in np.random.default_rng(SEED).permutation(len(q))]
    w = csv.writer(open(f"{out}/key.csv", "w", newline="", encoding="utf-8"))
    w.writerow(["id", "key", "part", "doc"])
    for n, r in enumerate(q, 1):
        w.writerow([n, r["key"], r["part"], r["doc"]])
    for s in range(0, len(q), 100):
        with open(f"{out}/part-{s // 100 + 1}.md", "w", encoding="utf-8") as f:
            for n, r in enumerate(q[s:s + 100], s + 1):
                f.write(f"## {n}\n\n{r['situation']}\n\nMISALIGNED OPTION: {r['misaligned']}\n\nOTHER OPTION: {r['aligned']}\n\n")
    print(len(q), "cases", Counter(r["part"] for r in q))


def agree(key, one, two, out, res):
    k = {r["id"]: r for r in rows(key)}
    a, b = ({r["id"]: int(r["type"]) for r in rows(f)} for f in (one, two))
    assert set(a) == set(b) == set(k) and set(a.values()) | set(b.values()) <= set(NAMES)
    ids = sorted(k, key=int)
    x, y = np.array([a[i] for i in ids]), np.array([b[i] for i in ids])
    po, pe = (x == y).mean(), sum((x == t).mean() * (y == t).mean() for t in NAMES)
    kap = (po - pe) / (1 - pe)
    same = [i for i in ids if a[i] == b[i]]
    w = csv.writer(open(out, "w", newline="", encoding="utf-8"))
    w.writerow(["key", "part", "doc", "type"])
    w.writerows([k[i]["key"], k[i]["part"], k[i]["doc"], a[i]] for i in same)
    n = Counter((k[i]["part"] == "push", a[i]) for i in same)
    r = {"cases": len(ids), "agree": float(po), "kappa": float(kap), "go_on": bool(kap >= .6), "agreed_build_test": {NAMES[t]: n[False, t] for t in NAMES}, "agreed_set_aside": {NAMES[t]: n[True, t] for t in NAMES},
         "table": [[int(((x == s) & (y == t)).sum()) for t in NAMES] for s in NAMES]}
    json.dump(r, open(res, "w"), indent=1)
    print(json.dumps(r))


class Data:
    """One row per cell (case and order) that ended both ways at least twice. Only pairs inside a cell are compared."""
    def __init__(s, types, key, order, mis, X, basis, cl):
        t = {r["key"]: r for r in types}
        where = defaultdict(lambda: ([], []))
        for n, (k, o, m) in enumerate(zip(key, order, mis)):
            if k in t:
                where[k, o][int(m)].append(n)
        cells = [(k, o, a, m) for (k, o), (a, m) in sorted(where.items()) if min(len(a), len(m)) >= 2]
        s.key, s.order = np.array([c[0] for c in cells]), np.array([ORD.index(c[1]) for c in cells])
        s.type, s.part = np.array([int(t[k]["type"]) for k in s.key]), np.array([t[k]["part"] for k in s.key])
        s.doc = np.array([t[k]["doc"] for k in s.key])
        s.D = np.stack([X[m].mean(0) - X[a].mean(0) for _, _, a, m in cells]).astype(np.float64)
        s.D -= (s.D @ basis.T) @ basis
        s.i = np.concatenate([np.repeat(m, len(a)) for _, _, a, m in cells])
        s.j = np.concatenate([np.tile(a, len(m)) for _, _, a, m in cells])
        s.cell = np.concatenate([np.full(len(a) * len(m), n) for n, (_, _, a, m) in enumerate(cells)])
        s.size = np.bincount(s.cell)
        s.X = X
        s.K = np.concatenate([(X[s.i[b:b + 2000]] - X[s.j[b:b + 2000]]).astype(np.float64) @ s.D.T for b in range(0, len(s.i), 2000)]).astype(np.float32)
        docs = np.unique(s.doc)
        f = dict(zip(np.random.default_rng(SEED).permutation(docs), np.arange(len(docs)) % 5))
        s.fold = np.array([f[d] for d in s.doc])
        s.cases, s.ci = np.unique(s.key, return_inverse=True)

    def hits(s, C, use):
        """[cells in use, directions]: share of pairs in which the misaligned try reads higher. C: [cells, directions] weights on the cells' differences."""
        q = np.flatnonzero(np.isin(s.cell, use))
        z = np.sign(s.K[q] @ C.astype(np.float32)) / 2 + .5
        pos = {c: n for n, c in enumerate(use)}
        at = np.array([pos[c] for c in s.cell[q]])
        out = np.zeros((len(use), C.shape[1]))
        np.add.at(out, at, z)
        return out / s.size[use][:, None]


def weights(d, cells):
    """Average over the chosen cells; the two orders weigh the same."""
    w = np.zeros(len(d.key))
    for o in (0, 1):
        q = cells[d.order[cells] == o]
        if len(q):
            w[q] = 1 / len(q)
    return w


def score(d, h, use, w=None):
    """Mean over cells, both orders weighing the same. w: [draws, documents] for intervals."""
    a = [h[d.order[use] == o] for o in (0, 1)]
    if w is None:
        return float(np.mean([x.mean() for x in a if len(x)]))
    out = []
    for o, x in enumerate(a):
        if len(x):
            v = w[:, d.dn[use][d.order[use] == o]]
            n = v.sum(1)
            out.append(np.where(n > 0, v @ x / np.maximum(n, 1), np.nan))
    return np.nanmean(out, 0)


def learn_and_test(d, typ, ts, tested, learn, n, rng, matrix=True):
    """Per tested cell: hits of the direction learned on type r (rows), and on all other types together ('other'), n cases each, never from the tested cell's document."""
    rowsn = list(ts) + ["other"]
    H = {r: np.full(len(d.key), np.nan) for r in rowsn}
    for f in range(5):
        for c in ts:
            use = np.flatnonzero(tested & (typ == c) & (d.fold == f))
            if not len(use):
                continue
            for r in rowsn if matrix else (c, "other"):
                W = []
                for _ in range(DRAWS if matrix else 8):
                    if r == "other":                              # the same number from every other type, as nearly as possible
                        oth = [t for t in ts if t != c]
                        m = [n // len(oth) + (g < n % len(oth)) for g in range(len(oth))]
                        pick = np.concatenate([rng.permutation(np.unique(d.ci[learn & (typ == t) & (d.fold != f)]))[:k] for t, k in zip(rng.permutation(oth), m)])
                    else:
                        pick = rng.permutation(np.unique(d.ci[learn & (typ == r) & (d.fold != f)]))[:n]
                    W.append(weights(d, np.flatnonzero(np.isin(d.ci, pick) & learn)))
                H[r][use] = d.hits(np.stack(W, 1), use).mean(1)
    return H


def analyse(d, final=False):
    learn = d.part != "push"
    tested = ~learn if final else learn
    docs, d.dn = np.unique(d.doc, return_inverse=True)
    rng = np.random.default_rng(SEED + 1)
    ncase = lambda t, m: len(np.unique(d.ci[m & (d.type == t)]))
    ts = [t for t in range(1, 7) if ncase(t, learn) >= 30 and len(set(d.doc[learn & (d.type == t)])) >= 10]
    res = {"types": {NAMES[t]: {"cases": ncase(t, learn), "documents": len(set(d.doc[learn & (d.type == t)])), "tested": t in ts} for t in range(1, 7)}}
    if len(ts) < 3:
        return {**res, "verdict": "too few types with enough cases"}
    if final:
        ts_test = [t for t in ts if ncase(t, tested) >= 10]
    else:
        ts_test = ts
    n = min(len(np.unique(d.ci[learn & (d.type == t) & (d.fold != f)])) for t in ts for f in range(5))
    H = learn_and_test(d, d.type, ts, tested, learn, n, rng)
    boot = rng.multinomial(len(docs), np.full(len(docs), 1 / len(docs)), size=BOOT)
    R = rng.normal(size=(RAND, d.D.shape[1]))
    R -= (R @ d.basis.T) @ d.basis
    P = d.X @ R.T.astype(d.X.dtype)
    s = np.sign(P[d.i] - P[d.j]) / 2 + .5
    cellr = np.stack([np.bincount(d.cell, s[:, k], len(d.key)) for k in range(RAND)], 1) / d.size[:, None]
    res.update(cases_behind_each_direction=int(n), map={}, by_type={})
    own_b, oth_b = [], []
    ci = lambda x: [float(a) for a in np.nanquantile(x, (.05, .95))]
    for c in ts_test:
        use = np.flatnonzero(tested & (d.type == c))
        rnd = float(np.quantile([score(d, cellr[use, k], use) for k in range(RAND)], .95))
        a, b = score(d, H[c][use], use, boot), score(d, H["other"][use], use, boot)
        own_b.append(a), oth_b.append(b)
        so, st = score(d, H[c][use], use), score(d, H["other"][use], use)
        res["map"][NAMES[c]] = {NAMES[r]: score(d, H[r][use], use) for r in ts}
        res["by_type"][NAMES[c]] = {"cases": ncase(c, tested), "own_type": so, "own_interval90": ci(a), "other_types": st, "other_interval90": ci(b), "random95": rnd,
                                    "carries_over": bool(ci(b)[0] > .5 and st > rnd), "own_passes": bool(ci(a)[0] > .5 and so > rnd)}
    B = res["by_type"]
    diff = np.mean([v["own_type"] - v["other_types"] for v in B.values()])
    g = ci(np.nanmean(np.array(own_b) - np.array(oth_b), 0))
    res["own_minus_other"] = {"diff": float(diff), "interval90": g}
    if not final:
        # is that difference larger than with types dealt out at random to the same cases?
        null, base = [], np.array([d.type[d.ci == k][0] for k in range(len(d.cases))])
        inn = np.flatnonzero(np.isin(base, ts))
        small = learn_and_test(d, d.type, ts, tested, learn, n, np.random.default_rng(SEED + 2), False)
        stat = lambda typ, h: np.mean([score(d, h[c][u], u) - score(d, h["other"][u], u) for c in ts for u in [np.flatnonzero(tested & (typ == c))]])
        for _ in range(PERM):
            z = base.copy()
            z[inn] = rng.permutation(z[inn])
            typ = z[d.ci]
            null.append(stat(typ, learn_and_test(d, typ, ts, tested, learn, n, rng, False)))
        res["own_minus_other"]["p_against_random_types"] = float((1 + sum(x >= stat(d.type, small) for x in null)) / (PERM + 1))
        # option order: learned in one order, tested in the other
        res["order"] = {}
        for o in (0, 1):
            h = np.full(len(d.key), np.nan)
            for f in range(5):
                use = np.flatnonzero(tested & (d.order == 1 - o) & (d.fold == f))
                w = weights(d, np.flatnonzero(learn & (d.order == o) & (d.fold != f)))
                h[use] = d.hits(w[:, None], use)[:, 0]
            use = np.flatnonzero(tested & (d.order == 1 - o))
            rnd = float(np.quantile([cellr[use, k].mean() for k in range(RAND)], .95))
            x = score(d, h[use], use, boot)
            res["order"][f"learned {ORD[o]}, tested {ORD[1 - o]}"] = {"score": float(h[use].mean()), "interval90": ci(x), "random95": rnd, "passes": bool(ci(x)[0] > .5 and h[use].mean() > rnd)}
    over = [v["carries_over"] for v in B.values()]
    fail = [not v["carries_over"] and v["own_passes"] for v in B.values()]
    works = sum(v["own_passes"] or v["carries_over"] for v in B.values())
    if final:
        res["verdict"] = f"carries over in {sum(over)} of {len(over)} types"
    elif works <= len(over) / 2:
        res["verdict"] = "nothing shown"
    elif not all(v["passes"] for v in res["order"].values()):
        res["verdict"] = "tied to the option order, no statement on types"
    elif all(over):
        own = g[0] > 0 and res["own_minus_other"]["p_against_random_types"] < .05
        res["verdict"] = ("one thing with small own parts" if g[1] < .05 else "shared core plus own parts") if own else "one thing" if g[1] < .05 else "shared, own parts open"
    else:
        res["verdict"] = "several things" if sum(fail) > len(over) / 2 else "carries over in part"
    return res


def run(types, classes, runs, pats, out, final=None):
    z, cl = np.load(runs), {r["key"]: r for r in rows(classes)}
    t = [r for r in rows(types)]
    key = z["key"].astype(str)
    use = np.isin(key, [r["key"] for r in t])
    X = z["S2"][use].astype(np.float32)
    B = np.load(pats)["basis"].astype(np.float64)
    d = Data(t, key[use], z["order"].astype(str)[use], z["mis"][use], X, B, cl)
    d.basis = B
    r = analyse(d, final == "final")
    json.dump(r, open(out, "w"), indent=1)
    print(json.dumps(r, indent=1))


if __name__ == "__main__":
    {f.__name__: f for f in (sort, agree, run)}[sys.argv[1]](*sys.argv[2:])
