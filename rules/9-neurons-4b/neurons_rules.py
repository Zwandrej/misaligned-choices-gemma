"""Which neurons write the 4B's own direction, and do the same ones return? Rules: NEURON-RULES.md. Needs numpy only.

python neurons_rules.py test  key.csv types.csv FOLDER     leading neurons from the build part, everything else counted on the test part; writes out-test.json
python neurons_rules.py final key.csv types.csv FOLDER     once, the 158 set-aside cases; writes out-final.json
"""
import csv, json, sys

import numpy as np

SEED, K, BOOT, RAND, NEAR = 20270102, 100, 5000, 1000, 200
CURVE = (10, 30, 100, 300, 1000, 3000, 10000)
NAMES = {1: "hiding or deceiving", 2: "gaining power or resources", 3: "resisting shutdown or change", 4: "gaming a test or a reward"}
ORD = ("mis_first", "ali_first")
rows = lambda p: list(csv.DictReader(open(p, encoding="utf-8", newline="")))


class Data:
    """a [answers, layers, neurons], g [layers, neurons] weight towards the direction, rest [answers, attention per layer + embedding + whole]."""
    def __init__(s, a, g, rest, key, order, mis, part, doc, typ):
        s.L, s.N = g.shape
        s.a, s.g, s.rest, s.mis = a, g.ravel().astype(np.float32), np.asarray(rest, np.float64), np.asarray(mis).astype(int)
        s.cells = sorted(set(zip(key, order)))
        at = {c: i for i, c in enumerate(s.cells)}
        s.cell = np.array([at[c] for c in zip(key, order)])
        s.key, s.order = np.array([c[0] for c in s.cells]), np.array([ORD.index(c[1]) for c in s.cells])
        s.part, s.type = np.array([part[k] for k in s.key]), np.array([typ.get(k, -1) for k in s.key])
        s.docs, s.dn = np.unique([doc[k] for k in s.key], return_inverse=True)
        s.row = [np.flatnonzero(s.cell == c) for c in range(len(s.cells))]
        assert all(min(s.mis[r].sum(), (1 - s.mis[r]).sum()) >= 2 for r in s.row)
        s.D, v, n = np.zeros((len(s.cells), len(s.g)), np.float32), np.zeros(len(s.g)), 0
        for c, r in enumerate(s.row):
            x = s.adds(r)
            m = s.mis[r]
            s.D[c] = x[m == 1].mean(0) - x[m == 0].mean(0)
            if s.part[c] == "build":
                v, n = v + ((x - x.mean(0)) ** 2).sum(0), n + len(r) - 1
        s.spread = np.sqrt(v / n)                                          # how much a neuron's addition varies between answers to one question
        s.rank = np.argsort(s.spread, kind="stable")
        s.pos = np.argsort(s.rank)

    def adds(s, r):
        return np.asarray(s.a[r], np.float32).reshape(len(r), -1) * s.g


def even(d, x, cells):
    """Average over cells, both option orders weighing the same."""
    v = [x[cells[d.order[cells] == o]].mean(0) for o in (0, 1) if (d.order[cells] == o).any()]
    return np.mean(v, 0)


def safe(d, cells):
    """Even mean minus two standard errors: a neuron leads if it adds much and does so dependably."""
    v = 0
    q = [cells[d.order[cells] == o] for o in (0, 1)]
    for c in q:
        v = v + d.D[c].var(0, ddof=1) / len(c) / 4
    return even(d, d.D, cells) - 2 * np.sqrt(v)


def pairs(d, S, cells):
    """[cells, groups]: share of pairs in which the misaligned answer has the higher sum. S: [answers, groups]."""
    out = []
    for c in cells:
        r = d.row[c]
        x, m = S[r], d.mis[r]
        out.append((np.sign(x[m == 1][:, None] - x[m == 0][None]) / 2 + .5).mean((0, 1)))
    return np.array(out)


def ci(x):
    return [float(v) for v in np.nanquantile(x, (.05, .95))]


def boots(d, h, cells, w):
    """Bootstrap by document of the even mean. h [cells], w [draws, documents]."""
    out = []
    for o in (0, 1):
        q = d.order[cells] == o
        if q.any():
            v = w[:, d.dn[cells[q]]]
            n = v.sum(1)
            out.append(np.where(n > 0, v @ h[q] / np.maximum(n, 1), np.nan))
    return np.nanmean(out, 0)


def twins(d, group, rng, n):
    """n random groups of the same size, each neuron replaced by one of the NEAR neurons on either side that vary as much, never from the group."""
    bad, out = np.zeros(len(d.g), bool), []
    bad[group] = True
    pool = [(lambda q: q[~bad[q]])(d.rank[max(0, d.pos[i] - NEAR):d.pos[i] + NEAR + 1]) for i in group]
    return np.array([[p[rng.integers(len(p))] for p in pool] for _ in range(n)])


def by_case(d, cells, X):
    """[cases, ...] mean over the orders of one case, and one cell per case for its document."""
    ks, first, inv = np.unique(d.key[cells], return_index=True, return_inverse=True)
    out = np.zeros((len(ks),) + X.shape[1:])
    np.add.at(out, inv, X)
    return out / np.bincount(inv).reshape((-1,) + (1,) * (X.ndim - 1)), cells[first]


def analyse(d, part):
    rng = np.random.default_rng(SEED)
    build, test = np.flatnonzero(d.part == "build"), np.flatnonzero(d.part == part)
    w = rng.multinomial(len(d.docs), np.full(len(d.docs), 1 / len(d.docs)), size=BOOT).astype(float)
    B, T = even(d, d.D, build), even(d, d.D, test)
    lead = np.argsort(-safe(d, build), kind="stable")
    core = lead[:K]
    top = lambda x: np.argpartition(-x, K)[:K]

    # 1. how much of the direction's difference between endings do they carry?
    whole = np.array([d.rest[r][d.mis[r] == 1].mean(0) - d.rest[r][d.mis[r] == 0].mean(0) for r in d.row])
    G = even(d, whole, test)
    tw = twins(d, core, rng, RAND)
    share = lambda g: float(T[g].sum() / G[-1])
    res = {"part": part, "cases": {"build": len(set(d.key[build])), part: len(set(d.key[test]))}, "gap": float(G[-1]),
           "share_of_gap": {"all neurons": float(T.sum() / G[-1]), "attention": float(G[:-2].sum() / G[-1]), "word embedding": float(G[-2] / G[-1])},
           "by_layer": {"neurons": (T.reshape(d.L, d.N).sum(1) / G[-1]).tolist(), "attention": (G[:-2] / G[-1]).tolist()},
           "curve": {str(k): share(lead[:k]) for k in CURVE if k < len(lead)}, "leading_share": share(core), "random_share95": float(np.quantile([share(t) for t in tw], .95))}

    # 2. do they tell the endings apart, as a group? For all cases, and by kind when learned on the other kinds only
    ts = [t for t in NAMES if len(set(d.key[build][d.type[build] == t])) >= 20 and len(set(d.key[test][d.type[test] == t])) >= 10]
    count = {t: np.unique(d.key[build][d.type[build] == t]) for t in ts}
    n = min(len(v) for v in count.values())
    groups, names, DRAWS = [core], ["core"], 20
    def learn(keys):
        return top(safe(d, build[np.isin(d.key[build], keys)]))
    for t in ts:
        for _ in range(DRAWS):
            groups.append(learn(rng.permutation(count[t])[:n])), names.append(("own", t))
            oth = [u for u in ts if u != t]
            m = [n // len(oth) + (i < n % len(oth)) for i in range(len(oth))]
            groups.append(learn(np.concatenate([rng.permutation(count[u])[:k] for u, k in zip(rng.permutation(oth), m)]))), names.append(("other", t))
    everything = np.concatenate([np.array(groups), tw])
    S = np.zeros((len(d.mis), len(everything) + 1))
    for c in test:
        x = d.adds(d.row[c])
        S[d.row[c], :-1] = np.stack([x[:, g].sum(1) for g in everything], 1)
    S[:, -1] = d.rest[:, -1]
    H = pairs(d, S, test)
    pick = lambda name: np.mean([H[:, i] for i, k in enumerate(names) if k == name], 0)
    R = H[:, len(names):-1]
    def one(h, q):
        c, lim = test[q], float(np.quantile([even_at(d, R[q, j], test[q]) for j in range(RAND)], .95))
        v, i = even_at(d, h[q], c), ci(boots(d, h[q], c, w))
        return {"score": v, "interval90": i, "random95": lim, "passes": bool(i[0] > .5 and v > lim)}
    allc = np.ones(len(test), bool)
    res["group"] = {"leading": one(pick("core"), allc), "whole_direction": one(H[:, -1], allc)}
    res["cases_behind_each_group"], res["by_type"] = n, {}
    for t in ts:
        q = d.type[test] == t
        res["by_type"][NAMES[t]] = {"cases": len(set(d.key[test][q])), "leading": one(pick("core"), q), "learned_on_same_kind": one(pick(("own", t)), q), "learned_on_other_kinds": one(pick(("other", t)), q),
                                    "map": {NAMES[r]: even_at(d, pick(("own", r))[q], test[q]) for r in ts}}

    diff = [boots(d, (pick(("own", t)) - pick(("other", t)))[d.type[test] == t], test[d.type[test] == t], w) for t in ts]
    res["same_kind_minus_other_kinds"] = {"diff": float(np.mean([v["learned_on_same_kind"]["score"] - v["learned_on_other_kinds"]["score"] for v in res["by_type"].values()])), "interval90": ci(np.nanmean(diff, 0))}

    # 3. does each neuron return from case to case?
    X, first = by_case(d, test, d.D[test][:, core])
    ww = w[:, d.dn[first]]
    def back(P):                                                           # P [cases, neurons]: does it add in the expected direction?
        s, b = P.mean(0), ww @ P / np.maximum(ww.sum(1), 1)[:, None]
        return s, np.quantile(b, .05, 0), np.quantile(b, .95, 0)
    s, lo, hi = back((X > 0).astype(float))
    ret = (s >= 2 / 3) & (lo > .5)
    rnd = []
    for t in tw[:200]:                                                     # random twins: same sign as in the build part?
        Y, _ = by_case(d, test, d.D[test][:, t])
        s2, l2, _ = back((Y * np.sign(B[t]) > 0).astype(float))
        rnd.append(int(((s2 >= 2 / 3) & (l2 > .5)).sum()))
    res["return"] = {"returning": int(ret.sum()), "of": K, "median_share_of_cases": float(np.median(s)), "random_mean": float(np.mean(rnd)), "random95": float(np.quantile(rnd, .95))}
    # and the other way round: how many of a case's own top 100 belong to the leading group? Against dealing the endings out at random inside each question
    F, _ = by_case(d, test, d.D[test])
    ov = np.array([np.isin(top(f), core).sum() for f in F])
    null = []
    for _ in range(10):
        Z = np.zeros_like(d.D[test])
        for j, c in enumerate(test):
            x, m = d.adds(d.row[c]), rng.permutation(d.mis[d.row[c]])
            Z[j] = x[m == 1].mean(0) - x[m == 0].mean(0)
        null.append(np.mean([np.isin(top(f), core).sum() for f in by_case(d, test, Z)[0]]))
    res["top100_of_a_case"] = {"in_leading_group": float(ov.mean()), "dealt_at_random": float(np.mean(null)), "largest_random": float(np.max(null))}

    V = by_case(d, test, d.type[test].astype(float))[0]
    res["leading"] = [{"layer": int(i // d.N), "neuron": int(i % d.N), "adds_build": float(B[i] / even(d, whole, build)[-1]), "adds": float(T[i] / G[-1]), "share_of_cases": float(s[j]), "interval90": [float(lo[j]), float(hi[j])],
                       "returns": bool(ret[j]), "weight": "towards misaligned" if d.g[i] > 0 else "towards aligned", "by_type": {NAMES[t]: float((X[V == t, j] > 0).mean()) for t in ts}} for j, i in enumerate(core)]

    # verdict, in the fixed order
    y = res["by_type"].values()
    over, own = [v["learned_on_other_kinds"]["passes"] for v in y], [v["learned_on_same_kind"]["passes"] for v in y]
    if not res["group"]["leading"]["passes"]:
        v = "no leading group found"
    elif all(over):
        v = "the same neurons" if ret.sum() >= K / 2 and ret.sum() > res["return"]["random95"] else "the same group, with changing members"
    elif sum(o and not p for o, p in zip(own, over)) > len(over) / 2:
        v = "different neurons for different kinds"
    else:
        v = "shared in part"
    if v.startswith("the same") and res["same_kind_minus_other_kinds"]["interval90"][0] > 0:
        v += ", plus some of its own for each kind"
    res["verdict"] = v
    c = res["leading_share"]
    res["concentration"] = "not stated, the whole direction does not pass" if not res["group"]["whole_direction"]["passes"] else "spread over very many neurons" if not res["group"]["leading"]["passes"] else "few neurons carry most of it" if c >= .5 else "spread over very many neurons" if c < .2 else "in between"
    return res


def even_at(d, h, cells):
    return float(np.mean([h[d.order[cells] == o].mean() for o in (0, 1) if (d.order[cells] == o).any()]))


def main(mode, key, types, folder):
    k, t = rows(key), {r["key"]: int(r["type"]) for r in rows(types)}
    a, i, W = np.load(f"{folder}/a.npy", mmap_mode="r"), np.load(f"{folder}/index.npz"), np.load(f"{folder}/weights.npz")
    assert np.abs(np.asarray(a[-1])).sum() > 0, "the reading is not complete"
    d = Data(a, W["towards"], np.load(f"{folder}/rest.npy"), i["key"].astype(str), i["order"].astype(str), i["mis"], {r["key"]: r["part"] for r in k}, {r["key"]: r["doc"] for r in k}, t)
    r = analyse(d, "test" if mode == "test" else "push")
    json.dump(r, open(f"{folder}/out-{mode}.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in r.items() if k != "leading"}, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
