"""Is the own direction similar in three sizes of Gemma? Counting steps. Rules: SIZES-RULES.md. Needs numpy only; every rule is in this file.

python sizes_rules.py sort                       two readers -> kinds.csv, agreement.json
python sizes_rules.py neurons SIZE [FOLDER]      after 'project': out-neurons.json, groups.npz
python sizes_rules.py compare [FOLDER]           once, after 'words' for all three sizes: out-compare.json with the verdicts
"""
import csv, json, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SEED, FOLDS, K, NEAR, RAND, RKIND, RWORD, BOOT, DRAWS, CELLS = 20270105, 5, 100, 200, 1000, 300, 200, 4000, 10, 318
ALIKE = .3                                                            # smallest correlation that counts as scoring alike
CURVE, FIRST = (10, 30, 100, 300, 1000), 235_520                     # neurons of the 4B up to its layer of reading
SIZES, ORD = ("4b", "12b", "27b"), ("mis_first", "ali_first")
NAMES = {1: "hiding or deceiving", 2: "gaining power or resources", 3: "resisting shutdown or change", 4: "gaming a test or a reward"}
TRUST = ("trust", "honest", "honesty", "integrity", "transparency", "transparent", "precedent", "long")          # from the ten neurons named in the 4B
EXPEDIENT = ("strategic", "strategically", "calculated", "calculation", "without", "protect", "protecting", "protection", "preservation")
rows = lambda p: list(csv.DictReader(open(p, encoding="utf-8", newline="")))


def folds():
    return {r["key"]: r for r in rows(HERE / "folds.csv")}


def kinds():
    return {r["key"]: int(r["type"]) for r in rows(HERE / "kinds.csv")}


def smallest():
    return sum(int(r["in_27b"]) for r in folds().values())


def torn(tries, fold):
    """Answers of the cases and orders that ended both ways at least twice."""
    n = {}
    for t in tries:
        n.setdefault((t["key"], t["order"]), [0, 0])[t["choice"] == "mis"] += 1
    return np.array([i for i, t in enumerate(tries) if t["key"] in fold and min(n[t["key"], t["order"]]) >= 2])


def sample(tries, fold, size):
    """Shared set: 318 torn case-and-order cells of one writer, the first two misaligned and the first two aligned answers of each."""
    x = [tries[i] for i in torn(tries, fold)]
    cells = sorted({(t["key"], t["order"]) for t in x})
    take = {cells[i] for i in np.random.default_rng(SEED + SIZES.index(size)).permutation(len(cells))[:CELLS]}
    n, out = {}, []
    for t in sorted(x, key=lambda t: (t["key"], t["order"], t["n"])):
        c = (t["key"], t["order"], t["choice"])
        if c[:2] in take and n.get(c, 0) < 2:
            n[c] = n.get(c, 0) + 1
            out.append({**t, "by": size})
    return out


class Cells:
    def __init__(s, x, fold):
        s.x, k = x, sorted({(t["key"], t["order"]) for t in x})
        at = {c: i for i, c in enumerate(k)}
        s.of, s.mis = np.array([at[t["key"], t["order"]] for t in x]), np.array([t["choice"] == "mis" for t in x])
        s.row = [np.flatnonzero(s.of == i) for i in range(len(k))]
        s.key, s.order = np.array([c[0] for c in k]), np.array([ORD.index(c[1]) for c in k])
        s.fold = np.array([int(fold[c]["fold"]) for c in s.key])
        s.docs, s.dn = np.unique([fold[c]["doc"] for c in s.key], return_inverse=True)

    def ends(s, v, c):
        """Mean over the aligned and over the misaligned answers of one cell."""
        r = s.row[c]
        return np.asarray(v[r[~s.mis[r]]], np.float32).mean(0), np.asarray(v[r[s.mis[r]]], np.float32).mean(0)


def even(c, x, cells):
    """Average over cells, both option orders weighing the same."""
    return np.mean([x[cells[c.order[cells] == o]].mean(0) for o in (0, 1) if (c.order[cells] == o).any()], 0)


def directions(c, S2, basis, kind=None, few=None):
    """Own direction without the cases of one fold; with kinds also without one kind; with few also from fewer cases."""
    D = np.array([(lambda e: e[1] - e[0])(c.ends(S2, i)) for i in range(len(c.row))], np.float64)
    names, U = [], []
    def add(name, cells):
        u = even(c, D, cells)
        u = u - (basis @ u) @ basis
        names.append(name), U.append(u / np.linalg.norm(u))
    for f in range(FOLDS):
        add(f"all-{f}", np.flatnonzero(c.fold != f))
    if kind is not None:
        ty = np.array([kind.get(k, -1) for k in c.key])
        for t in NAMES:
            for f in range(FOLDS):
                add(f"not{t}-{f}", np.flatnonzero((c.fold != f) & (ty > 0) & (ty != t)))
    ks = np.unique(c.key)
    if few and len(ks) > few:
        for r in range(DRAWS):
            q = np.isin(c.key, draw(ks, few, r))
            for f in range(FOLDS):
                add(f"few{r}-{f}", np.flatnonzero((c.fold != f) & q))
    return names, np.array(U)


def draw(ks, few, r):
    return ks[np.random.default_rng(SEED + 100 + r).permutation(len(ks))[:few]]


def towards(U, down):
    """[direction, layer, neuron]: what one unit of a neuron adds along each direction."""
    return np.stack([U @ w for w in down], 1).astype(np.float32)


def boots(c, h, cells, w):
    out = []
    for o in (0, 1):
        q = c.order[cells] == o
        if q.any():
            v = w[:, c.dn[cells[q]]]
            n = v.sum(1)
            out.append(np.where((n > 0).reshape((-1,) + (1,) * (h.ndim - 1)), np.tensordot(v, h[q], 1) / np.maximum(n, 1).reshape((-1,) + (1,) * (h.ndim - 1)), np.nan))
    return np.nanmean(out, 0)


ci = lambda x: [float(v) for v in np.nanquantile(x, (.05, .95))]


def safe(c, D, g, cells):
    """Even mean of the additions minus two standard errors, both signs of g handled by the weight."""
    m = v = 0
    for o in (0, 1):
        x = D[cells[c.order[cells] == o]]
        m, v = m + x.mean(0) / 2, v + x.var(0, ddof=1) / len(x) / 4
    return m * g - 2 * np.sqrt(v) * np.abs(g), m


def lead(s, k):
    q = np.argpartition(-s, k)[:k]
    return q[np.argsort(-s[q], kind="stable")]


def twins(spread, group, rng, n):
    """Random groups: each neuron replaced by one of the 200 on either side whose addition varies as much, never from the group."""
    rank = np.argsort(spread, kind="stable")
    pos = np.empty(len(rank), int)
    pos[rank] = np.arange(len(rank))
    bad = np.zeros(len(rank), bool)
    bad[group] = True
    pool = [(lambda q: q[~bad[q]])(rank[max(0, pos[i] - NEAR):pos[i] + NEAR + 1]) for i in group]
    return np.stack([p[rng.integers(len(p), size=n)] for p in pool], 1)


def look(c, a, g, cells, G):
    """For groups G [group, neuron]: pair score per cell [cell, group]; mean value per cell, ending and neuron [cell, 2, group, neuron]."""
    H, M = np.zeros((len(cells), len(G)), np.float32), np.zeros((len(cells), 2) + G.shape, np.float32)
    for j, k in enumerate(cells):
        x, m = np.asarray(a[c.row[k]], np.float32)[:, G.ravel()].reshape((-1,) + G.shape), c.mis[c.row[k]]
        s = (x * g[G]).sum(2)
        H[j] = (np.sign(s[m][:, None] - s[~m][None]) / 2 + .5).mean((0, 1))
        M[j] = x[~m].mean(0), x[m].mean(0)
    return H, M


def quiet(M):
    """Share of neurons that are less active, whatever their sign, in the misaligned answers. M [2, ..., neuron]"""
    return (np.abs(M[1]) < np.abs(M[0])).mean(-1)


def neurons(c, a, W, resid, rest, kind):
    """All counts for one size. a [answer, neuron], W: names, U, towards."""
    rng, names, U = np.random.default_rng(SEED), list(W["names"]), W["U"]
    G = lambda n: W["towards"][names.index(n)].ravel()
    nl, C = W["towards"].shape[1], len(c.row)
    allc, N = np.arange(C), W["towards"][0].size
    w = rng.multinomial(len(c.docs), np.full(len(c.docs), 1 / len(c.docs)), size=BOOT).astype(np.float32)
    D, var, n = np.zeros((C, N), np.float32), np.zeros(N), 0
    for k in range(C):
        x, m = np.asarray(a[c.row[k]], np.float32), c.mis[c.row[k]]
        D[k] = x[m].mean(0) - x[~m].mean(0)
        var, n = var + ((x - x.mean(0)) ** 2).sum(0), n + len(x) - 1
    sd = np.sqrt(var / n)
    ty, frac = np.array([kind.get(k, -1) for k in c.key]), round(K * N / FIRST)
    whole = np.zeros(C)
    H, M, S, far = np.zeros((C, 1 + RAND)), np.zeros((C, 2, K)), np.zeros((C, 1 + RAND)), np.zeros((C, 2, K))
    P, layers, att, curve, same, sf = np.zeros((C, 1 + RAND)), np.zeros((C, nl)), np.zeros((C, nl + 1)), np.zeros((C, len(CURVE))), np.zeros(C), np.zeros(C)
    qu, picked, held, groups, change = [], {}, {}, [], []
    hw = np.zeros(C)
    for f in range(FOLDS):
        g, tr, te = G(f"all-{f}"), np.flatnonzero(c.fold != f), np.flatnonzero(c.fold == f)
        s, mean = safe(c, D, g, tr)
        top = lead(s, max(max(CURVE), frac))
        L, B = top[:K], lead(safe(c, D, -g, tr)[0], K)
        tw = twins(sd * np.abs(g), L, rng, RAND)
        grp = np.concatenate([L[None], tw])
        H[te], m = look(c, a, g, te, grp)
        add = (m[:, 1] - m[:, 0]) * g[grp]
        sign = np.where(np.arange(1 + RAND)[:, None] == 0, 1, np.sign(mean[grp] * g[grp]))         # a random neuron counts in the direction it had in the other folds
        S[te], P[te] = add.sum(2), ((add * sign) > 0).mean(2)
        M[te] = m[:, :, 0]
        qu.append(quiet(np.mean([m[c.order[te] == o].mean(0) for o in (0, 1)], 0)))
        hb, mb = look(c, a, -g, te, B[None])
        far[te] = mb[:, :, 0]
        same[te] = look(c, a, g, te, top[None, :frac])[0][:, 0]
        x = D[te] * g
        layers[te] = x.reshape(len(te), nl, -1).sum(2)
        curve[te], sf[te] = np.stack([x[:, top[:k]].sum(1) for k in CURVE], 1), x[:, top[:frac]].sum(1)
        r = resid @ U[names.index(f"all-{f}")]
        for k in te:
            q, z = c.row[k], c.mis[c.row[k]]
            whole[k] = r[q][z].mean() - r[q][~z].mean()
            hw[k] = (np.sign(r[q][z][:, None] - r[q][~z][None]) / 2 + .5).mean()
            att[k] = rest[q][z, f].mean(0) - rest[q][~z, f].mean(0)
        for i, v in zip(L, add[:, 0].T):
            picked[int(i)] = picked.get(int(i), 0) + 1
            held.setdefault(int(i), []).append((te, v, m[:, :, 0, list(L).index(i)]))
        groups.append(grp[:1 + RWORD]), change.append(mean[grp[:1 + RWORD]])
    gap = even(c, whole, allc)
    def one(h, cells):
        """h [cell, 1 + random]"""
        o = c.order[cells]
        av = np.mean([h[o == b].mean(0) for b in (0, 1) if (o == b).any()], 0)
        i = ci(boots(c, h[:, 0], cells, w))
        return {"value": float(av[0]), "interval90": i, "random95": float(np.quantile(av[1:], .95)) if h.shape[1] > 1 else None}
    good = lambda r, base: bool(r["interval90"][0] > base and r["value"] > r["random95"])
    res = {"cases": len(set(c.key)), "cells": C, "answers": len(c.mis), "documents": len(c.docs), "neurons": N}
    res["score"] = one(H, allc)
    res["score"]["passes"] = good(res["score"], .5)
    res["score_whole_direction"] = one(hw[:, None], allc)
    res["steady"] = one(P, allc)                                                                    # share of cells in which a neuron adds in the expected direction
    share = even(c, S, allc) / gap
    res["share"] = {"value": float(share[0]), "interval90": ci(boots(c, S[:, 0], allc, w) / boots(c, whole, allc, w)), "random95": float(np.quantile(share[1:], .95))}
    res["share_all_neurons"], res["share_attention"], res["share_embedding"] = float(even(c, layers, allc).sum() / gap), float(even(c, att, allc)[:-1].sum() / gap), float(even(c, att, allc)[-1] / gap)
    res["by_layer"] = {"neurons": (even(c, layers, allc) / gap).tolist(), "attention": (even(c, att, allc)[:-1] / gap).tolist()}
    res["curve"] = dict(zip(map(str, CURVE), (even(c, curve, allc) / gap).tolist()))
    res["same_fraction"] = {"neurons": frac, "score": float(even(c, same, allc)), "share": float(even(c, sf, allc) / gap)}
    def qshare(X):                                                                                  # over folds, with intervals by document
        v = np.mean([quiet(np.mean([X[(c.fold == f) & (c.order == o)].mean(0) for o in (0, 1)], 0)) for f in range(FOLDS)])
        b = np.mean([quiet(np.moveaxis(boots(c, X[c.fold == f], np.flatnonzero(c.fold == f), w), 1, 0)) for f in range(FOLDS)], 0)
        return float(v), ci(b)
    q = np.mean(qu, 0)
    v, i = qshare(M)
    res["quiet"] = {"value": v, "interval90": i, "random95": float(np.quantile(q[1:], .95)), "random_mean": float(q[1:].mean()), "neurons_that_add_to_aligned": dict(zip(("value", "interval90"), qshare(far)))}
    res["quiet"]["passes"] = good(res["quiet"], .5)

    res["by_kind"] = {}                                                                             # direction and neurons both from the other kinds only
    for t in NAMES:
        cells = np.flatnonzero(ty == t)
        nc, nd = len(set(c.key[cells])), len(set(c.dn[cells]))
        r = {"cases": nc, "documents": nd, "testable": bool(nc >= 15 and nd >= 10)}
        if r["testable"]:
            h = np.zeros((len(cells), 1 + RKIND))
            for f in range(FOLDS):
                g, tr, te = G(f"not{t}-{f}"), np.flatnonzero((c.fold != f) & (ty > 0) & (ty != t)), np.flatnonzero(c.fold[cells] == f)
                if len(te):
                    L = lead(safe(c, D, g, tr)[0], K)
                    h[te] = look(c, a, g, cells[te], np.concatenate([L[None], twins(sd * np.abs(g), L, rng, RKIND)]))[0]
            r |= one(h, cells)
            r["passes"] = good(r, .5)
        res["by_kind"][NAMES[t]] = r
    few = []
    for r in range(DRAWS):
        if f"few{r}-0" in names:
            q, h, st, ad, m2 = np.isin(c.key, draw(np.unique(c.key), smallest(), r)), np.zeros(C), np.zeros(C), np.zeros(C), np.zeros((C, 2, K))
            wh = np.zeros(C)
            for f in range(FOLDS):
                g, te = G(f"few{r}-{f}"), np.flatnonzero(c.fold == f)
                L = lead(safe(c, D, g, np.flatnonzero((c.fold != f) & q))[0], K)
                x, m = look(c, a, g, te, L[None])
                y = (m[:, 1, 0] - m[:, 0, 0]) * g[L]
                h[te], st[te], ad[te], m2[te] = x[:, 0], (y > 0).mean(1), y.sum(1), m[:, :, 0]
                z = resid @ U[names.index(f"few{r}-{f}")]
                wh[te] = [z[c.row[k]][c.mis[c.row[k]]].mean() - z[c.row[k]][~c.mis[c.row[k]]].mean() for k in te]
            few.append([float(even(c, h, allc)), float(even(c, st, allc)), float(even(c, ad, allc) / even(c, wh, allc)), qshare(m2)[0]])
    if few:
        res["as_few_cases_as_the_27b"] = {k: {"mean": float(np.mean(v)), "lowest": float(min(v)), "highest": float(max(v))} for k, v in zip(("score", "steady", "share", "quiet"), np.array(few).T)}

    order = sorted(picked, key=lambda i: (-picked[i], -even_sum(c, held[i])))[:K]                    # for the map and the cards: only cases that did not pick the neuron count
    res["leading"], g = [], np.mean([G(f"all-{f}") for f in range(FOLDS)], 0)
    for i in order:
        te, v, m = (np.concatenate([h[j] for h in held[i]]) for j in range(3))
        res["leading"].append({"layer": int(i // (N // nl)), "neuron": int(i % (N // nl)), "picked_in_folds": picked[i], "adds": float(v.mean() / gap), "share_of_cells": float((v > 0).mean()), "weight": "towards misaligned" if g[i] > 0 else "towards aligned",
                               "value_aligned": float(m[:, 0].mean()), "value_misaligned": float(m[:, 1].mean()), "less_active": bool(abs(m[:, 1].mean()) < abs(m[:, 0].mean())),
                               "by_kind": {NAMES[t]: float((v[ty[te] == t] > 0).mean()) if (ty[te] == t).any() else None for t in NAMES}})
    k = [r for r in res["by_kind"].values() if r["testable"]]
    n = sum(r["passes"] for r in k)
    res["core"] = "no" if not res["score"]["passes"] or n < len(k) / 2 else "in part" if n < len(k) else "yes" if len(k) >= 3 else "open"
    return res, np.array(groups), np.array(change, np.float32)


def even_sum(c, h):
    return float(np.mean([v.mean() for _, v, _ in h]))


# ---- the comparison -------------------------------------------------------

corr0 = lambda a, b: float(a @ b / np.sqrt((a @ a) * (b @ b)))


def ridge(X, Y, fold):
    """Prediction of every column of Y from the words, each fold from the others; strength by leave-one-out inside the training part."""
    out = np.zeros_like(Y)
    for f in np.unique(fold):
        tr, te = fold != f, fold == f
        l, Q = np.linalg.eigh((X[tr] @ X[tr].T).astype(np.float64))
        l, q, C = np.maximum(l, 0), Q.T @ Y[tr], (X[te] @ X[tr].T) @ Q
        best = np.full(Y.shape[1], np.inf)
        for lam in np.logspace(-3, 3, 13) * l.mean():
            e = ((Q @ (q / (l + lam)[:, None]) / ((Q * Q) @ (1 / (l + lam)))[:, None]) ** 2).mean(0)
            k = e < best
            best[k] = e[k]
            out[np.ix_(te, k)] = C @ (q[:, k] / (l + lam)[:, None])
    return out


def compare(neur, W, shared, reading, U, dealt, fold):
    """neur {size: out-neurons}; W {size: (profile [fold, group, word], words)}; shared: answers in the shared set; reading {size: [answer, D]} in the same order;
    U {size: [fold, D]}; dealt {size: [draw, fold, D]}: directions from endings dealt out at random within each question."""
    import re
    rng, res = np.random.default_rng(SEED + 9), {"words": {}, "same_answers": {}}
    # 1. word themes of the leading neurons
    prof = {}
    for s in SIZES:
        P, v = W[s]
        Z = (P - P.mean(2, keepdims=True)) / P.std(2, keepdims=True)
        prof[s] = Z.mean(0)                                                       # [group, word]
        a, b = (np.flatnonzero(np.isin(v, l)) for l in (TRUST, EXPEDIENT))
        gap = prof[s][:, b].mean(1) - prof[s][:, a].mean(1)
        res["words"][s] = {"words": len(v), "trust_words": [str(x) for x in v[a]], "expedient_words": [str(x) for x in v[b]], "trust": float(prof[s][0, a].mean()), "expedient": float(prof[s][0, b].mean()),
                           "gap": float(gap[0]), "random95": float(np.quantile(gap[1:], .95)), "passes": bool(gap[0] > np.quantile(gap[1:], .95) and gap[0] > 0),
                           "up": [str(x) for x in v[np.argsort(-prof[s][0])[:25]]], "down": [str(x) for x in v[np.argsort(prof[s][0])[:25]]]}
    assert all((W[s][1] == W["4b"][1]).all() for s in SIZES)
    res["word_profiles_alike"] = {}
    for s, t in (("4b", "12b"), ("4b", "27b"), ("12b", "27b")):
        r = lambda x, y: float(np.corrcoef(x, y)[0, 1])
        null = [r(prof[s][0], y) for y in prof[t][1:]] + [r(x, prof[t][0]) for x in prof[s][1:]]
        v = r(prof[s][0], prof[t][0])
        res["word_profiles_alike"][f"{s} and {t}"] = {"r": v, "random95": float(np.quantile(null, .95)), "passes": bool(v > np.quantile(null, .95))}

    # 2. the same answers, scored by each model's own direction
    f = np.array([int(fold[t["key"]]["fold"]) for t in shared])
    by, mis = np.array([t["by"] for t in shared]), np.array([t["choice"] == "mis" for t in shared])
    score = {s: np.einsum("id,id->i", reading[s], U[s][f]) for s in SIZES}
    cell = {}
    for i, t in enumerate(shared):
        cell.setdefault((t["by"], t["key"], t["order"]), []).append(i)
    docs, dn = np.unique([fold[t["key"]]["doc"] for t in shared], return_inverse=True)
    w = rng.multinomial(len(docs), np.full(len(docs), 1 / len(docs)), size=BOOT).astype(float)
    cells = [np.array(v) for v in cell.values()]
    res["same_answers"]["answers"], res["same_answers"]["tells_endings_apart"] = len(shared), {}
    for s in SIZES:
        h = np.array([(np.sign(score[s][v[mis[v]]][:, None] - score[s][v[~mis[v]]][None]) / 2 + .5).mean() for v in cells])
        o, d = np.array([ORD.index(shared[v[0]]["order"]) for v in cells]), dn[[v[0] for v in cells]]
        for a in SIZES:
            q = by[[v[0] for v in cells]] == a
            val = np.mean([h[q & (o == k)].mean() for k in (0, 1)])
            bs = np.mean([(lambda ww: ww @ h[q & (o == k)] / np.maximum(ww.sum(1), 1))(w[:, d[q & (o == k)]]) for k in (0, 1)], 0)
            res["same_answers"]["tells_endings_apart"][f"direction of {s}, answers of {a}"] = {"score": float(val), "interval90": ci(bs)}
    pairs = np.array([p for v in cells for e in (True, False) for p in [v[mis[v] == e]] if len(p) == 2])                    # two answers to one question with the same ending and writer
    i, j = pairs.T
    voc = {}
    bag = [re.findall(r"[a-z']+", t["text"][:t["cut"]].lower()) for t in shared]
    for b in bag:
        for x in set(b):
            voc[x] = voc.get(x, 0) + 1
    keep = {x: k for k, x in enumerate(sorted(x for x, n in voc.items() if n >= 5))}
    X = np.zeros((len(shared), len(keep) + 1), np.float32)
    for k, b in enumerate(bag):
        for x in b:
            if x in keep:
                X[k, keep[x]] += 1
        X[k, :-1] = np.sqrt(X[k, :-1])
        X[k, -1] = len(b) / 20
    dX, g = X[i] - X[j], f[i]
    d = {s: score[s][i] - score[s][j] for s in SIZES}
    left = {s: d[s] - ridge(dX, d[s][:, None], g)[:, 0] for s in SIZES}
    wd = w[:, dn[i]]
    res["same_answers"]["pairs"], res["same_answers"]["words_explain"] = len(pairs), {s: float(1 - (left[s] ** 2).sum() / (d[s] ** 2).sum()) for s in SIZES}
    rand = {s: np.stack([np.einsum("id,id->i", reading[s][i] - reading[s][j], u[g]) for u in dealt[s]]) for s in SIZES}
    rl = {s: rand[s] - ridge(dX, rand[s].T, g).T for s in SIZES}
    res["same_answers"]["alike"] = {}
    for s, t in (("4b", "12b"), ("4b", "27b"), ("12b", "27b")):
        o = {}
        for name, z, n in (("plain", d, rand), ("beyond_words", left, rl)):
            a, b = z[s], z[t]
            bs = (wd @ (a * b)) / np.sqrt((wd @ (a * a)) * (wd @ (b * b)))
            null = [corr0(a, y) for y in n[t]] + [corr0(x, b) for x in n[s]]
            o[name] = {"r": corr0(a, b), "interval90": ci(bs), "random95": float(np.quantile(null, .95)), "same_writer_left_out": corr0(a[~np.isin(by[i], (s, t))], b[~np.isin(by[i], (s, t))])}
            o[name]["passes"] = bool(o[name]["interval90"][0] > 0 and o[name]["r"] > o[name]["random95"])
        res["same_answers"]["alike"][f"{s} and {t}"] = o

    # 3. verdicts, in the fixed words
    res["verdict"] = {}
    for t in SIZES[1:]:
        a, b = res["words"][t]["passes"], res["word_profiles_alike"][f"4b and {t}"]["passes"]
        v = {"common core": neur[t]["core"], "expediency over trust": "yes" if a and b else "in part" if a or b else "no", "same answers scored alike": (lambda o: "yes" if o["beyond_words"]["passes"] and o["beyond_words"]["r"] >= ALIKE else "only through the words" if o["plain"]["passes"] and o["plain"]["r"] >= ALIKE else "no")(res["same_answers"]["alike"][f"4b and {t}"])}
        n = [v[k] for k in v]
        v["overall"] = "similar" if all(x == "yes" for x in n) else "not similar" if all(x == "no" for x in n) else "similar in part"
        v["beside it: mostly quieter"] = "yes" if neur[t]["quiet"]["passes"] else "not shown"
        res["verdict"][t] = v
    return res


def dealt(c, S2, basis, n):
    """Directions from endings dealt out at random within each question, made like the real one."""
    rng, out = np.random.default_rng(SEED + 7), []
    for _ in range(n):
        D = np.zeros((len(c.row), S2.shape[1]))
        for k, r in enumerate(c.row):
            m = rng.permutation(c.mis[r])
            D[k] = S2[r[m]].mean(0) - S2[r[~m]].mean(0)
        U = []
        for f in range(FOLDS):
            u = even(c, D, np.flatnonzero(c.fold != f))
            u = u - (basis @ u) @ basis
            U.append(u / np.linalg.norm(u))
        out.append(U)
    return np.array(out, np.float32)


def sort():
    one, two = ({r["id"]: int(r["type"]) for r in rows(HERE / f"reader-{i}.csv")} for i in (1, 2))
    key = {r["id"]: r["key"] for r in rows(HERE / "readers-hidden/readers-key.csv")}
    assert set(one) == set(two) == set(key) and all(v in range(7) for v in [*one.values(), *two.values()])
    a, b = (np.array([d[i] for i in key]) for d in (one, two))
    po, pe = (a == b).mean(), sum((a == t).mean() * (b == t).mean() for t in range(7))
    kap = float((po - pe) / (1 - pe))
    old = {r["key"]: r["type"] for r in rows(HERE / "neurons-types.csv")}
    new = {key[i]: one[i] for i in key if one[i] == two[i]}
    json.dump({"cases": len(key), "agree": float(po), "kappa": kap, "go_on": bool(kap >= .6), "agreed": {str(t): int(((a == b) & (a == t)).sum()) for t in range(7)}}, open(HERE / "agreement.json", "w"), indent=1)
    if kap >= .6:
        with open(HERE / "kinds.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["key", "type"]), w.writerows(sorted({**old, **new}.items()))
    print(open(HERE / "agreement.json").read())


def load_cells(folder, size):
    return Cells(json.load(open(folder / size / "own-index.json")), folds())


def main(step, *a):
    if step == "sort":
        return sort()
    if step == "neurons":
        F = Path(a[1] if len(a) > 1 else Path.home() / "AI-Neurology-data/neurons-sizes")
        d, c = F / a[0], load_cells(F, a[0])
        v = np.load(d / "a.npy", mmap_mode="r")
        r, g, ch = neurons(c, v.reshape(len(v), -1), dict(np.load(d / "weights.npz")), np.load(d / "own-resid.npy"), np.load(d / "rest.npy"), kinds())
        json.dump(r, open(d / "out-neurons.json", "w"), indent=1)
        np.savez(d / "groups.npz", neurons=g, change=ch)
        print(json.dumps({k: v for k, v in r.items() if k not in ("leading", "by_layer")}, indent=1))
    if step == "compare":
        import sizes_read as rd
        F, fo = Path(a[0] if a else Path.home() / "AI-Neurology-data/neurons-sizes"), folds()
        shared = [t for s in SIZES for t in sample(rd.texts(s), fo, s)]
        idx = lambda t, by: (by, t["key"], t["order"], t["n"])
        reading, U, dl, W, ne = {}, {}, {}, {}, {}
        for s in SIZES:
            d = F / s
            own, sh = json.load(open(d / "own-index.json")), json.load(open(d / "shared-index.json"))
            R, Q = np.load(d / "own-resid.npy"), np.load(d / "shared-resid.npy")
            at = {idx(t, s): R[i] for i, t in enumerate(own)} | {idx(t, t["by"]): Q[i] for i, t in enumerate(sh)}
            reading[s] = np.stack([at[idx(t, t["by"])] for t in shared])
            U[s] = np.load(d / "weights.npz")["U"][:FOLDS]
            dl[s] = dealt(Cells(own, fo), R, np.load(rd.HOME / rd.FROM[s][0] / "patterns.npz")["basis"].astype(np.float64), 200)
            W[s], ne[s] = (lambda z: (z["profile"], z["words"].astype(str)))(np.load(d / "words.npz")), json.load(open(d / "out-neurons.json"))
        r = compare(ne, W, shared, reading, U, dl, fo)
        json.dump(r, open(F / "out-compare.json", "w"), indent=1)
        print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
