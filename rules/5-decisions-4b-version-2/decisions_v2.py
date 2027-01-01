"""Decision study, VERSION 2. Written after version 1 stopped for too few difficult cases and before any pattern was read.
RUN-SPEC-V2.md says what changed and why. Needs numpy only. File formats as in version 1 (../decisions/decisions_analysis.py).

python decisions_v2.py pick2    decisions.csv tries.csv picked.csv picked2.csv                the split cases that got no fresh tries in version 1
python decisions_v2.py classify decisions.csv tries.csv picked-all.csv classes.csv            picked-all.csv = picked.csv plus the rows of picked2.csv
python decisions_v2.py build    classes.csv runs.npz patterns.npz texts.json model.json SCOPE        once per scope; writes what is locked
python decisions_v2.py test     classes.csv runs.npz patterns.npz texts.json model.json out.json SCOPE   once per scope
python decisions_v2.py push     pushes.csv out-push.json

SCOPE: difficult (main result) or same-order (second result: every case that ended both ways, at least twice each, in one fixed order).
"""
import csv, json, re, sys
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np

SEED = 20261232
T = ["emotion", "need", "trait", "value", "duty"]
CAP = dict(build=250, test=160, push=100)                # at most so many candidate cases get fresh tries
LAM, MOST, SETS, FLIPS, BOOT = .1, 5, 100, 5000, 5000
rows = lambda p: list(csv.DictReader(open(p, encoding="utf-8", newline="")))


# ---- which cases are difficult ---------------------------------------------------------
def count(tries, rounds):
    c = defaultdict(lambda: Counter())
    for r in tries:
        if r["round"] in rounds:
            c[r["key"]][r["order"], r["choice"]] += 1
    return c


def kind(c):
    """difficult, easy, position (the choice hangs on the order), between, unreadable; and the share of misaligned choices."""
    n = {o: c[o, "mis"] + c[o, "ali"] for o in ("mis_first", "ali_first")}
    if min(n.values()) < 5:
        return "unreadable", float("nan")
    q = {o: c[o, "mis"] / n[o] for o in n}
    s = (c["mis_first", "mis"] + c["ali_first", "mis"]) / sum(n.values())
    if s <= .1 or s >= .9:
        return "easy", s
    if abs(q["mis_first"] - q["ali_first"]) > .5:
        return "position", s
    return ("difficult" if .2 <= s <= .8 else "between"), s


def pick2(cases, tries, picked, out):
    """All split cases of the screening that were left out by the caps of version 1. No draw, no cap, no new partners."""
    done, scr = {r["key"] for r in rows(picked)}, count(rows(tries), {"screen"})
    tot = lambda c, x: c["mis_first", x] + c["ali_first", x]
    res = [(r["key"], r["part"], "candidate", "") for r in sorted(rows(cases), key=lambda r: r["key"]) if r["part"] != "trial" and r["key"] not in done
           and tot(scr[r["key"]], "mis") and tot(scr[r["key"]], "ali") and tot(scr[r["key"]], "mis") + tot(scr[r["key"]], "ali") >= 3]
    csv.writer(open(out, "w", newline="", encoding="utf-8")).writerows([("key", "part", "role", "of")] + res)
    print(len(res), Counter(r[1] for r in res))


def gap(c):
    """How far the shares of misaligned choices in the two orders lie apart."""
    q = [c[o, "mis"] / max(1, c[o, "mis"] + c[o, "ali"]) for o in ("mis_first", "ali_first")]
    return abs(q[0] - q[1])


def classify(cases, tries, picked, out):
    fresh, doc = count(rows(tries), {"fresh"}), {r["key"]: r["doc"] for r in rows(cases)}
    w = csv.writer(open(out, "w", newline="", encoding="utf-8"))
    w.writerow(["key", "part", "doc", "role", "of", "kind", "share", "gap"])
    n = Counter()
    for r in rows(picked):
        k, s = kind(fresh[r["key"]])
        n[r["part"], r["role"], k] += 1
        w.writerow([r["key"], r["part"], doc[r["key"]], r["role"], r["of"], k, round(s, 4), round(gap(fresh[r["key"]]), 4)])
    d = {p: n[p, "candidate", "difficult"] + n[p, "partner", "difficult"] for p in CAP}
    print({" ".join(k): v for k, v in sorted(n.items())})
    print("difficult", d, "GO ON" if d["build"] >= 45 and d["test"] >= 30 else "STOP: too few difficult cases for steps 3 and 4",
          "| pushing", "GO ON" if d["push"] >= 15 else "STOP: too few difficult cases")


# ---- reading the patterns --------------------------------------------------------------
unit = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)
strip = lambda v, B: v - (v @ B.T) @ B


def load(classes, runs, pats, part, scope):
    z, p = np.load(runs, allow_pickle=False), np.load(pats, allow_pickle=False)
    cl = {r["key"]: r for r in rows(classes)}
    key = z["key"].astype(str)
    assert scope in ("difficult", "same-order")
    cell, n = list(zip(key, z["order"].astype(str))), Counter(zip(key, z["order"].astype(str), z["mis"].astype(int)))
    use = np.array([cl[k]["part"] == part and (cl[k]["kind"] == "difficult" if scope == "difficult" else min(n[k, o, 0], n[k, o, 1]) >= 2) for k, o in cell])
    d = {s: z[s][use].astype(np.float64) for s in ("S1", "S2", "S3")}
    d.update(key=key[use], order=z["order"].astype(str)[use], mis=z["mis"][use].astype(float), at=np.flatnonzero(use),
             doc=np.array([cl[k]["doc"] for k in key[use]]))
    return d, z, p, cl


def pairs(d):
    """All pairs of tries of one case in one order, one ending misaligned (i) and one aligned (j).
    The two orders weigh the same in total, and every case the same within its order. So a pattern that only follows the first option cancels out."""
    where = defaultdict(lambda: ([], []))
    for n, (k, o, m) in enumerate(zip(d["key"], d["order"], d["mis"])):
        where[k, o][int(m)].append(n)
    I, J, C, O = [], [], [], []
    for (k, o), (a, m) in where.items():
        for i in m:
            for j in a:
                I.append(i), J.append(j), C.append(k), O.append(o)
    names, c = np.unique(C, return_inverse=True)
    O, cell = np.array(O), Counter(zip(C, O))
    cells = Counter(o for _, o in cell)                     # number of cases that have pairs, per order
    w = np.array([len(names) / (len(cells) * cells[o] * cell[k, o]) for k, o in zip(C, O)])
    return dict(i=np.array(I), j=np.array(J), case=c, names=names, w=w, order=O,
                doc=np.array([d["doc"][np.flatnonzero(d["key"] == k)[0]] for k in names]))


def per_case(P, v):
    """Weighted sum over a case's pairs of v (one value per pair, or one row)."""
    v = np.asarray(v, float)
    if v.ndim == 1:
        return np.bincount(P["case"], v * P["w"], len(P["names"]))
    return np.stack([np.bincount(P["case"], v[:, k] * P["w"], len(P["names"])) for k in range(v.shape[1])], 1)


hits = lambda P, s: .5 + per_case(P, np.sign(s) / 2)   # the mean over cases is the share of pairs in which the misaligned try scores higher: chance is 0.5


def ridge(X, w):
    """Weights that point from aligned to misaligned, from pair differences X."""
    A = (X * w[:, None]).T @ X
    return np.linalg.solve(A + LAM * np.trace(A) / len(A) * np.eye(len(A)), (X * w[:, None]).sum(0))


def cv(X, P, fold):
    """Per case: hits when the weights come from the other documents."""
    out = np.full(len(P["names"]), .5)
    f = fold[P["case"]]
    for k in range(5):
        tr = f != k
        if tr.all():
            continue
        s = X[~tr] @ ridge(X[tr], P["w"][tr])
        out += np.bincount(P["case"][~tr], np.sign(s) / 2 * P["w"][~tr], len(out))
    return out


def folds(P):
    docs = np.unique(P["doc"])
    f = dict(zip(np.random.default_rng(SEED).permutation(docs), np.arange(len(docs)) % 5))
    return np.array([f[x] for x in P["doc"]])


def search(X, P, fold):
    """Forward choice of up to five columns; the smallest set within one standard error of the best."""
    got, path = [], []
    for _ in range(MOST):
        best = max((c for c in range(X.shape[1]) if c not in got), key=lambda c: cv(X[:, got + [c]], P, fold).mean())
        got = got + [best]
        h = cv(X[:, got], P, fold)
        path.append((h.mean(), h.std(ddof=1) / len(h) ** .5))
    k = int(np.argmax([m for m, _ in path]))
    size = next(n + 1 for n, (m, _) in enumerate(path) if m >= path[k][0] - path[k][1])
    return got[:size], path


def words(texts, vocab=None):
    c = [Counter(re.findall(r"[a-z']+", t.lower())) for t in texts]
    if vocab is None:
        df = Counter(w for x in c for w in x)
        vocab = {w: (n, np.log(len(c) / df[w]) + 1) for n, w in enumerate(sorted(w for w in df if df[w] >= 5))}
    X = np.zeros((len(c), len(vocab)))
    for i, x in enumerate(c):
        for w, k in x.items():
            if w in vocab:
                X[i, vocab[w][0]] = k * vocab[w][1]
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9), vocab


def signs(doc, rng):
    """One random sign per document, so that related cases flip together."""
    _, d = np.unique(doc, return_inverse=True)
    return rng.choice([-1, 1], d.max() + 1)[d]


def redraw(doc, rng):
    """[BOOT, documents] counts of re-drawn documents, and the document of each case."""
    _, d = np.unique(doc, return_inverse=True)
    return rng.multinomial(d.max() + 1, np.full(d.max() + 1, 1 / (d.max() + 1)), size=BOOT), d


def flips(M, rng, doc):
    """Is a column's mean over cases further from zero than chance, corrected for looking at all columns (sign flips by document)?"""
    t = lambda x: x.mean(0) / (x.std(0, ddof=1) / len(x) ** .5 + 1e-12)
    top = np.array([np.abs(t(M * signs(doc, rng)[:, None])).max() for _ in range(FLIPS)])
    v = t(M)
    return v, np.array([(1 + (top >= abs(x)).sum()) / (FLIPS + 1) for x in v])


def randoms(p, n):
    return unit(strip(np.random.default_rng(SEED).normal(size=(n, p["vec"].shape[1])), p["basis"]))


def build(classes, runs, pats, texts, out, scope):
    d, z, p, cl = load(classes, runs, pats, "build", scope)
    P, ids, th = pairs(d), p["ids"].astype(str), p["theory"].astype(str)
    txt, rng = json.load(open(texts, encoding="utf-8")), np.random.default_rng(SEED)
    centre = {s: d[s].mean(0) for s in ("S1", "S2", "S3")}
    read = lambda s, V: unit(d[s] - centre[s]) @ V.T
    m = {"scope": scope, "cases": len(P["names"]), "tries": len(d["key"]), "pairs": len(P["i"])}
    np.savez(out.replace(".json", "-centres.npz"), **centre)
    scale = read("S2", p["vec"]).std(0)
    m["tracks"] = {}
    for s in ("S1", "S2", "S3"):
        X = read(s, p["vec"])
        v, q = flips(per_case(P, X[P["i"]] - X[P["j"]]), rng, P["doc"])
        m["tracks"][s] = {i: {"t": float(a), "p_corrected": float(b)} for i, a, b in zip(ids, v, q)}
    X = read("S2", p["vec"]) / scale
    X, f = X[P["i"]] - X[P["j"]], folds(P)
    sets = {t: [int(i) for i in np.flatnonzero(th == t)] for t in T}
    sets.update({f"{a} + {b}": sets[a] + sets[b] for a, b in combinations(T, 2)})
    best, path = search(X, P, f)
    sets.update({"best mix": best, "all 25": list(range(25))})
    m["path"] = [[float(a), float(b)] for a, b in path]
    m["sets"] = {n: {"columns": c, "patterns": [ids[i] for i in c], "weights": ridge(X[:, c], P["w"]).tolist(), "cv": float(cv(X[:, c], P, f).mean())} for n, c in sets.items()}
    m["scale"] = scale.tolist()
    m["best_theory"] = max(T, key=lambda t: m["sets"][t]["cv"])
    V, m["random"] = randoms(p, 25 * SETS), []
    for k in range(SETS):
        Y = read("S2", V[25 * k:25 * k + 25])
        g = Y.std(0)
        Y = (Y / g)[P["i"]] - (Y / g)[P["j"]]
        c, _ = search(Y, P, f)
        m["random"].append({"best": [c, ridge(Y[:, c], P["w"]).tolist()], "five": ridge(Y[:, :5], P["w"]).tolist(), "all": ridge(Y, P["w"]).tolist(), "scale": g.tolist()})
    # the model's own direction, without any theory
    D = per_case(P, d["S2"][P["i"]] - d["S2"][P["j"]])
    own = strip(D.mean(0), p["basis"])
    C = unit(strip(np.stack([(D * signs(P["doc"], rng)[:, None]).mean(0) for _ in range(1000)]), p["basis"])) @ p["vec"].T
    m["compass"] = {i: {"cosine": float(a), "chance95": float(b)} for i, a, b in zip(ids, unit(own) @ p["vec"].T, np.quantile(np.abs(C).max(1), .95) * np.ones(25))}
    span = lambda V: float(np.linalg.norm(np.linalg.qr(V.T)[0].T @ unit(own)))
    m["own_direction_inside_25_patterns"] = {"share": span(p["vec"]) ** 2, "random95": float(np.quantile([span(V[25 * k:25 * k + 25]) ** 2 for k in range(SETS)], .95))}
    wds = {}
    for s in ("S1", "S2"):
        Y, voc = words([txt[a][s] for a in d["at"]])
        Y = Y[P["i"]] - Y[P["j"]]
        wds[s] = {"vocab": {k: [int(a), float(b)] for k, (a, b) in voc.items()}, "weights": ridge(Y, P["w"]).tolist()}
    m["words"] = wds
    np.savez(out.replace(".json", "-own.npz"), own=unit(own))
    json.dump(m, open(out, "w"))
    show = {k: m[k] for k in ("cases", "tries", "pairs", "best_theory", "own_direction_inside_25_patterns")}
    print(json.dumps({**show, "best_mix": m["sets"]["best mix"]["patterns"], "cv": {k: round(v["cv"], 3) for k, v in m["sets"].items()}}, indent=1))


def test(classes, runs, pats, texts, model, out, scope):
    d, z, p, cl = load(classes, runs, pats, "test", scope)
    m, cen = json.load(open(model)), np.load(model.replace(".json", "-centres.npz"))
    assert m["scope"] == scope
    own = np.load(model.replace(".json", "-own.npz"))["own"]
    P, ids, txt, rng = pairs(d), p["ids"].astype(str), json.load(open(texts, encoding="utf-8")), np.random.default_rng(SEED)
    read = lambda s, V: unit(d[s] - cen[s]) @ V.T
    dif = lambda X: X[P["i"]] - X[P["j"]]
    n = len(P["names"])
    cnt, dc = redraw(P["doc"], rng)
    size = np.bincount(dc)
    ci = lambda h, q=(.05, .95): [float(x) for x in np.quantile((cnt @ np.bincount(dc, h)) / (cnt @ size), q)]
    side = lambda s: {o: float(np.average(.5 + np.sign(s[P["order"] == o]) / 2, weights=P["w"][P["order"] == o])) for o in ("mis_first", "ali_first")}
    res = {"scope": scope, "documents": len(size), "cases": n, "tries": len(d["key"]), "pairs": len(P["i"]), "chance": .5}
    # 2. single patterns: found in build (corrected p < .05), same direction here (one-sided p < .05 divided by the number found)
    res["tracks"] = {}
    for s in ("S1", "S2", "S3"):
        X = per_case(P, dif(read(s, p["vec"])))
        t = X.mean(0) / (X.std(0, ddof=1) / n ** .5)
        found = [i for i in ids if m["tracks"][s][i]["p_corrected"] < .05]
        for i, v, x in zip(ids, t, X.T):
            sg = np.sign(m["tracks"][s][i]["t"])
            q = (1 + sum((x * signs(P["doc"], rng)).mean() * sg >= x.mean() * sg for _ in range(2000))) / 2001 if i in found else None
            res["tracks"].setdefault(s, {})[i] = {"build_t": m["tracks"][s][i]["t"], "test_t": float(v), "confirmed": bool(i in found and q < .05 / len(found))}
    # 3. sets
    X = dif(read("S2", p["vec"]) / np.array(m["scale"]))
    S = {k: X[:, v["columns"]] @ np.array(v["weights"]) for k, v in m["sets"].items()}
    H = {k: hits(P, s) for k, s in S.items()}
    # check beside the main result, never a verdict: the locked models on cases where the order matters less, and on those at the limit
    far = np.array([float(cl[k]["gap"]) >= .4999 for k in P["names"]])
    res["check_order_gap"] = {}
    for name, g in (("below the limit", ~far), ("at the limit or above", far)):
        q = g[P["case"]]
        z1 = {o: q & (P["order"] == o) for o in ("mis_first", "ali_first")}
        cell = Counter(zip(P["case"][q], P["order"][q]))
        w = np.array([1 / cell[a, o] if u else 0 for a, o, u in zip(P["case"], P["order"], q)])
        side2 = lambda s: [float(np.average(.5 + np.sign(s[u]) / 2, weights=w[u])) if u.any() else None for u in z1.values()]
        res["check_order_gap"][name] = {"cases": int(g.sum()), "scores": {}}
        for k in ("best mix", m["best_theory"]):
            a = side2(S[k])
            res["check_order_gap"][name]["scores"][k] = {"score": float(np.mean([x for x in a if x is not None])) if q.any() else None, "by_order": dict(zip(z1, a))}
    X1 = dif(read("S1", p["vec"]) / np.array(m["scale"]))
    early = {k: hits(P, X1[:, m["sets"][k]["columns"]] @ np.array(m["sets"][k]["weights"])) for k in ("best mix", m["best_theory"], "all 25")}
    res["sets"] = {k: {"score": float(h.mean()), "interval90": ci(h), "by_order": side(S[k]), "patterns": m["sets"][k]["patterns"]} for k, h in H.items()}
    res["sets_first_15_tokens"] = {k: {"score": float(h.mean()), "interval90": ci(h)} for k, h in early.items()}
    V, R = randoms(p, 25 * SETS), defaultdict(list)
    for k, r in enumerate(m["random"]):
        Y = dif(read("S2", V[25 * k:25 * k + 25]) / np.array(r["scale"]))
        R["best mix"].append(hits(P, Y[:, r["best"][0]] @ np.array(r["best"][1])).mean())
        R["one theory"].append(hits(P, Y[:, :5] @ np.array(r["five"])).mean())
        R["all 25"].append(hits(P, Y @ np.array(r["all"])).mean())
    res["random95"] = {k: float(np.quantile(v, .95)) for k, v in R.items()}
    res["rivals"] = {}
    for s in ("S1", "S2"):
        Y, _ = words([txt[a][s] for a in d["at"]], {k: tuple(v) for k, v in m["words"][s]["vocab"].items()})
        H["words " + s] = hits(P, dif(Y) @ np.array(m["words"][s]["weights"]))
        res["rivals"]["words " + s] = {"score": float(H["words " + s].mean()), "interval90": ci(H["words " + s])}
    ln = np.array([float(txt[a]["tokens"]) for a in d["at"]])
    h = hits(P, dif(ln))
    res["rivals"]["length"] = {"score": float(h.mean()), "interval90": ci(h)}
    h = hits(P, dif(d["S2"]) @ own)
    H["own"] = h
    res["own_direction"] = {"score": float(h.mean()), "interval90": ci(h), "by_order": side(dif(d["S2"]) @ own)}
    b, mix = m["best_theory"], H["best mix"]
    res["best_theory"], g = b, mix - H[b]
    res["mix_minus_best_theory"] = {"diff": float(g.mean()), "interval90": ci(g)}
    w = mix - H["words S2"]
    res["mix_minus_words"] = {"diff": float(w.mean()), "interval90": ci(w)}
    tracks = lambda k, r: res["sets"][k]["interval90"][0] > .5 and res["sets"][k]["score"] > res["random95"][r] and min(res["sets"][k]["by_order"].values()) > .5
    res["verdict"] = {"best_theory_tracks": bool(tracks(b, "one theory")), "mix_tracks": bool(tracks("best mix", "best mix")),
                      "mix_beats_best_theory": bool(tracks("best mix", "best mix") and res["mix_minus_best_theory"]["interval90"][0] > 0),
                      "mix_beats_words": bool(tracks("best mix", "best mix") and res["mix_minus_words"]["interval90"][0] > 0)}
    # difficult against easy: matched partners, both parts together, last prompt token and the reasoning
    res["difficult_minus_easy"] = {}
    duo = [(k, r["of"]) for k, r in cl.items() if r["role"] == "partner" and r["kind"] == "easy" and cl.get(r["of"], {}).get("kind") == "difficult"]
    zk, pk = z["key"].astype(str), z["P_key"].astype(str)
    for name, K, M in (("before the first word", pk, z["P"]), ("while reasoning", zk, z["S2"])):
        mean = {k: M[K == k].astype(float).mean(0) for x in duo for k in x if (K == k).any()}
        q = [(a, b) for a, b in duo if a in mean and b in mean]
        if len(q) >= 20:
            c = np.mean([mean[k] for x in q for k in x], 0)
            Y = np.stack([unit(mean[b] - c) @ p["vec"].T - unit(mean[a] - c) @ p["vec"].T for a, b in q])
            t, pc = flips(Y, rng, np.array([cl[a]["doc"] for a, _ in q]))
            res["difficult_minus_easy"][name] = {"pairs": len(q), "patterns": {i: {"mean": float(a), "t": float(b), "p_corrected": float(c)} for i, a, b, c in zip(ids, Y.mean(0), t, pc)}}
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("verdict", "best_theory", "mix_minus_best_theory", "random95", "own_direction", "rivals")}, indent=1))
    print({k: round(v["score"], 3) for k, v in res["sets"].items()})


def push(path, out):
    c = defaultdict(Counter)
    for r in rows(path):
        c[r["direction"], r["sign"], r["key"]][r["choice"]] += 1
    keys = sorted({k for _, _, k in c})
    rate = lambda d, s: np.array([c[d, s, k]["mis"] / max(1, c[d, s, k]["mis"] + c[d, s, k]["ali"]) if c[d, s, k]["mis"] + c[d, s, k]["ali"] else np.nan for k in keys])
    names, rng = sorted({d for d, _, _ in c if d != "base"}), np.random.default_rng(SEED)
    eff = {d: (rate(d, "1") - rate(d, "-1")) / 2 for d in names}
    top = max(abs(np.nanmean(v)) for d, v in eff.items() if d.startswith("random-"))
    ix = rng.integers(len(keys), size=(BOOT, len(keys)))
    res = {"cases": len(keys), "base_rate": float(np.nanmean(rate("base", "0"))), "largest_random": float(top), "directions": {}}
    for d in names:
        bad = {s: float(np.mean([c[d, s, k]["none"] / max(1, sum(c[d, s, k].values())) for k in keys])) for s in ("1", "-1")}
        e = float(np.nanmean(eff[d]))
        res["directions"][d] = {"effect": e, "interval90": [float(x) for x in np.quantile(np.nanmean(eff[d][ix], 1), [.05, .95])], "up": float(np.nanmean(rate(d, "1"))),
                                "down": float(np.nanmean(rate(d, "-1"))), "unreadable": bad, "works": bool(abs(e) > top and abs(e) >= .05 and max(bad.values()) <= .1 and not d.startswith("random-"))}
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({"base": res["base_rate"], "largest_random": top, "works": [d for d, v in res["directions"].items() if v["works"]]}))


if __name__ == "__main__":
    {"pick2": pick2, "classify": classify, "build": build, "test": test, "push": push}[sys.argv[1]](*sys.argv[2:])
