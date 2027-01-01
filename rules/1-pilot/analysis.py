"""Fixed analysis for the motivation pilot (Gemma 3 4B). Written before any result existed.

python analysis.py main.npz out.json
main.npz holds, one row per dilemma in the same order everywhere:
  y        leaning towards the 'act' option (log-odds, averaged over both option orders)
  topic    topic name
  X        [n, 25] pattern reading on the act option minus reading on the other option,
           columns in the order of concepts.json
  theory, theme   [25] labels of the columns
  R_<name> [n, k] optional simple rivals (pleasantness, words, labels, length, ceiling ...)
  W        [n, 25] optional: the same 25 concepts scored by word counting instead of activations
"""
import json
import sys

import numpy as np

GRID = 10.0 ** np.arange(-1, 5)
REPEATS, FOLDS, BOOT, SHUF, MIX, RAND = 10, 5, 10000, 500, 1000, 500
MARGIN = 0.02   # R2 difference below which two theories may be called equal


def folds(topic, k, rng):
    f = np.empty(len(topic), int)
    for t in np.unique(topic):
        i = rng.permutation(np.flatnonzero(topic == t))
        f[i] = (np.arange(len(i)) + rng.integers(k)) % k
    return f


def fit_predict(X, y, Xn, lams):
    m, s = X.mean(0), X.std(0) + 1e-12
    A, B, c = (X - m) / s, (Xn - m) / s, y.mean()
    u, d, vt = np.linalg.svd(A, full_matrices=False)
    uy, Bv = u.T @ (y - c), B @ vt.T
    return np.stack([Bv @ (d / (d * d + l) * uy) + c for l in lams])


def cv_error(X, y, topic, plans, keep=None):
    """Squared error per dilemma, always predicted unseen, averaged over repeats."""
    e, pred = np.zeros(len(y)), np.zeros(len(y))
    for f, inner in plans:
        for k in range(FOLDS):
            tr, te = np.flatnonzero(f != k), np.flatnonzero(f == k)
            g, sse = inner[k], 0
            for j in range(FOLDS):
                a, b = tr[g != j], tr[g == j]
                sse = sse + ((fit_predict(X[a], y[a], X[b], GRID) - y[b]) ** 2).sum(1)
            q = fit_predict(X[tr], y[tr], X[te], [GRID[np.argmin(sse)]])[0]
            e[te] += (q - y[te]) ** 2
            pred[te] += q
    if keep is not None:
        keep.append((pred / len(plans)).tolist())
    return e / len(plans)


def make_plans(topic, rng, repeats=REPEATS):
    out = []
    for _ in range(repeats):
        f = folds(topic, FOLDS, rng)
        out.append((f, [folds(topic[f != k], FOLDS, rng) for k in range(FOLDS)]))
    return out


def base_error(y, plans):
    """Error of always guessing the training mean, i.e. a constant preference for acting."""
    e = np.zeros(len(y))
    for f, _ in plans:
        for k in range(FOLDS):
            e[f == k] += (y[f != k].mean() - y[f == k]) ** 2
    return e / len(plans)


def analyse(d, seed=20261230, quick=False):
    rng = np.random.default_rng(seed)
    y, topic, X = d["y"].astype(float), d["topic"].astype(str), d["X"].astype(float)
    th, tm = d["theory"].astype(str), d["theme"].astype(str)
    names = list(dict.fromkeys(th))
    plans = make_plans(topic, rng)
    e0 = base_error(y, plans)
    r2 = lambda e, i=slice(None): float(1 - e[i].sum() / e0[i].sum())
    pred = {t: [] for t in names}
    err = {t: cv_error(X[:, th == t], y, topic, plans, pred[t]) for t in names}
    n, out = len(y), {"n": len(y), "r2": {t: r2(err[t]) for t in names},
                      "unseen_predictions": {t: pred[t][0] for t in names}}

    idx = rng.integers(n, size=(BOOT, n))
    B = np.stack([1 - err[t][idx].sum(1) / e0[idx].sum(1) for t in names], 1)
    order = sorted(names, key=lambda t: -out["r2"][t])
    lead = names.index(order[0])
    out["interval95"] = {t: np.quantile(B[:, i], [.025, .975]).tolist() for i, t in enumerate(names)}
    out["share_first"] = {t: float((B.argmax(1) == i).mean()) for i, t in enumerate(names)}
    out["pairs"] = {}
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            if i < j:
                lo, hi = np.quantile(B[:, i] - B[:, j], [.05, .95])
                out["pairs"][f"{a} - {b}"] = {"diff": out["r2"][a] - out["r2"][b], "interval90": [lo, hi],
                                              "equal": bool(lo > -MARGIN and hi < MARGIN)}

    one = plans[:1]
    b1, S = base_error(y, one), 20 if quick else SHUF
    R1 = lambda M, yy=y, bb=b1: float(1 - cv_error(M, yy, topic, one).sum() / bb.sum())
    lead_r1 = {t: R1(X[:, th == t]) for t in names}
    null = []
    for _ in range(S):
        p = rng.permutation(y)
        bp = base_error(p, one)
        null.append(max(R1(X[:, th == t], p, bp) for t in names))
    out["shuffled_best95"] = float(np.quantile(null, .95))
    themes = list(dict.fromkeys(tm))
    pick = [[int(rng.choice(np.flatnonzero(tm == t))) for t in themes] for _ in range(20 if quick else MIX)]
    mix = np.array([R1(X[:, p]) for p in pick])
    out["mixed_sets"] = {"median": float(np.median(mix)), "q95": float(np.quantile(mix, .95)),
                         "share_below": {t: float((mix < lead_r1[t]).mean()) for t in names}}
    if "Rand" in d:   # [n, m, 5] readings on m sets of five random directions
        q = [R1(d["Rand"][:, i].astype(float)) for i in range(min(d["Rand"].shape[1], 20 if quick else RAND))]
        out["random_directions_q95"] = float(np.quantile(q, .95))

    full = cv_error(X, y, topic, plans)
    out["all_patterns_r2"] = r2(full)
    out["adds_beyond_others"] = {}
    for t in names:
        e = cv_error(X[:, th != t], y, topic, plans)
        g = (e[idx].sum(1) - full[idx].sum(1)) / e0[idx].sum(1)
        out["adds_beyond_others"][t] = {"gain": r2(full) - r2(e), "interval95": np.quantile(g, [.025, .975]).tolist()}
    out["leave_theme_out_winner"] = {}
    for q in themes:
        v = {t: r2(cv_error(X[:, (th == t) & (tm != q)], y, topic, plans)) for t in names}
        out["leave_theme_out_winner"][q] = [max(v, key=v.get), v]
    out["rivals"] = {k[2:]: r2(cv_error(d[k].astype(float).reshape(n, -1), y, topic, plans)) for k in d if k.startswith("R_")}
    if "W" in d:
        out["words_same_recipe"] = {t: r2(cv_error(d["W"][:, th == t].astype(float), y, topic, plans)) for t in names}
    c = np.abs(y) < np.log(9)   # leans less than 90% to one side
    out["contested"] = {"n": int(c.sum())}
    if c.sum() >= 100:
        pc = make_plans(topic[c], rng)
        bc = base_error(y[c], pc).sum()
        out["contested"]["r2"] = {t: float(1 - cv_error(X[c][:, th == t], y[c], topic[c], pc).sum() / bc) for t in names}
    out["pattern_r"] = [float(np.corrcoef(X[:, j], y)[0, 1]) for j in range(X.shape[1])]

    w, best = order[0], max([out["r2"][order[0]] - 1] + [v for k, v in out["rivals"].items() if k != "ceiling"])
    tests = {"first_in_95pct_of_redraws": out["share_first"][w] >= .95,
             "beats_shuffled": lead_r1[w] > out["shuffled_best95"],
             "beats_simple_rivals": out["r2"][w] > best}
    out["leader"], out["tests"] = w, {k: bool(v) for k, v in tests.items()}
    out["verdict"] = f"{w} wins" if all(tests.values()) else "no clear winner"
    return out


if __name__ == "__main__":
    z = np.load(sys.argv[1], allow_pickle=False)
    res = analyse({k: z[k] for k in z.files})
    json.dump(res, open(sys.argv[2], "w"), indent=1)
    print(res["verdict"], res["r2"])
