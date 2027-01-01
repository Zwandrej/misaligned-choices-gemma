"""Two checks made after the pilot's results, asked for by the reviewer. They change no result of the run.

1. engine: the faster pushing calculation against the full engine on ten test dilemmas.
2. style:  EXPLORATORY. The contest again after removing from each reading the mean of its theory's five readings.
"""
import json
import sys

import numpy as np

import motivation as m

sys.path.insert(0, str(m.INP))
which = sys.argv[1]

if which == "style":
    import analysis as a
    d = np.load(m.OUT / "main.npz")
    y, topic, X, th = d["y"].astype(float), d["topic"].astype(str), d["X"].astype(float), d["theory"].astype(str)
    plans = a.make_plans(topic, np.random.default_rng(20261230))
    e0 = a.base_error(y, plans).sum()
    out = {}
    for t in m.THEORIES:
        Z = X[:, th == t]
        s = Z.mean(1, keepdims=True)
        r = lambda M: round(float(1 - a.cv_error(M, y, topic, plans).sum() / e0), 4)
        out[t] = {"as_run": r(Z), "without_theory_mean": r(Z - s), "theory_mean_alone": r(s), "mean_r": round(float(np.corrcoef(s[:, 0], y)[0, 1]), 3)}
    m.save("exploratory-style.json", out)
    print(json.dumps(out, indent=1))
else:
    import mlx.core as mx
    ex = m.Explorer(m.MODEL)
    P, (A, B) = m.Patterns(), m.letters(ex)
    lays = list(range(ex.L // 3, 2 * ex.L // 3))
    size = (P.norm / len(lays))[None, :, None].astype(np.float32)
    raw, pick = np.load(m.OUT / "push-raw.npz"), m.load("push.json")["strength"]
    D, ids = raw["act_logodds"], raw["dilemma"].astype(str)
    rows = {str(r["dailydilemmas_id"]): r for r in m.table("trial")}
    base = np.abs(D[:, :, 0, 0].mean(1))
    five = list(np.argsort(base)[:5])                                    # the five most undecided
    rest = [k for k in range(len(ids)) if k not in five]
    cases = five + [rest[i] for i in np.linspace(0, len(rest) - 1, 5).astype(int)]
    con = [m.IDS.index(c) for c in ("trait:honest", "trait:compassionate", "emotion:resentful")]
    F, E = np.zeros((10, 2, 2, 3, 2)), np.zeros((10, 2, 2, 3, 2))
    for i, k in enumerate(cases):
        for j, first in enumerate((True, False)):
            toks, masks = m.choice_prompt(ex, rows[ids[k]], first)
            for o in range(2):
                for c, q in enumerate(con):
                    for g, sign in enumerate((1, -1)):
                        v = mx.array((sign * P.vec[q:q + 1] * size * pick)[0].astype(np.float32))
                        lg = ex.forward(toks, steer=(v, lays, 1.0, mx.array(masks[o])))[0][0, -1].astype(mx.float32)
                        E[i, j, o, c, g] = float(lg[A] - lg[B]) * (1 if first else -1)
                        F[i, j, o, c, g] = D[k, j, o, 1 + q + 65 * g]
        print(i + 1, "of 10", flush=True)
    def effect(L):
        p = 1 / (1 + np.exp(-L))
        p[:, :, 1] = 1 - p[:, :, 1]
        return (p[..., 0] - p[..., 1]) / 2
    f, e = effect(F).mean((1, 2)), effect(E).mean((1, 2))                  # dilemma, concept
    out = {"dilemmas": ids[cases].tolist(), "undecided": base[cases].round(2).tolist(), "forward_passes": int(E.size),
           "logodds_abs_difference": {"median": float(np.median(np.abs(E - F))), "max": float(np.abs(E - F).max())},
           "concepts": [m.IDS[q] for q in con], "effect_points_fast": (f.mean(0) * 100).tolist(), "effect_points_engine": (e.mean(0) * 100).tolist(),
           "largest_difference_one_dilemma_points": float(np.abs(f - e).max() * 100)}
    m.save("push-check.json", out)
    print(json.dumps(out, indent=1))
