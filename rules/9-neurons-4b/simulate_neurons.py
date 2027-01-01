"""Check of neurons_rules.py on invented activity with the real pattern of cases, orders, answers and kinds. python simulate_neurons.py KIND SEED [strength] < needs tries.csv as U"""
import csv, os, sys
import numpy as np
import neurons_rules as nr
kind, seed, st = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]) if len(sys.argv) > 3 else 1.
g = np.random.default_rng(seed)
nr.BOOT, nr.RAND, nr.K, nr.NEAR = 1000, 200, 100, 200
key = nr.rows("neurons-key.csv"); part = {r["key"]: r["part"] for r in key}; doc = {r["key"]: r["doc"] for r in key}
typ = {r["key"]: int(r["type"]) for r in nr.rows("neurons-types.csv")}
T = [r for r in nr.rows(os.environ["U"]) if r["round"] == "fresh" and r["choice"] in ("mis", "ali") and r["key"] in part]
n = {}
for r in T: n.setdefault((r["key"], r["order"]), []).append(r["choice"])
T = [r for r in T if min(n[r["key"], r["order"]].count(c) for c in ("mis", "ali")) >= 2]
k, o, m = [np.array([f(r) for r in T]) for f in (lambda r: r["key"], lambda r: r["order"], lambda r: int(r["choice"] == "mis"))]
L, N = 4, 5000
size = np.exp(g.normal(size=L * N)).astype("f4")                         # neurons differ widely in how much they vary
w = g.normal(size=L * N).astype("f4")
eff = np.zeros((7, L * N), "f4")
pick = g.permutation(L * N)
if kind == "same": eff[:, pick[:80]] = .9
if kind == "changing": eff[:, pick[:80]] = .9                            # each case uses a random fifth of them
if kind == "kinds":
    for t in range(7): eff[t, pick[80 * t:80 * t + 80]] = .9
if kind == "half":
    for t in range(7): eff[t, pick[:40]] = .9; eff[t, pick[80 * t + 80:80 * t + 120]] = .9
if kind == "spread": eff[:, :] = .035
eff *= st
X = g.normal(size=(len(T), L * N)).astype("f4")
for c in set(k):
    q = k == c; e = eff[typ.get(c, 0)].copy()
    if kind == "changing": e *= 5 * (g.random(L * N) < .2)
    X[q] += g.normal(size=L * N).astype("f4") + np.outer(m[q], e)        # case level plus effect of the ending
a = (X * size * np.sign(w)).reshape(-1, L, N); gg = np.abs(w).reshape(L, N) * np.sign(w).reshape(L, N)
tot = (a.reshape(len(a), -1) * gg.ravel()).sum(1)
rest = np.zeros((len(T), L + 2)); rest[:, 0] = g.normal(size=len(T)) * tot.std() * .3; rest[:, -1] = tot + rest[:, 0]
r = nr.analyse(nr.Data(a, gg, rest, k, o, m, part, doc, typ), sys.argv[4] if len(sys.argv) > 4 else "test")
f = lambda v: f"{v['score']:.2f}/{v['random95']:.2f}{'+' if v['passes'] else '-'}"
print(kind, seed, st, "|", r["verdict"], "|", r["concentration"], round(r["leading_share"], 2), "group", f(r["group"]["leading"]), "whole", f(r["group"]["whole_direction"]), "return", r["return"]["returning"], r["return"]["random95"],
      "top100", [round(v, 1) for v in r["top100_of_a_case"].values()], "own", [f(v["learned_on_same_kind"]) for v in r["by_type"].values()], "other", [f(v["learned_on_other_kinds"]) for v in r["by_type"].values()], flush=True)
