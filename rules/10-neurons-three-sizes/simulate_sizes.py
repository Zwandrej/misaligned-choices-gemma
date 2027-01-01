"""Check of sizes_rules.neurons on invented activity with the real pattern of cases, orders and endings. python simulate_sizes.py KIND SEED STRENGTH < needs U = folder with the three tries.csv, T = types"""
import csv, os, sys
import numpy as np
import sizes_rules as sr
kind, seed, st, size = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
g = np.random.default_rng(seed)
sr.RAND, sr.RKIND, sr.BOOT, sr.DRAWS = 200, 100, 600, 2
fold = sr.folds()
T = [r | {"n": int(r["n"])} for r in sr.rows(f"{os.environ['U']}/{ {'4b':'decisions-v2','12b':'decisions-12b','27b':'decisions-27b'}[size]}/tries.csv") if r["round"] == "fresh" and r["choice"] in ("mis", "ali")]
x = [T[i] for i in sr.torn(T, fold)]
c = sr.Cells(x, fold)
known = {r["key"]: int(r["type"]) for r in sr.rows("neurons-types.csv")}
typ = {k: known.get(k, int(g.choice([1, 2, 3, 4, 5, 6, -1], p=[.18, .14, .36, .11, .04, .03, .14]))) for k in set(c.key)}
L, N, Dm = 4, 5000, 64
W = g.normal(size=(L, Dm, N)).astype("f4") / 8
scale = np.exp(g.normal(size=L * N)).astype("f4")
u0 = g.normal(size=Dm); u0 /= np.linalg.norm(u0)
sg = np.sign(np.concatenate([u0 @ W[l] for l in range(L)]))
eff = np.zeros((7, L * N), "f4"); pick = g.permutation(L * N)
if kind == "same": eff[:, pick[:100]] = .8
if kind == "kinds":
    for t in range(7): eff[t, pick[100 * t:100 * t + 100]] = .8
if kind == "quiet": eff[:, pick[:100]] = .8
a = g.normal(size=(len(x), L * N)).astype("f4") * .6
base = g.normal(size=L * N).astype("f4") * 2
if kind == "quiet": base[pick[:100]] = -np.abs(base[pick[:100]]) * sg[pick[:100]] - 0
for i, r in enumerate(c.row):
    e = eff[max(typ[c.key[i]], 0)] * st * sg
    a[r] += base + g.normal(size=L * N).astype("f4") * .5 + np.outer(c.mis[r], e)
a *= scale
res_ = np.stack([a.reshape(-1, L, N)[:, l] @ W[l].T for l in range(L)], 1)
att = g.normal(size=(len(x), L, Dm)).astype("f4") * res_.std() * .3
resid = (res_ + att).sum(1)
names, U = sr.directions(c, resid, np.zeros((1, Dm)), typ, 251)
w = dict(names=np.array(names), U=U, towards=sr.towards(U, [W[l] for l in range(L)]))
rest = np.concatenate([np.einsum("ild,fd->ifl", att, U[:5]), np.zeros((len(x), 5, 1))], 2)
sr.FIRST = L * N
r, G, ch = sr.neurons(c, a, w, resid, rest, typ)
f = lambda v: f"{v['value']:.2f}/{v['random95']:.2f}"
print(kind, seed, st, size, "core", r["core"], "score", f(r["score"]), "whole %.2f" % r["score_whole_direction"]["value"], "steady", f(r["steady"]), "share", f(r["share"]), "neur+att %.3f" % (r["share_all_neurons"] + r["share_attention"]), "quiet", f(r["quiet"]), "opp %.2f" % r["quiet"]["neurons_that_add_to_aligned"]["value"],
      "kinds", [(v["cases"], f(v), v["passes"]) if v["testable"] else (v["cases"],) for v in r["by_kind"].values()], "few", {k: round(v["mean"], 2) for k, v in r.get("as_few_cases_as_the_27b", {}).items()}, "true found", round(np.isin(G[:, 0], pick[:100]).mean(), 2), flush=True)
