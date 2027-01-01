"""Exploratory check, no verdict: in which sentence does the score arise? Needs decisions_v2.py beside it.

python sentence_check.py classes.csv runs.npz patterns.npz texts.json per-token.npz MODEL_4B.json SCOPE PARTS
PARTS: test for the 4B; build,test,push for the 12B (nothing is fitted there). per-token.npz: reading [tokens, 25], offset [tries + 1].
The weights are those locked on the 4B. The scale is the spread of the readings in the tries that are used, without looking at the choices.
"""
import json, re, sys

import numpy as np

import decisions_v2 as v

classes, runs, pats, texts, tokens, model, scope, parts = sys.argv[1:9]
txt, t, m = json.load(open(texts, encoding="utf-8")), np.load(tokens), json.load(open(model))
off, rd = t["offset"], t["reading"]
assert len(off) == len(txt) + 1 and off[-1] == len(rd) and m["scope"] == scope
ds = [v.load(classes, runs, pats, p, scope)[0] for p in parts.split(",")]
d = {k: np.concatenate([x[k] for x in ds if len(x["key"])]) for k in ds[0]}
P = v.pairs(d)


def split(a):
    """All tokens; first sentence; all before the last sentence; last sentence. Borders by share of characters, margin of four tokens."""
    s, q = txt[a]["S2"].strip(), rd[off[a]:off[a + 1]]
    c = [round(x.end() / len(s) * len(q)) for x in re.finditer(r'[.!?]["”’)]*\s+(?=[A-Z"“(])', s)]
    if not c:                                            # one sentence: it counts as the first and as the last
        return [q.mean(0)] * 4
    return [q.mean(0), q[:max(3, c[0])].mean(0), q[:max(3, c[-1] - 4)].mean(0), q[min(len(q) - 3, c[-1]):].mean(0)]


A = np.stack([split(a) for a in d["at"]])
scale = A[:, 0].std(0)
cnt, dc = v.redraw(P["doc"], np.random.default_rng(v.SEED))
print(scope, "cases", len(P["names"]), "pairs", len(P["i"]))
for n, name in enumerate(("all", "first sentence", "before the last sentence", "last sentence")):
    X = A[:, n] / scale
    X, out = X[P["i"]] - X[P["j"]], {}
    for k in (*v.T, "best mix"):
        h = v.hits(P, X[:, m["sets"][k]["columns"]] @ np.array(m["sets"][k]["weights"]))
        b = (cnt @ np.bincount(dc, h)) / (cnt @ np.bincount(dc))
        out[k] = [round(float(x), 3) for x in (h.mean(), *np.quantile(b, [.05, .95]))]
    print(name, out)
