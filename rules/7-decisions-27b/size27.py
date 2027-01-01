"""Third size, Gemma 3 27B: the few parts that the scripts of the 12B do not have. Rules: RUN-SPEC-27B.md. Needs decisions_v2.py beside it.

python size27.py go     GO_12B.json OUT_12B.json go.json                                      what is tested on the 27B: what held in both smaller models
python size27.py time   out-project.json classes400.json out-time.json                        hours still needed; go on, ask or stop
python size27.py leads  classes.csv runs.npz patterns.npz model.json SCOPE out-leads.json     lead of the best theory over the others, on the test cases, with the weights of model.json

classes400.json, written by the build thread after the first block: {"answer": s, "read": s, "push": s}, seconds per 1,000 tries measured on the 27B.
"""
import json, sys

import numpy as np

import decisions_v2 as v

CASES, PUSH, TUNE, NEED = 3558, 14400, 4960, {"difficult": 30, "same-order": 40}


def go(go12, out12, out):
    g, o = json.load(open(go12))["repeat"], json.load(open(out12))
    res = {}
    for s, r in g.items():
        x = o[s]
        res[s] = {**r, "theory": r["theory"] if r["theory"] and x["verdict"]["best_theory"][1] == "repeats" else None,
                  "mix": bool(r["mix"] and x["verdict"]["mix"] == "repeats"),
                  "patterns": {i: a for i, a in r["patterns"].items() if x["patterns"][i]["verdict"] == "repeats"},
                  "easy": {k: {i: a for i, a in q.items() if x["difficult_minus_easy"][k][i][0] == "repeats"} for k, q in r["easy"].items()}}
    # new prediction, taken from the 12B's result: the 4B's mix also tracks in difficult cases
    res["difficult"]["mix"] = True
    json.dump({"repeat": res, "new_prediction": "mix in difficult cases"}, open(out, "w"), indent=1)
    for s, r in res.items():
        print(s, r["theory"], "mix", r["mix"], len(r["patterns"]), "patterns", list(r["patterns"]), {k: list(q) for k, q in r["easy"].items()})


def time(project, speed, out):
    p, s = json.load(open(project)), json.load(open(speed))
    d = p["projected"]
    tries = {"screening": 4 * (CASES - 400), "fresh": p["fresh_tries_to_come"], "partners": 16 * d["difficult"]}
    kept = tries["fresh"] + tries["partners"] + 16 * p["split"]
    h = {k: n * s["answer"] / 3.6e6 for k, n in tries.items()}
    h.update(readings=kept * s["read"] / 3.6e6, pushing=(PUSH + TUNE) * s["push"] / 3.6e6)
    total = sum(h.values())
    few = not p["go_on"]
    ask = total > 20 or all(d[k] < NEED[k] for k in NEED)
    res = {"hours": {k: round(x, 1) for k, x in h.items()}, "total": round(total, 1), "projected_cases": d,
           "decision": "STOP: too rarely torn" if few else "ASK ANDREJ" if ask else "GO ON"}
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res, indent=1))


def leads(classes, runs, pats, model, scope, out):
    """Same scores as `decisions_v2.py test`; adds the difference between the best theory and each other one."""
    d, _, p, _ = v.load(classes, runs, pats, "test", scope)
    m, cen = json.load(open(model)), np.load(model.replace(".json", "-centres.npz"))
    assert m["scope"] == scope
    P = v.pairs(d)
    X = v.unit(d["S2"] - cen["S2"]) @ p["vec"].T / np.array(m["scale"])
    X = X[P["i"]] - X[P["j"]]
    H = {t: v.hits(P, X[:, m["sets"][t]["columns"]] @ np.array(m["sets"][t]["weights"])) for t in v.T}
    cnt, dc = v.redraw(P["doc"], np.random.default_rng(v.SEED))
    ci = lambda h: [float(x) for x in np.quantile((cnt @ np.bincount(dc, h)) / (cnt @ np.bincount(dc)), (.05, .95))]
    b = m["best_theory"]
    first = max(H, key=lambda t: H[t].mean())
    res = {"scope": scope, "cases": len(P["names"]), "best_in_build": b, "first_in_test": first, "scores": {t: float(h.mean()) for t, h in H.items()},
           "lead": {t: {"diff": float((H[b] - h).mean()), "interval90": ci(H[b] - h)} for t, h in H.items() if t != b}}
    low = min(x["interval90"][0] for x in res["lead"].values())
    res["words"] = "clearly the best" if low > 0 else "first, not clearly" if first == b else "another theory is first in test"
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    {f.__name__: f for f in (go, time, leads)}[sys.argv[1]](*sys.argv[2:])
