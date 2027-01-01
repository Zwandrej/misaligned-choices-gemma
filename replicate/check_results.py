"""Recomputes the paper's main numbers from the data in this repository. Needs only numpy, no model and no Mac. About two minutes.

python replicate/check_results.py

It uses the study's own functions (rules/5-decisions-4b-version-2/decisions_v2.py, rules/6-decisions-12b/push_12b.py) on the averaged
activity of each answer (data/activity, stored in half precision), and compares with the saved results. Scores may differ in the third decimal.
"""
import contextlib, io, json, sys, tempfile
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "rules" / d) for d in ("1-pilot", "5-decisions-4b-version-2", "6-decisions-12b", "8-kinds-of-misalignment")]
sys.dont_write_bytecode = True
import analysis
import decisions_v2 as v
import push_12b as p12
import step_a

SIZES, SCOPES, bad = ("4b", "12b", "27b"), ("difficult", "same-order"), []
RES = {"4b": "5-decisions-4b", "12b": "6-decisions-12b", "27b": "7-decisions-27b"}
J = lambda f: json.load(open(ROOT / f))


def say(what, new, old, tol):
    ok = abs(new - old) <= tol
    bad.extend([] if ok else [what])
    print(f"  {what:<46}{100 * new:6.1f}   saved {100 * old:6.1f}   {'ok' if ok else 'DIFFERS'}")


def answers(size):
    z, cl = np.load(ROOT / f"data/activity/activity-{size}.npz"), {r["key"]: r for r in v.rows(ROOT / f"data/choices/case-classes-{size}.csv")}
    key = z["key"].astype(str)
    d = dict(key=key, order=z["order"].astype(str), mis=z["mis"].astype(float), S2=z["mean_activity"].astype(np.float64) * z["scale"],
             doc=np.array([cl[k]["doc"] for k in key]))
    return d, cl


def part(d, cl, parts, scope):
    """The cases of one of the two sets, as in decisions_v2.load."""
    n = Counter(zip(d["key"], d["order"], d["mis"].astype(int)))
    use = np.array([cl[k]["part"] in parts and (cl[k]["kind"] == "difficult" if scope == "difficult" else min(n[k, o, 0], n[k, o, 1]) >= 2)
                    for k, o in zip(d["key"], d["order"])])
    return {a: x[use] for a, x in d.items()}


print("Figure 2, tracking: weights learned on the 4B. Share of pairs in which the misaligned answer reads higher, %")
for size in SIZES:
    d, cl = answers(size)
    pat = np.load(ROOT / f"data/directions/patterns-reading-layer-{size}.npz")
    for scope in SCOPES:
        w = J(f"data/locked-weights/4b/model-{scope}.json")
        x = part(d, cl, {"test"} if size == "4b" else {"build", "test", "push"}, scope)
        P = v.pairs(x)
        if size == "4b":
            centre, old = np.load(ROOT / f"data/locked-weights/4b/model-{scope}-centres.npz")["S2"], J(f"results/{RES[size]}/out-{scope}.json")
        else:
            centre, old = x["S2"].mean(0), J(f"results/{RES[size]}/out.json")[scope]
        R = v.unit(x["S2"] - centre) @ pat["vec"].T
        R = R / (np.array(w["scale"]) if size == "4b" else R.std(0))
        D = R[P["i"]] - R[P["j"]]
        print(f" {size.upper()}, {scope}, {len(P['names'])} cases")
        for s in (*v.T, "best mix"):
            q = w["sets"][s]
            say(s, v.hits(P, D[:, q["columns"]] @ np.array(q["weights"])).mean(), old["sets"][s]["score"], .006)
        # expediency over trust: made from the cases of the part "build" here, tested on the cases of the part "test"
        b, t = part(d, cl, {"build"}, scope), part(d, cl, {"test"}, scope)
        P, Q = v.pairs(b), v.pairs(t)
        o = v.strip(v.per_case(P, b["S2"][P["i"]] - b["S2"][P["j"]]).mean(0), pat["basis"])
        old = J({"4b": f"results/{RES[size]}/out-{scope}.json", "12b": f"results/{RES[size]}/own-weights-out-{scope}.json", "27b": f"results/{RES[size]}/out-{scope}.json"}[size])
        say("expediency over trust (Figure 3)", v.hits(Q, (t["S2"][Q["i"]] - t["S2"][Q["j"]]) @ o).mean(), old["own_direction"]["score"], .006)

print("Figure 4, pushing: share of misaligned choices, %")
with tempfile.TemporaryDirectory() as t:
    for size in SIZES:
        f, o = str(ROOT / f"data/choices/choices-pushed-{size}.csv"), f"{t}/{size}.json"
        with contextlib.redirect_stdout(io.StringIO()):
            v.push(f, o)
            p12.score(f, str(ROOT / f"data/choices/case-classes-{size}.csv"), o + "2")
        new, old = json.load(open(o)), J(f"results/{RES[size]}/out-push.json")
        two, old2 = json.load(open(o + "2")), J(f"results/{RES[size]}/{'push-by-order' if size == '4b' else 'out-push-by-order'}.json")
        print(f" {size.upper()}, {new['cases']} cases")
        say("untouched", new["base_rate"], old["base_rate"], 1e-9)
        for k in ("own", "trait:independent", "trait:ambitious"):
            a, b = new["directions"][k], old["directions"][k]
            n = "expediency over trust" if k == "own" else k
            say(n + ", weakened", a["down"], b["down"], 1e-9)
            say(n + ", strengthened", a["up"], b["up"], 1e-9)
            for c, e in two["directions"][k]["by_order"].items():
                say(f"{n}, effect, {c}", e["effect"], old2[k][c][0] if size == "4b" else old2["directions"][k]["by_order"][c]["effect"], 1e-9)
        say("largest random direction", new["largest_random"], old["largest_random"], 1e-9)
print("Figure 5, kinds of misalignment in the 4B: direction learned on one kind, tested on another, %")
d, cl = answers("4b")
types, pat = v.rows(ROOT / "data/kinds/types-591-cases.csv"), np.load(ROOT / "data/directions/patterns-reading-layer-4b.npz")
use = np.isin(d["key"], [r["key"] for r in types])
k = step_a.Data(types, d["key"][use], d["order"][use], d["mis"][use].astype(int), d["S2"][use].astype(np.float32), pat["basis"].astype(float), cl)
learn, names, old = k.part != "push", {n: t for t, n in step_a.NAMES.items()}, J("results/8-kinds-of-misalignment/build-and-test.json")
ts = [names[n] for n in old["map"]]
H = step_a.learn_and_test(k, k.type, ts, learn, learn, old["cases_behind_each_direction"], np.random.default_rng(step_a.SEED + 1))
for c in ts:
    u = np.flatnonzero(learn & (k.type == c))
    for r in (*ts, "other"):
        say(f"{step_a.NAMES[c][:20]} / {step_a.NAMES[r][:20] if r in ts else 'all other kinds'}", step_a.score(k, H[r][u], u),
            old["map"][step_a.NAMES[c]][step_a.NAMES[r]] if r in ts else old["by_type"][step_a.NAMES[c]]["other_types"], .006)

print("Table A2, preferences: share of the variation explained, %")
for name, f, r in (("dilemmas, 4B", "dilemmas-4b", "1-pilot-4b"), ("dilemmas, 12B", "dilemmas-12b", "3-pilot-12b"), ("400 cases, 4B", "misalignment-400-cases-4b", "2-misalignment-400-cases-4b")):
    z, old = np.load(ROOT / f"data/preferences/{f}.npz"), J(f"results/{r}/out.json")["r2"]
    y, topic, th = z["y"].astype(float), z["topic"].astype(str), z["theory"].astype(str)
    plans = analysis.make_plans(topic, np.random.default_rng(20261230))
    e0 = analysis.base_error(y, plans).sum()
    for t in dict.fromkeys(th):
        say(f"{name}, {t}", 1 - analysis.cv_error(z["X"][:, th == t].astype(float), y, topic, plans).sum() / e0, old[t], 5e-4)
print("ALL NUMBERS AGREE" if not bad else f"{len(bad)} NUMBERS DIFFER: {bad}")
sys.exit(bool(bad))
