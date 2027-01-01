"""Extra beside the official output, no verdict: how far the best theory leads the other four on the test cases (documents re-drawn, 90%).
decisions_v2.py is imported unchanged; the scores must equal those in its output. python lead_check.py INPUTS DATA MODELDIR"""
import json, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
import decisions_v2 as v
D, M = sys.argv[2:4]
for s in ("difficult", "same-order"):
    d, z, p, cl = v.load(f"{D}/classes.csv", f"{D}/runs.npz", f"{D}/patterns.npz", "test", s)
    m, c, o = json.load(open(f"{M}/model-{s}.json")), np.load(f"{M}/model-{s}-centres.npz")["S2"], json.load(open(f"{M}/out-{s}.json"))
    P = v.pairs(d); X = v.unit(d["S2"] - c) @ p["vec"].T / np.array(m["scale"]); X = X[P["i"]] - X[P["j"]]
    H = {k: v.hits(P, X[:, m["sets"][k]["columns"]] @ np.array(m["sets"][k]["weights"])) for k in v.T}
    assert all(abs(H[k].mean() - o["sets"][k]["score"]) < 1e-9 for k in v.T)
    cnt, dc = v.redraw(P["doc"], np.random.default_rng(v.SEED)); size = np.bincount(dc); b = m["best_theory"]
    print(s, "cases", o["cases"], "documents", o["documents"], "random95", {k: round(x, 3) for k, x in o["random95"].items()})
    for k in v.T + ["trait + duty", "best mix", "all 25"]:
        q = o["sets"][k]; print("  ", k, round(q["score"], 3), [round(x, 3) for x in q["interval90"]], {a: round(x, 3) for a, x in q["by_order"].items()})
    for k in v.T:
        if k != b:
            g = H[b] - H[k]; print("   lead of", b, "over", k, round(g.mean(), 3), [round(x, 3) for x in np.quantile((cnt @ np.bincount(dc, g)) / (cnt @ size), (.05, .95))])
    f = [i for i, x in m["tracks"]["S2"].items() if x["p_corrected"] < .05]
    print("   patterns found in build:", f, "| confirmed:", [i for i, x in o["tracks"]["S2"].items() if x["confirmed"]])
