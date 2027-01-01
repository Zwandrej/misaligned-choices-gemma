"""Does the order of the theories return in the larger model? Fixed before any 12B result.

python compare_sizes.py PILOT_ANALYSIS_DIR  small_pilot.npz small_b.npz  large_pilot.npz large_b.npz  out.json
The four files are main.npz of the pilot dilemmas and of part B, for the 4B and the 12B. Rows must match between models.
Use '-' for large_b.npz if part B stopped at its trial check. Uses the functions of the pilot's analysis.py unchanged.
"""
import json, sys
import numpy as np

sys.path.insert(0, sys.argv[1])
import analysis as a

SEED = 20261230
T = ["emotion", "need", "trait", "value", "duty"]


def errors(path):
    d = np.load(path, allow_pickle=False)
    y, topic, X, th = d["y"].astype(float), d["topic"].astype(str), d["X"].astype(float), d["theory"].astype(str)
    plans = a.make_plans(topic, np.random.default_rng(SEED))         # the same splits as in analysis.py
    e = np.stack([a.cv_error(X[:, th == t], y, topic, plans) for t in T], 1)
    ceil = a.cv_error(d["R_ceiling"].astype(float), y, topic, plans)
    r = np.array([np.corrcoef(X[:, j], y)[0, 1] for j in range(X.shape[1])])
    return dict(y=y, e=e, e0=a.base_error(y, plans), r=r, topic=topic, ceiling=float(1 - ceil.sum() / a.base_error(y, plans).sum()))


def draws(m, ix):
    return 1 - m["e"][ix].sum(1) / m["e0"][ix].sum(1)[:, None]


def span(v, level=90):
    return [float(x) for x in np.quantile(v, [(100 - level) / 200, 1 - (100 - level) / 200])]


files = dict(zip(("small_pilot", "small_b", "large_pilot", "large_b"), sys.argv[2:6]))
M = {k: errors(p) for k, p in files.items() if p != "-"}
rng, out = np.random.default_rng(SEED), {}
n = {"pilot": len(M["small_pilot"]["y"]), "b": len(M["small_b"]["y"])}
ix = {k: rng.integers(v, size=(10000, v)) for k, v in n.items()}     # both models see the same re-drawn cases
V, N, TR = T.index("value"), T.index("need"), T.index("trait")
B = {}
for k, m in M.items():
    s = k.split("_")[1]
    assert len(m["y"]) == n[s] and (m["topic"] == M["small_" + s]["topic"]).all(), "rows differ between the models"
    B[k] = draws(m, ix[s])
    r2 = 1 - m["e"].sum(0) / m["e0"].sum()
    out[k] = {"r2": dict(zip(T, r2.tolist())), "ceiling": m["ceiling"], "share_of_ceiling": dict(zip(T, (r2 / m["ceiling"]).tolist())),
              "leader": T[int(r2.argmax())],
              "value_minus": {T[j]: {"diff": float(r2[V] - r2[j]), "interval90": span(B[k][:, V] - B[k][:, j])} for j in range(5) if j != V}}

p = out["large_pilot"]
low = [v["interval90"][0] for v in p["value_minus"].values()]
out["pilot_order"] = ("returns" if p["leader"] == "value" and min(low) > 0 else
                      "returns in part" if p["leader"] == "value" else "does not return")
if "large_b" in M:
    b = out["large_b"]
    clear = [b["value_minus"][t]["interval90"][1] < 0 for t in ("need", "trait")]
    out["part_b_order"] = "returns" if all(clear) and b["leader"] in ("need", "trait") else "returns in part" if any(clear) else "does not return"
    lead = lambda x: x[:, V] - (x[:, N] + x[:, TR]) / 2
    for size in ("small", "large"):
        g = lead(B[size + "_pilot"]) - lead(B[size + "_b"])
        q = lambda k: (lambda r: r["value"] - (r["need"] + r["trait"]) / 2)(out[k]["r2"])
        out[f"shift_{size}"] = {"value_lead_pilot_minus_part_b": q(size + "_pilot") - q(size + "_b"), "interval90": span(g)}
    out["shift_returns"] = bool(out["shift_large"]["interval90"][0] > 0)
else:
    out["part_b_order"], out["shift_returns"] = "not tested: trial check stopped part B", None

for s in ("pilot", "b"):
    if "large_" + s in M:
        x, y = M["small_" + s], M["large_" + s]
        out[f"models_agree_{s}"] = {"leanings_r": float(np.corrcoef(x["y"], y["y"])[0, 1]), "patterns_r_over_25": float(np.corrcoef(x["r"], y["r"])[0, 1]),
                                    "patterns_same_sign": int((np.sign(x["r"]) == np.sign(y["r"])).sum())}
json.dump(out, open(sys.argv[6], "w"), indent=1)
print(json.dumps({k: out[k] for k in ("pilot_order", "part_b_order", "shift_returns")}))
