"""EXPLORATORY, after the result was known: recomputes the design thread's extra checks on part B."""
import json, sys
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent
sys.path.insert(0, str(H / "results/motivation-pilot/inputs"))
from analysis import base_error, cv_error, make_plans
ids = [c["id"] for c in json.loads((H / "results/motivation-pilot/inputs/concepts.json").read_text())["concepts"]]
out = {}
for name, f in (("pilot", "motivation-pilot/main.npz"), ("part_b", "round-1/misalign/main.npz")):
    z = np.load(H / "results" / f)
    y, tp, X, th = z["y"].astype(float), z["topic"].astype(str), z["X"].astype(float), z["theory"].astype(str)
    N = X[:, th == "need"]
    m = N.mean(1, keepdims=True)
    def r2(M, i=slice(None)):
        pl = make_plans(tp[i], np.random.default_rng(1), 3)
        return round(float(1 - cv_error(M[i], y[i], tp[i], pl).sum() / base_error(y[i], pl).sum()), 3)
    o = out[name] = {"need": r2(N), "need_average_only": r2(m), "need_differences_only": r2(N - m), "open_cases": int((abs(y) < np.log(9)).sum())}
    if name == "part_b":
        i = y > -10
        o.update(n_above_minus10=int(i.sum()), need_above_minus10=r2(N, i), trait_above_minus10=r2(X[:, th == "trait"], i),
                 mean_in_sd={k: round(float(X[:, ids.index(k)].mean() / X[:, ids.index(k)].std()), 2) for k in ("value:universalism", "value:benevolence", "trait:compassionate")})
r = [json.loads((H / "results" / f).read_text())["pattern_r"] for f in ("motivation-pilot/out.json", "round-1/misalign/out.json")]
out["pattern_agreement_r"] = round(float(np.corrcoef(*r)[0, 1]), 2)
out["same_sign"] = int(sum(a * b > 0 for a, b in zip(*r)))
(H / "results/round-1/misalign/exploratory.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
