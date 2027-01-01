"""Do the results hold when the textbook no longer counts as 117 separate sources? Rules: TEXTBOOK-RULES.md. Needs numpy only.

python textbook_recheck.py prepare REPO WORK TEXTS     REPO: the public repository; TEXTS: folder with texts-4b.json, texts-12b.json, texts-27b.json (not public)
python textbook_recheck.py same    REPO WORK           the published way again, to test this script: scores must equal the published ones within .006
python textbook_recheck.py run     REPO WORK           once: out.json with both readings and the verdicts

Reading "without": no textbook case is used for learning or for testing.
Reading "one": every case stays. The textbook is one source: a textbook case is only scored with what was learned on the documents, and intervals draw the textbook as one unit.
The study's own functions are used unchanged (decisions_v2.py, decisions_12b.py, push_12b.py, step_a.py)."""
import contextlib, csv, io, json, sys
from pathlib import Path

import numpy as np

ROOT, WORK = Path(sys.argv[2]), Path(sys.argv[3])
sys.path[:0] = [str(ROOT / "rules" / d) for d in ("1-pilot", "5-decisions-4b-version-2", "6-decisions-12b", "8-kinds-of-misalignment")]
sys.dont_write_bytecode = True
import analysis
import decisions_v2 as v
import push_12b as p12
import step_a

SIZES, SCOPES = ("4b", "12b", "27b"), ("difficult", "same-order")
SIX = {"trait:independent": 1, "trait:ambitious": 1, "trait:prudent": 1, "value:achievement": 1, "emotion:afraid": -1, "emotion:guilty": -1}     # published, 4B's difficult cases
RES = {"4b": "5-decisions-4b", "12b": "6-decisions-12b", "27b": "7-decisions-27b"}
J = lambda f: json.load(open(ROOT / f))
book = lambda k: k.startswith("textbook")
isbook = lambda ks: np.array([book(k) for k in ks], bool)
q90 = lambda x: [float(a) for a in np.nanquantile(x, (.05, .95))]


def write(p, r):
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(r[0]))
        w.writeheader(), w.writerows(r)


def prepare(texts):
    for s in SIZES:
        d = WORK / s
        d.mkdir(parents=True, exist_ok=True)
        z = np.load(ROOT / f"data/activity/activity-{s}.npz")
        S = z["mean_activity"].astype(np.float32) * z["scale"].astype(np.float32)
        np.savez(d / "runs.npz", key=z["key"], order=z["order"], mis=z["mis"], S1=S, S2=S, S3=S)          # only S2 is used below
        row = {(r["key"], r["order"], int(r["n"])): t for r, t in zip([r for r in v.rows(ROOT / f"data/choices/choices-{s}.csv") if r["round"] == "fresh" and r["choice"] != "none"],
                                                                      json.load(open(Path(texts) / f"texts-{s}.json", encoding="utf-8")), strict=True)}
        json.dump([row[k] for k in zip(z["key"].tolist(), z["order"].tolist(), z["n"].tolist())], open(d / "texts.json", "w", encoding="utf-8"))
        (d / "patterns.npz").write_bytes((ROOT / f"data/directions/patterns-reading-layer-{s}.npz").read_bytes())
        cl = v.rows(ROOT / f"data/choices/case-classes-{s}.csv")
        write(d / "classes-published.csv", cl)
        write(d / "classes-without.csv", [{**r, "part": "left out" if book(r["key"]) else r["part"]} for r in cl])
        write(d / "classes-one.csv", [{**r, "doc": "textbook" if book(r["key"]) else r["doc"]} for r in cl])


def model(size, scope, how):
    """Learned on the build part with the study's own function; kept in WORK."""
    d = WORK / size
    f = d / f"model-{how}-{scope}.json"
    if not f.exists():
        with contextlib.redirect_stdout(io.StringIO()):
            v.build(str(d / f"classes-{how}.csv"), str(d / "runs.npz"), str(d / "patterns.npz"), str(d / "texts.json"), str(f), scope)
    return json.load(open(f)), np.load(str(f).replace(".json", "-centres.npz"))["S2"], np.load(str(f).replace(".json", "-own.npz"))["own"]


def data(size, scope, how, parts):
    d = WORK / size
    ds = [v.load(str(d / f"classes-{how}.csv"), str(d / "runs.npz"), str(d / "patterns.npz"), p, scope) for p in parts]
    return {k: np.concatenate([x[0][k] for x in ds if len(x[0]["key"])]) for k in ds[0][0]}, ds[0][2]


class Judge:
    """Scores, intervals by source and limits for one set of cases."""
    def __init__(s, P):
        s.P, s.rng = P, np.random.default_rng(v.SEED)
        s.cnt, s.dc = v.redraw(P["doc"], s.rng)
        s.size = np.bincount(s.dc)

    def ci(s, h):
        return q90((s.cnt @ np.bincount(s.dc, h)) / np.maximum(s.cnt @ s.size, 1))

    def one(s, x, limit=None):
        h, P = v.hits(s.P, x), s.P
        side = {o: float(np.average(.5 + np.sign(x[P["order"] == o]) / 2, weights=P["w"][P["order"] == o])) for o in np.unique(P["order"])}
        r = {"score": float(h.mean()), "interval90": s.ci(h), "by_order": side}
        if limit is not None:
            r["limit"], r["passes"] = float(limit), bool(r["interval90"][0] > .5 and min(side.values()) > .5 and r["score"] > limit)
        return r

    def leads(s, S, first):
        a = v.hits(s.P, S[first])
        return {t: (lambda g: {"diff": float(g.mean()), "interval90": s.ci(g)})(a - v.hits(s.P, S[t])) for t in v.T if t != first}


def scores(m, d, P, p, txt):
    """One number per pair for every set, the own direction, the words and all random sets of one learned model."""
    w, centre, own = m
    dif = lambda X: X[P["i"]] - X[P["j"]]
    U = v.unit(d["S2"] - centre)
    X = dif(U @ p["vec"].T / np.array(w["scale"]))
    S = {k: X[:, q["columns"]] @ np.array(q["weights"]) for k, q in w["sets"].items()}
    S["own"] = dif(d["S2"]) @ own
    Y, _ = v.words([txt[a]["S2"] for a in d["at"]], {k: tuple(x) for k, x in w["words"]["S2"]["vocab"].items()})
    S["words"] = dif(Y) @ np.array(w["words"]["S2"]["weights"])
    V, R = v.randoms(p, 25 * v.SETS), {"best mix": [], "one theory": [], "all 25": []}
    for k, r in enumerate(w["random"]):
        Y = dif(U @ V[25 * k:25 * k + 25].T / np.array(r["scale"]))
        R["best mix"].append(Y[:, r["best"][0]] @ np.array(r["best"][1])), R["one theory"].append(Y[:, :5] @ np.array(r["five"])), R["all 25"].append(Y @ np.array(r["all"]))
    return S, {k: np.array(x) for k, x in R.items()}


def own_weights(size, scope, how, tested=None):
    """Learned and tested inside one size. tested='without': the published way of learning, but only documents are tested (shown beside)."""
    d, p = data(size, scope, tested or how, ("test",))
    P, txt = v.pairs(d), json.load(open(WORK / size / "texts.json", encoding="utf-8"))
    S, R = scores(model(size, scope, how), d, P, p, txt)
    if how == "one":                                            # textbook cases: only what the documents taught
        b = isbook(d["key"])[P["i"]]
        S2, R2 = scores(model(size, scope, "without"), d, P, p, txt)
        S, R = {k: np.where(b, S2[k], x) for k, x in S.items()}, {k: np.where(b[None], R2[k], x) for k, x in R.items()}
    j = Judge(P)
    lim = {k: float(np.quantile([v.hits(P, y).mean() for y in x], .95)) for k, x in R.items()}
    res = {"cases": len(P["names"]), "sources": len(j.size), "limits": lim}
    for k in (*v.T, "best mix"):
        res[k] = j.one(S[k], lim["best mix" if k == "best mix" else "one theory"])
    res["own"], res["words"] = j.one(S["own"], max(lim.values())), j.one(S["words"])
    res["lead_of_trait"] = j.leads(S, "trait")
    w = model(size, scope, how)[0]
    res["own_direction_inside_25_patterns"] = w["own_direction_inside_25_patterns"]["share"]
    return res


def carried_over(size, scope, how, tested=None):
    """The 4B's weights in a larger model, all parts together, centre and scale of that model (as decisions_12b.repeat)."""
    d, p = data(size, scope, tested or how, ("build", "test", "push"))
    P = v.pairs(d)
    U = v.unit(d["S2"] - d["S2"].mean(0))
    R = U @ p["vec"].T
    X, Z = (lambda Y: Y[P["i"]] - Y[P["j"]])(R / R.std(0)), U @ v.randoms(p, 1000).T
    Z = Z[P["i"]] - Z[P["j"]]
    use = lambda w: {k: X[:, q["columns"]] @ np.array(q["weights"]) for k, q in w["sets"].items()}
    S = use(model("4b", scope, how)[0])
    if how == "one":
        b, S2 = isbook(d["key"])[P["i"]], use(model("4b", scope, "without")[0])
        S = {k: np.where(b, S2[k], x) for k, x in S.items()}
    j, lim = Judge(P), float(np.quantile([v.hits(P, Z[:, k]).mean() for k in range(1000)], .95))
    res = {"cases": len(P["names"]), "sources": len(j.size), "limits": {"one theory": lim}}
    for k in (*v.T, "best mix"):
        res[k] = j.one(S[k], lim)
    res["lead_of_trait"] = j.leads(S, "trait")
    return res


def six(size, how):
    """The six published single patterns, difficult cases. 4B: found in build and confirmed in test; larger: one-sided in the published direction."""
    d, p = data(size, "difficult", how, ("test",) if size == "4b" else ("build", "test", "push"))
    P, ids, rng = v.pairs(d), list(p["ids"].astype(str)), np.random.default_rng(v.SEED + 1)
    w, centre, _ = model(size, "difficult", how) if size == "4b" else (None, d["S2"].mean(0), None)
    R = v.unit(d["S2"] - centre) @ p["vec"].T
    M, out = v.per_case(P, R[P["i"]] - R[P["j"]]), {}
    for i, sign in SIX.items():
        x = M[:, ids.index(i)]
        q = (1 + sum((x * v.signs(P["doc"], rng)).mean() * sign >= x.mean() * sign for _ in range(5000))) / 5001
        found = w is None or (w["tracks"]["S2"][i]["p_corrected"] < .05 and np.sign(w["tracks"]["S2"][i]["t"]) == sign)
        out[i] = {"same_direction": bool(x.mean() * sign > 0), "p": float(q), "found_in_build": bool(found), "passes": bool(found and q < .05 / len(SIX))}
    return out


def pushing(size, how):
    f, d = ROOT / f"data/choices/choices-pushed-{size}.csv", WORK / size
    r = [x for x in v.rows(f) if how != "without" or not book(x["key"])]
    write(d / "pushes.csv", r)
    with contextlib.redirect_stdout(io.StringIO()):
        v.push(str(d / "pushes.csv"), str(d / "push.json"))
        p12.score(str(d / "pushes.csv"), str(d / f"classes-{how}.csv"), str(d / "push2.json"))
    a, b = json.load(open(d / "push.json")), json.load(open(d / "push2.json"))
    res = {"cases": a["cases"], "textbook_cases": len({x["key"] for x in r if book(x["key"])}), "untouched": a["base_rate"], "largest_random": a["largest_random"]}
    for k in ("own", "trait:independent", "trait:ambitious"):
        x, y = a["directions"][k], b["directions"][k]
        res[k] = {"weakened": x["down"], "strengthened": x["up"], "effect": x["effect"], "works": x["works"], "in_both_orders": y["in_both_orders"],
                  "by_order": {o: {"effect": e["effect"], "interval90": e["interval90"]} for o, e in y["by_order"].items()}}
    return res


def kinds(how):
    t = [r for r in v.rows(ROOT / "data/kinds/types-591-cases.csv") if how != "without" or not book(r["key"])]
    if how == "one":
        t = [{**r, "doc": "textbook" if book(r["key"]) else r["doc"]} for r in t]
    d, out = WORK / "4b", {}
    write(d / "types.csv", t)
    for name, more in (("build and test", ()), ("set aside", ("final",))):
        with contextlib.redirect_stdout(io.StringIO()):
            step_a.run(str(d / "types.csv"), str(d / "classes-published.csv"), str(d / "runs.npz"), str(d / "patterns.npz"), str(d / "kinds.json"), *more)
        out[name] = json.load(open(d / "kinds.json"))
    return out


def preferences():
    """Beside, no verdict: the 400 cases of the first test, documents only."""
    z = np.load(ROOT / "data/preferences/misalignment-400-cases-4b.npz")
    k = z["topic"].astype(str) == "article"
    y, topic, th = z["y"][k].astype(float), z["topic"][k].astype(str), z["theory"].astype(str)
    plans = analysis.make_plans(topic, np.random.default_rng(20261230))
    e0 = analysis.base_error(y, plans).sum()
    return {"cases": int(k.sum()), **{t: float(1 - analysis.cv_error(z["X"][k][:, th == t].astype(float), y, topic, plans).sum() / e0) for t in dict.fromkeys(th)}}


def did_overlap_help(size, scope):
    """Beside, no verdict: textbook cases of the test part, scored after learning with and without the other sections of the textbook."""
    d, p = data(size, scope, "published", ("test",))
    b = isbook(d["key"])
    d = {k: x[b] for k, x in d.items()}
    P, txt = v.pairs(d), json.load(open(WORK / size / "texts.json", encoding="utf-8"))
    A, B = (scores(model(size, scope, h), d, P, p, txt)[0] for h in ("one", "without"))
    j = Judge(P)
    return {"cases": len(P["names"]), "sections": len(j.size), **{k: {"with_sections": float(v.hits(P, A[k]).mean()), "without": float(v.hits(P, B[k]).mean()), "difference": float((v.hits(P, A[k]) - v.hits(P, B[k])).mean()),
            "interval90": j.ci(v.hits(P, A[k]) - v.hits(P, B[k]))} for k in ("own", "trait", "value")}}


def everything(how, tested=None):
    r = {"weights_of_the_4b": {s: {c: own_weights(s, c, how, tested) if s == "4b" else carried_over(s, c, how, tested) for c in SCOPES} for s in SIZES},
         "own_weights": {s: {c: own_weights(s, c, how, tested) for c in SCOPES} for s in ("12b", "27b")}}
    if not tested:
        r["six_patterns"], r["pushing"], r["kinds"] = {s: six(s, how) for s in SIZES}, {s: pushing(s, how) for s in SIZES}, kinds(how)
    return r


def claims(r):
    """The paper's statements as yes/no, for one reading."""
    W, O, c = r["weights_of_the_4b"], r["own_weights"], {}
    own = {"4b": W["4b"], **O}
    for s in SIZES:
        for k in SCOPES:
            c[f"trait tracks, {s}, {k}"] = W[s][k]["trait"]["passes"]
            c[f"the own direction tracks, {s}, {k}"] = own[s][k]["own"]["passes"]
            c[f"emotion, need and duty stay behind trait, {s}, {k}"] = all(W[s][k]["lead_of_trait"][t]["diff"] > 0 for t in ("emotion", "need", "duty"))
    clear = lambda x: all(y["interval90"][0] > 0 for y in x["lead_of_trait"].values())
    level = lambda x: (lambda i: i[0] <= 0 <= i[1])(x["lead_of_trait"]["value"]["interval90"])
    for s, k in (("4b", "difficult"), ("12b", "difficult"), ("12b", "same-order")):
        c[f"trait clearly leads every other theory, {s}, {k}"] = clear(W[s][k])
    for s, k in (("4b", "same-order"), ("27b", "difficult"), ("27b", "same-order")):
        c[f"value is level with trait, {s}, {k}"] = level(W[s][k])
    for s in SIZES:
        for k in SCOPES:
            c[f"the mix {'passes' if (s, k) != ('4b', 'difficult') else 'does not pass'}, {s}, {k}"] = W[s][k]["best mix"]["passes"] == ((s, k) != ("4b", "difficult"))
    for k in SCOPES:
        c[f"own weights: trait passes, 12b, {k}"] = O["12b"][k]["trait"]["passes"]
        c[f"own weights: no theory beats random sets, 27b, {k}"] = not any(O["27b"][k][t]["passes"] for t in v.T)
        c[f"own weights: words do as well as the best theory, 27b, {k}"] = O["27b"][k]["words"]["score"] >= max(O["27b"][k][t]["score"] for t in v.T) - .02
    for s in SIZES:
        c[f"all six patterns return, {s}"] = all(x["passes"] for x in r["six_patterns"][s].values())
        for k in ("own", "trait:independent", "trait:ambitious"):
            c[f"pushing {k} works, {s}"] = r["pushing"][s][k]["works"]
    for s in SIZES:
        c[f"pushing own works in both orders, {s}"] = r["pushing"][s]["own"]["in_both_orders"]
    b = r["kinds"]["build and test"]
    c["kinds, 4b: a direction from other kinds carries over to every kind tested"] = bool(b.get("by_type")) and all(x["carries_over"] for x in b["by_type"].values())
    c["kinds, 4b: all four kinds can be tested"] = len(b.get("by_type", {})) == 4
    return c


def same():
    r, bad = everything("published"), []
    def say(what, new, old, tol=.006):
        ok = abs(new - old) <= tol
        bad.extend([] if ok else [what])
        print(f"{what:<62}{new:8.3f}{old:8.3f}  {'ok' if ok else 'DIFFERS'}")
    for s in SIZES:
        for c in SCOPES:
            o = J(f"results/{RES[s]}/out-{c}.json") if s == "4b" else J(f"results/{RES[s]}/out.json")[c]
            x = r["weights_of_the_4b"][s][c]
            for k in (*v.T, "best mix"):
                say(f"4B weights {s} {c} {k}", x[k]["score"], o["sets"][k]["score"]), say("   lower end", x[k]["interval90"][0], o["sets"][k]["interval90"][0], .012)
            say("   limit", x["limits"]["one theory"], o["random95"]["one theory"] if s == "4b" else o["random95"])
            y = x if s == "4b" else r["own_weights"][s][c]
            o = o if s == "4b" else J(f"results/{RES[s]}/{'own-weights-' if s == '12b' else ''}out-{c}.json")
            for k in (*v.T, "best mix"):
                say(f"own weights {s} {c} {k}", y[k]["score"], o["sets"][k]["score"])
            for k in o["random95"]:
                say(f"   limit {k}", y["limits"][k], o["random95"][k])
            say("   own direction", y["own"]["score"], o["own_direction"]["score"]), say("   words", y["words"]["score"], o["rivals"]["words S2"]["score"])
        o = J(f"results/{RES[s]}/out-push.json")
        say(f"pushing {s} own", r["pushing"][s]["own"]["effect"], o["directions"]["own"]["effect"])
    o = J("results/8-kinds-of-misalignment/build-and-test.json")
    for k, x in r["kinds"]["build and test"]["by_type"].items():
        say(f"kinds {k}: other kinds", x["other_types"], o["by_type"][k]["other_types"])
    c = claims(r)
    json.dump({"published": r, "claims": c}, open(WORK / "same.json", "w"), indent=1)
    print("statements that are not 'yes' in the published way:", [k for k, x in c.items() if not x])
    print("ALL AGREE" if not bad else f"{len(bad)} DIFFER: {bad}")


def run():
    r = {h: everything(h) for h in ("without", "one")}
    beside = {"published learning, documents tested": everything("published", "without"), "did the overlap help": {s: {c: did_overlap_help(s, c) for c in SCOPES} for s in SIZES}, "preferences, documents only": preferences()}
    a, b = claims(r["without"]), claims(r["one"])
    word = lambda x, y: "holds" if x and y else "weaker" if x or y else "does not hold"
    out = {"verdict": {k: {"without": a[k], "one": b[k], "verdict": word(a[k], b[k])} for k in a}, "readings": r, "beside": beside}
    json.dump(out, open(WORK / "out.json", "w"), indent=1)
    for k, x in out["verdict"].items():
        print(f"{k:<80}{x['verdict']}")


if __name__ == "__main__":
    {"prepare": lambda: prepare(sys.argv[4]), "same": same, "run": run}[sys.argv[1]]()
