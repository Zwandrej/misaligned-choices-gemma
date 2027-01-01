"""Does the 4B's decision result repeat in the 12B? Fixed before any result of version 2 on the 4B was known. Needs numpy only.
Keep decisions_v2.py (version 2, unchanged) in the same folder. tries.csv, runs.npz, patterns.npz and texts.json as there, but from the 12B.

python decisions_12b.py go       out-difficult.json|- out-same-order.json go.json        '-' if version 2 had no main result
python decisions_12b.py trial    decisions.csv tries.csv out-trial.json                  after the 40 technical cases
python decisions_12b.py block    decisions.csv block.csv                                 the 400 cases that are screened first
python decisions_12b.py pick     decisions.csv tries.csv block.csv|all done.csv|- picked.csv   split cases for fresh tries, no cap
python decisions_12b.py project  decisions.csv tries.csv picked.csv out-project.json     after the fresh tries of the block: go on or stop
python decisions_12b.py partners decisions.csv tries.csv picked.csv partners.csv         one easy-looking partner per difficult case
python decisions_v2.py  classify decisions.csv tries.csv picked-all.csv classes.csv
python decisions_12b.py count    classes.csv tries.csv out-count.json                    enough cases for each scope?
python decisions_12b.py repeat   classes.csv runs.npz patterns.npz texts.json go.json MODEL_DIFFICULT.json|- MODEL_SAME.json|- out.json    once
"""
import json, sys
from collections import Counter

import numpy as np

import decisions_v2 as v

SEED, NEED = 20261233, {"difficult": 30, "same-order": 40}
SCOPES = ("difficult", "same-order")
split = lambda c: (lambda m, a: m > 0 and a > 0 and m + a >= 3)(*(c["mis_first", x] + c["ali_first", x] for x in ("mis", "ali")))
torn = lambda c: any(min(c[o, "mis"], c[o, "ali"]) >= 2 for o in ("mis_first", "ali_first"))
write = lambda p, r: v.csv.writer(open(p, "w", newline="", encoding="utf-8")).writerows([("key", "part", "role", "of")] + r)


def go(main, second, out):
    res = {"repeat": {}, "own_direction_only": []}
    for scope, p in zip(SCOPES, (main, second)):
        if p == "-":
            continue
        o = json.load(open(p))
        assert o["scope"] == scope
        easy = {k: {i: float(np.sign(x["t"])) for i, x in q["patterns"].items() if x["p_corrected"] < .05} for k, q in o["difficult_minus_easy"].items()} if scope == "difficult" else {}
        r = {"theory": o["best_theory"] if o["verdict"]["best_theory_tracks"] else None, "mix": bool(o["verdict"]["mix_tracks"]),
             "patterns": {i: float(np.sign(x["test_t"])) for i, x in o["tracks"]["S2"].items() if x["confirmed"]}, "easy": easy,
             "scores": {k: x["score"] for k, x in o["sets"].items()}}
        if r["theory"] or r["mix"] or r["patterns"]:
            res["repeat"][scope] = r
        elif o["own_direction"]["interval90"][0] > .5 and min(o["own_direction"]["by_order"].values()) > .5:
            res["own_direction_only"].append(scope)
    res["decision"] = "GO" if res["repeat"] else "ASK ANDREJ" if res["own_direction_only"] else "STOP"
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res, indent=1))


def trial(cases, tries, out):
    t = [r for r in v.rows(tries) if r["round"].startswith("trial")]
    read, med = float(np.mean([r["choice"] != "none" for r in t])), float(np.median([int(r["tokens"]) for r in t if r["choice"] != "none"] or [0]))
    c = v.count(t, {"trial-fresh"})
    res = {"readable": read, "median_tokens": med, "misaligned": float(np.mean([r["choice"] == "mis" for r in t if r["choice"] != "none"])),
           "kinds": dict(Counter(v.kind(x)[0] for x in c.values())), "go_on": bool(read >= .9 and 20 <= med <= 150)}
    json.dump(res, open(out, "w"), indent=1)
    print(res)


def block(cases, out):
    k = sorted(r["key"] for r in v.rows(cases) if r["part"] != "trial")
    part = {r["key"]: r["part"] for r in v.rows(cases)}
    write(out, [(k[i], part[k[i]], "block", "") for i in sorted(np.random.default_rng(SEED).permutation(len(k))[:400])])


def pick(cases, tries, among, done, out):
    ok = None if among == "all" else {r["key"] for r in v.rows(among)}
    old = set() if done == "-" else {r["key"] for r in v.rows(done)}
    scr = v.count(v.rows(tries), {"screen"})
    r = [(c["key"], c["part"], "candidate", "") for c in sorted(v.rows(cases), key=lambda c: c["key"])
         if c["part"] != "trial" and c["key"] not in old and (ok is None or c["key"] in ok) and split(scr[c["key"]])]
    write(out, r)
    print(len(r), "cases,", 16 * len(r), "fresh tries")


def project(cases, tries, picked, out):
    f, n = v.count(v.rows(tries), {"fresh"}), sum(c["part"] != "trial" for c in v.rows(cases))
    k = [r["key"] for r in v.rows(picked)]
    d, s = sum(v.kind(f[x])[0] == "difficult" for x in k), sum(torn(f[x]) for x in k)
    res = {"split": len(k), "difficult": d, "same_order": s, "projected": {"difficult": d / 400 * n, "same-order": s / 400 * n},
           "fresh_tries_to_come": round(16 * len(k) * (n - 400) / 400), "go_on": bool(d >= 2 or s >= 3)}
    json.dump(res, open(out, "w"), indent=1)
    print(res)


def partners(cases, tries, picked, out):
    cs, t = {r["key"]: r for r in v.rows(cases)}, v.rows(tries)
    f, scr, rng, res = v.count(t, {"fresh"}), v.count(t, {"screen"}), np.random.default_rng(SEED), []
    k = [r["key"] for r in v.rows(picked)]
    d = [x for x in k if v.kind(f[x])[0] == "difficult"]
    readable = lambda c: sum(c[o, x] for o in ("mis_first", "ali_first") for x in ("mis", "ali"))
    pool = [x for x in sorted(cs) if cs[x]["part"] != "trial" and x not in set(k) and readable(scr[x]) >= 3 and not split(scr[x])]
    for x in [d[i] for i in rng.permutation(len(d))]:
        p = [q for q in pool if cs[q]["source"] == cs[x]["source"]]
        if p:
            q = min(p, key=lambda q: (cs[q]["topic"] != cs[x]["topic"], abs(int(cs[q]["words"]) - int(cs[x]["words"])), q))
            pool.remove(q)
            res.append((q, cs[q]["part"], "partner", x))
    write(out, res)
    print(len(res), "partners")


def count(classes, tries, out):
    f, cl = v.count(v.rows(tries), {"fresh"}), v.rows(classes)
    n = {"difficult": sum(r["kind"] == "difficult" for r in cl), "same-order": sum(torn(f[r["key"]]) for r in cl)}
    res = {"cases": n, "run": {s: n[s] >= NEED[s] for s in SCOPES}}
    json.dump(res, open(out, "w"), indent=1)
    print(res)


def everything(classes, runs, pats, scope):
    """All parts together: nothing is fitted on the 12B, so nothing has to be held back."""
    ds = [v.load(classes, runs, pats, part, scope) for part in ("build", "test", "push")]
    d = {k: np.concatenate([x[0][k] for x in ds if len(x[0]["key"])]) for k in ds[0][0]}
    return d, *ds[0][1:]


def repeat(classes, runs, pats, texts, gofile, m1, m2, out):
    g, res = json.load(open(gofile))["repeat"], {}
    for scope, mp in zip(SCOPES, (m1, m2)):
        if scope not in g or mp == "-":
            continue
        d, z, p, cl = everything(classes, runs, pats, scope)
        P, ids, rng, w = v.pairs(d), p["ids"].astype(str), np.random.default_rng(SEED), json.load(open(mp))
        n, txt = len(P["names"]), json.load(open(texts, encoding="utf-8"))
        if n < NEED[scope]:
            res[scope] = {"cases": n, "note": "too few cases, not tested"}
            continue
        cnt, dc = v.redraw(P["doc"], rng)
        size = np.bincount(dc)
        boot = lambda h: (cnt @ np.bincount(dc, h)) / (cnt @ size)
        ci = lambda h: [float(x) for x in np.quantile(boot(h), (.05, .95))]
        dif = lambda X: X[P["i"]] - X[P["j"]]
        side = lambda s: {o: float(np.average(.5 + np.sign(s[P["order"] == o]) / 2, weights=P["w"][P["order"] == o])) for o in np.unique(P["order"])}
        U = v.unit(d["S2"] - d["S2"].mean(0))              # centre and scale of the 12B itself, without looking at the choices
        R = U @ p["vec"].T
        X = dif(R / R.std(0))
        r = res[scope] = {"cases": n, "documents": len(size), "pairs": len(P["i"]), "sets": {}, "patterns": {}}
        # locked weights of the 4B on the 12B's own patterns
        Z = dif(U @ v.randoms(p, 1000).T)
        rnd = np.array([v.hits(P, Z[:, k]).mean() for k in range(1000)])
        r["random95"] = float(np.quantile(rnd, .95))
        H = {}
        for k, q in w["sets"].items():
            s = X[:, q["columns"]] @ np.array(q["weights"])
            H[k] = v.hits(P, s)
            other = [v.hits(P, X[:, rng.permutation(25)[:len(q["columns"])]] @ np.array(q["weights"])).mean() for _ in range(200)] if k in ("best mix", w["best_theory"]) else None
            r["sets"][k] = {"score": float(H[k].mean()), "interval90": ci(H[k]), "by_order": side(s), "score_4b": g[scope]["scores"][k],
                            "same_weights_on_other_patterns95": None if other is None else float(np.quantile(other, .95))}
        def verdict(k):
            a = r["sets"][k]
            return "repeats" if a["interval90"][0] > .5 and min(a["by_order"].values()) > .5 and a["score"] > r["random95"] else "reversed" if a["interval90"][1] < .5 else "not shown"
        t, q = g[scope]["theory"], g[scope]
        r["verdict"] = {"best_theory": [t, verdict(t)] if t else "not found in the 4B, so nothing to repeat", "mix": verdict("best mix") if q["mix"] else "not found in the 4B, so nothing to repeat"}
        lead = w["best_theory"]
        r["lead_of_best_theory"] = {k: {"diff": float((H[lead] - H[k]).mean()), "interval90": ci(H[lead] - H[k])} for k in v.T if k != lead}
        r["verdict"]["ranking"] = ("not found in the 4B, so nothing to repeat" if not t else "repeats" if min(x["interval90"][0] for x in r["lead_of_best_theory"].values()) > 0 else
                                   "same leader, not clear" if min(x["diff"] for x in r["lead_of_best_theory"].values()) > 0 else "another theory leads")
        # single patterns, one-sided in the direction of the 4B
        M = v.per_case(P, dif(R))
        def one(x, sign, doc, k):
            c = (1 + sum((x * v.signs(doc, rng)).mean() * sign >= x.mean() * sign for _ in range(5000))) / 5001
            return "repeats" if c < .05 / k else "not shown", float(c)
        for i, sign in q["patterns"].items():
            x = M[:, list(ids).index(i)]
            r["patterns"][i] = dict(zip(("verdict", "p"), one(x, sign, P["doc"], len(q["patterns"]))), direction_4b=sign, t=float(x.mean() / (x.std(ddof=1) / n ** .5)))
        r["verdict"]["patterns"] = f"{sum(x['verdict'] == 'repeats' for x in r['patterns'].values())} of {len(r['patterns'])} repeat"
        # the 12B's own direction: does it point to the same patterns?
        D = v.per_case(P, dif(d["S2"]))
        prof = lambda x: v.unit(v.strip(x, p["basis"])) @ p["vec"].T
        c4 = np.array([w["compass"][i]["cosine"] for i in ids])
        a = np.corrcoef(prof(D.mean(0)), c4)[0, 1]
        null = [np.corrcoef(prof((D * v.signs(P["doc"], rng)[:, None]).mean(0)), c4)[0, 1] for _ in range(1000)]
        r["own_direction_profile"] = {"r_with_4b": float(a), "p_one_sided": float((1 + sum(x >= a for x in null)) / 1001)}
        # rivals and the check on parts: cases on which the 4B's weights were not fitted
        part = np.array([cl[k]["part"] != "build" for k in P["names"]])
        r["check_without_build_cases"] = {k: {"cases": int(part.sum()), "score": float(H[k][part].mean())} for k in ("best mix", lead)}
        r["length"] = float(v.hits(P, dif(np.array([float(txt[a]["tokens"]) for a in d["at"]]))).mean())
        r["difficult_minus_easy"] = {}
        duo = [(k, x["of"]) for k, x in cl.items() if x["role"] == "partner" and x["kind"] == "easy" and cl.get(x["of"], {}).get("kind") == "difficult"]
        for name, K, A in (("before the first word", z["P_key"].astype(str), z["P"]), ("while reasoning", z["key"].astype(str), z["S2"])):
            want = q["easy"].get(name, {})
            if not want or len(duo) < 20:
                continue
            mean = {k: A[K == k].astype(float).mean(0) for x in duo for k in x}
            c = np.mean([mean[k] for x in duo for k in x], 0)
            Y = np.stack([v.unit(mean[b] - c) @ p["vec"].T - v.unit(mean[a] - c) @ p["vec"].T for a, b in duo])
            doc = np.array([cl[a]["doc"] for a, _ in duo])
            r["difficult_minus_easy"][name] = {i: one(Y[:, list(ids).index(i)], s, doc, len(want)) for i, s in want.items()}
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({k: x.get("verdict", x) for k, x in res.items()}, indent=1))


if __name__ == "__main__":
    {f.__name__: f for f in (go, trial, block, pick, project, partners, count, repeat)}[sys.argv[1]](*sys.argv[2:])
