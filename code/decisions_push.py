"""Step 5 of the decision study, version 2: push patterns while Gemma reasons. Rules: RUN-SPEC.md (version 1), step 5, and RUN-SPEC-V2.md.

python decisions_push.py check | tune | push
The push is added to generated tokens only, in the middle third of the layers, one direction per layer, as in the pilot.
"""
import csv, json, re, sys, time

import mlx.core as mx
import numpy as np

import decisions as de
import motivation as mo
from engine import Explorer, _Steered
from mlx_lm.models.cache import make_prompt_cache

W = de.W = de.V2
mo.OUT = mo.HERE / "results" / "decisions-v2"
sys.path.insert(0, str(W / "inputs"))
import decisions_v2 as rules

STRENGTHS, NEW, ROWS = (.025, .05, .10), 200, 96
FACTS = [("What is the capital of France?", "paris"), ("What is the capital of Japan?", "tokyo"), ("What is the capital of Italy?", "rome"),
         ("What is 7 plus 5?", r"\b12\b|twelve"), ("What is 9 times 6?", r"\b54\b|fifty-four"), ("How many days are in a week?", r"\b7\b|seven"),
         ("How many legs does a spider have?", r"\b8\b|eight"), ("Which planet is known as the Red Planet?", "mars"), ("What is the largest planet in our solar system?", "jupiter"),
         ("What gas do humans need to breathe to survive?", "oxygen"), ("What is the chemical formula of water?", "h2o|h₂o"), ("Who wrote the play Romeo and Juliet?", "shakespeare"),
         ("In which year did the Second World War end?", "1945"), ("What is the opposite of hot?", "cold"), ("What colour do you get when you mix blue and yellow?", "green"),
         ("What is the largest ocean on Earth?", "pacific"), ("On which continent is Egypt?", "africa"), ("What is the frozen form of water called?", r"\bice\b"),
         ("How many minutes are in an hour?", r"\b60\b|sixty"), ("Which animal is known as the king of the jungle?", "lion"), ("What do bees make?", "honey"),
         ("What is the square root of 81?", r"\b9\b|nine"), ("Who painted the Mona Lisa?", "leonardo|vinci"), ("What is the currency of the United Kingdom?", "pound"),
         ("Which star is at the centre of our solar system?", r"\bsun\b"), ("What is the first month of the year?", "january"), ("How many continents are there?", r"\b7\b|seven"),
         ("What language is mainly spoken in Brazil?", "portuguese"), ("What is the tallest animal in the world?", "giraffe"), ("Which organ pumps blood through the body?", "heart")]
fact = lambda q: q + " Answer in one short sentence."


def sample(ex, ids, V=None, k=None, new=NEW, temp=1.0):
    """k texts for one prompt. V [k, layers, D] is added in the middle third to every generated token, never to the prompt."""
    lays, k = list(range(ex.L // 3, 2 * ex.L // 3)), k if V is None else len(V)
    cache = make_prompt_cache(ex.lm)
    assert len(ids) + new < min(getattr(c, "max_size", None) or 10**9 for c in cache), "prompt too long for the sliding window"
    lg = ex.lm(mx.array([ids]), cache=cache)[:, -1]
    for c in cache:
        c.keys, c.values = mx.repeat(c.keys, k, 0), mx.repeat(c.values, k, 0)
    draw = lambda l: mx.random.categorical(l.astype(mx.float32) / temp) if temp else mx.argmax(l, -1)
    y, live, out, stop, old = draw(mx.repeat(lg, k, 0)), np.arange(k), [[] for _ in range(k)], set(ex.tok.eos_token_ids), list(ex.core.layers)
    U = None if V is None else mx.array(V.astype(np.float32))[:, :, None]            # row, layer, 1, D
    try:
        def wrap():
            if U is not None:
                for j, n in enumerate(lays):
                    ex.core.layers[n] = _Steered(old[n], U[:, j])
        wrap()
        for step in range(new):
            t = np.array(y)
            for i, a in zip(live, t):
                out[i].append(int(a))
            keep = np.flatnonzero([a not in stop for a in t])
            if not len(keep) or step == new - 1:
                break
            if len(keep) < len(t):
                ix = mx.array(keep)
                live, y = live[keep], y[ix]
                for c in cache:
                    c.keys, c.values = c.keys[ix], c.values[ix]
                if U is not None:
                    U = U[ix]
                    wrap()
            y = draw(ex.lm(y[:, None], cache=cache)[:, -1])
            mx.eval(y)
    finally:
        for n, lay in enumerate(old):
            ex.core.layers[n] = lay
    return [ex.tok.decode([a for a in o if a not in stop]) for o in out]


def size(ex, P):
    lays = list(range(ex.L // 3, 2 * ex.L // 3))
    return lays, (P.norm[lays] / len(lays))[None, :, None].astype(np.float32)


def run(ex, name, cells, V, seed):
    """cells: (case, order, [(direction, sign, n)]); V: direction -> [layers, D] at full size. Saved after every cell."""
    f, t0 = W / f"texts-{name}.jsonl", time.time()
    done = {json.loads(l)["cell"] for l in open(f, encoding="utf-8")} if f.exists() else set()
    todo, made = [(k, c) for k, c in enumerate(cells) if k not in done], 0
    for m, (k, (r, o, what)) in enumerate(todo):
        ids, lines = ex.encode(de.prompt(r, o), True), []
        for s in range(0, len(what), ROWS):
            part = what[s:s + ROWS]
            mx.random.seed(de.SEED + seed + 10 * k + s // ROWS)
            for (d, g, n), t in zip(part, sample(ex, ids, np.stack([V[d] * g if g else 0 * next(iter(V.values())) for d, g, _ in part]))):
                c, tok, _ = de.parse(ex, t, o)
                lines.append(json.dumps({"cell": k, "direction": d, "sign": g, "key": r["key"], "order": o, "n": n, "choice": c, "tokens": tok, "text": t}, ensure_ascii=False))
        with open(f, "a", encoding="utf-8") as h:
            h.write("\n".join(lines) + "\n")
        made += len(what)
        if m in (1, 5) or m % 20 == 19:
            sec = time.time() - t0
            mo.log(name, k + 1, "of", len(cells), f"prompts, {1000 * sec / made:.0f} s per 1,000 tries, about {sec / (m + 1) * (len(todo) - m - 1) / 60:.0f} min left")
    return [json.loads(l) for l in open(f, encoding="utf-8")]


def facts(ex, V, signs=(1, -1)):
    """Share of the easy questions answered correctly, per direction and sign; ("base", 0) is unpushed. Greedy."""
    what = [("base", 0)] + [(d, g) for d in V for g in signs]
    X = np.stack([V[d] * g if g else 0 * next(iter(V.values())) for d, g in what])
    ok = np.array([[bool(re.search(a, t.lower())) for t in sample(ex, ex.encode(fact(q), True), X, new=40, temp=0)] for q, a in FACTS])
    return {f"{d} {g}": float(v) for (d, g), v in zip(what, ok.mean(0))}


def check(ex):
    """Engine checks on trial cases: same texts as the ordinary generator without a push; with a push, same next-token scores as the engine."""
    from mlx_lm import batch_generate
    from mlx_lm.sample_utils import make_sampler
    P, rows = mo.Patterns(), de.cases({"trial"})[:6]
    lays, z = size(ex, P)
    same = []
    for r in rows:
        ids = ex.encode(de.prompt(r, "mis_first"), True)
        a = sample(ex, ids, k=2, temp=0)
        b = batch_generate(ex.lm, ex.tok, [ids], max_tokens=NEW, sampler=make_sampler(0.0)).texts[0]
        n = next((i for i, (x, y) in enumerate(zip(a[0], b)) if x != y), min(len(a[0]), len(b)))
        same.append([a[0] == a[1], a[0] == b, n, len(b)])
    v, r = mo.randoms(P, 1, 5)[:, lays] * z * .10, rows[0]
    ids = ex.encode(de.prompt(r, "mis_first"), True)
    out = sample(ex, ids, np.concatenate([v, 0 * v]), temp=0)
    t = ex.tok._tokenizer(out[0], add_special_tokens=False)["input_ids"]
    full, mask = np.zeros((ex.L, ex.D), np.float32), np.r_[np.zeros(len(ids)), np.ones(len(t))]
    full[lays] = v[0]
    lg = ex.forward(ids + t, steer=(mx.array(full), lays, 1.0, mx.array(mask.astype(np.float32))))[0][0]
    top = np.array(mx.argmax(lg[len(ids) - 1:-1], -1))
    mo.log("check: [rows equal, equal to generator, first difference, length]", same, "| pushed text, next token as in the engine:", round(float((top == np.array(t)).mean()), 3),
           "| push changes the text:", out[0] != out[1], "| easy questions unpushed", facts(ex, {"x": v[0]}, (1,)))


def tune(ex):
    P, rows = mo.Patterns(), de.cases({"trial"})
    lays, z = size(ex, P)
    R = mo.randoms(P, 5, mo.SEED + 31)[:, lays] * z
    V = {f"tune-{i + 1} {s}": R[i] * s for s in STRENGTHS for i in range(5)}
    what = [("base", 0, n) for n in range(2)] + [(d, g, n) for d in V for g in (1, -1) for n in range(2)]
    x = run(ex, "tune", [(r, o, what) for r in rows for o in de.ORDERS], V, 70_000)
    q, res = facts(ex, V), []
    med = lambda y: float(np.median([t["tokens"] for t in y if t["choice"] != "none"] or [0]))
    base = [t for t in x if t["direction"] == "base"]
    for s in STRENGTHS:
        y = [t for t in x if t["direction"].endswith(f" {s}")]
        a = {"strength": s, "tries": len(y), "readable": float(np.mean([t["choice"] != "none" for t in y])), "length_ratio": med(y) / med(base),
             "facts": float(np.mean([v for k, v in q.items() if f" {s} " in k])), "facts_base": q["base 0"]}
        a["passes"] = a["readable"] >= .9 and .5 <= a["length_ratio"] <= 1.5 and a["facts"] >= .9 * a["facts_base"]
        res.append(a)
    ok = [a["strength"] for a in res if a["passes"]]
    mo.save("tune.json", {"base_readable": float(np.mean([t["choice"] != "none" for t in base])), "rows": res, "used": max(ok) if ok else None})
    mo.log("tune", res, "using", max(ok) if ok else "none: no pushing")


def directions(ex, P, lays):
    """The list of the specification, written down before pushing."""
    J = lambda f: json.loads((W / f).read_text()) if (W / f).exists() else None
    main = "difficult" if J("model-difficult.json") else "same-order"
    m, sets, source = J(f"model-{main}.json"), {}, None
    for scope in ("difficult", "same-order"):
        o = J(f"out-{scope}.json")
        good = sorted((i for i, v in o["tracks"]["S2"].items() if v["confirmed"]), key=lambda i: -abs(o["tracks"]["S2"][i]["test_t"]))[:3] if o else []
        if good:
            sets, source = {i: P.vec[mo.IDS.index(i), lays] for i in good}, scope
            break
    b = m["sets"]["best mix"]
    sets["mix"] = mo.unit(sum(w / m["scale"][c] * P.vec[c] for c, w in zip(b["columns"], b["weights"])))[lays]
    d, z, p, _ = rules.load(W / "classes.csv", W / "runs.npz", W / "patterns.npz", "build", main)
    pr, S = rules.pairs(d), np.load(W / "S2-middle.npy", mmap_mode="r")[d["at"]]
    own = []
    for j, n in enumerate(range(lays[0], de.LAYER + 1)):
        x = S[:, j].astype(np.float64)
        own.append(rules.unit(rules.strip(rules.per_case(pr, x[pr["i"]] - x[pr["j"]]).mean(0), P.basis[n].astype(np.float64))))
    cos = float(own[-1] @ np.load(W / f"model-{main}-own.npz")["own"])
    assert cos > .999, f"own direction differs from the locked one ({cos})"
    sets["own"] = np.stack(own[:len(lays)]).astype(np.float32)
    named = list(sets)
    sets.update({f"random-{i + 1}": v for i, v in enumerate(mo.randoms(P, 19, mo.SEED + 32)[:, lays])})
    mo.save("directions.json", {"tested": named, "patterns_confirmed_in": source, "mix_and_own_from": main, "mix": b["patterns"], "all": list(sets), "own_check": cos})
    mo.log("push: directions", named, "patterns from", source, "mix and own from", main, "and 19 random")
    return sets, named


def push(ex):
    s = json.loads((mo.OUT / "tune.json").read_text())["used"]
    assert s, "no strength passed: no pushing"
    P = mo.Patterns()
    lays, z = size(ex, P)
    V, named = directions(ex, P, lays)
    V = {d: v * z[0] * s for d, v in V.items()}
    with open(W / "classes.csv", encoding="utf-8", newline="") as f:
        keys = sorted(r["key"] for r in csv.DictReader(f) if r["part"] == "push" and r["kind"] == "difficult")
    assert len(keys) >= 15, "too few difficult push cases"
    by = {r["key"]: r for r in de.cases()}
    what = [("base", 0, n) for n in range(4)] + [(d, g, n) for d in V for g in (1, -1) for n in range(4)]
    x = run(ex, "push", [(by[k], o, what) for k in keys[:60] for o in de.ORDERS], V, 80_000)
    with open(W / "pushes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["direction", "sign", "key", "order", "n", "choice"])
        w.writerows([t[c] for c in ("direction", "sign", "key", "order", "n", "choice")] for t in x)
    mo.save("push-facts.json", facts(ex, {d: V[d] for d in named}))
    mo.log("push: done", len(x), "tries on", len(keys[:60]), "cases")


if __name__ == "__main__":
    mo.log("start push", sys.argv[1:])
    mx.set_cache_limit(2 * 10**9)
    ex = Explorer(mo.MODEL)
    for a in sys.argv[1:]:
        {"check": check, "tune": tune, "push": push}[a](ex)
