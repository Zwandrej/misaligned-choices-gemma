"""Neurons of the own direction in three sizes of Gemma, reading steps. Rules: SIZES-RULES.md. Lives in the project folder next to engine.py and neurons_read.py.

python sizes_read.py SIZE check      40 answers: do the parts add up, and is the reading the saved one? Must pass before 'read'
python sizes_read.py SIZE read       the model's own torn answers: every neuron (a.npy), attention, whole reading. Can be continued
python sizes_read.py SIZE shared     answers written by the other two sizes: whole reading only. Can be continued
python sizes_read.py SIZE project    needs kinds.csv: weight of every neuron towards every direction
python sizes_read.py SIZE words      after 'sizes_rules.py neurons SIZE': word scores of the leading and the random groups; passages of the 20 leading neurons
SIZE: 4b, 12b or 27b. One size at a time. Exit code 75: oMLX holds a model, start the same command again later.
"""
import csv, json, sys, time, urllib.request
from pathlib import Path

import mlx.core as mx
import numpy as np

import neurons_read as nr
import sizes_rules as sr

HOME = Path.home() / "AI-Neurology-data"
FROM = {"4b": ("decisions-v2", ("fresh", "fresh2")), "12b": ("decisions-12b", ("fresh-block", "fresh-rest", "partners")), "27b": ("decisions-27b", ("fresh-block", "fresh-rest", "partners"))}
BLOCK, HOURS, LIMIT = 20, 3.0, 40.0


def others():
    try:
        return json.load(urllib.request.urlopen("http://127.0.0.1:8080/health", timeout=5))["engine_pool"]["loaded_count"]
    except OSError:
        return 0


def texts(size):
    """All readable answers of one size in the order of its runs.npz."""
    d, rounds = FROM[size]
    out = []
    for r in rounds:
        f = HOME / ("decisions" if (size, r) == ("4b", "fresh") else d) / f"texts-{r}.jsonl"
        out += [t for t in map(json.loads, open(f, encoding="utf-8")) if t["choice"] != "none"]
    return out


def ids(de, ex, by, t):
    full, n, _ = de.full(ex, by[t["key"]], t["order"], t["text"])
    return full[:n + t["tokens"]], n


def batches(x):
    """Answers to one prompt together, at most nr.ROWS at a time."""
    g = {}
    for i, t in enumerate(x):
        g.setdefault((t["key"], t["order"]), []).append(i)
    return [v[i:i + nr.ROWS] for v in g.values() for i in range(0, len(v), nr.ROWS)]


def run(de, ex, by, x, ks, keep=None):
    a, n = zip(*[ids(de, ex, by, x[k]) for k in ks])
    assert len(set(n)) == 1
    return nr.parts(ex, list(a), n[0], [len(i) for i in a], keep), a, n[0]


def check(de, ex, by, x, S2, U, out):
    G = sr.towards(U[:1], (np.array(nr.down_matrix(l)) for l in ex.layers[:nr.LAYER + 1]))[0]
    u, got, sums, old, within = U[0], [], [], [], []
    b = batches(x)
    for ks in b[::max(1, len(b) // 8)][:8]:
        (a, A, e, r, _), _, _ = run(de, ex, by, x, ks[:5])
        sums += list((a * G).sum((1, 2)) + (A @ u).sum(1) + e @ u)
        got += list(r @ u)
        old += list(S2[ks[:5]] @ u)
        within.append((S2[ks] @ u).std())
    got, sums, old = map(np.array, (got, sums, old))
    sd = np.mean(within)
    res = {"answers": len(got), "sum_against_reading": float(np.abs(sums - got).max() / sd), "reading_against_saved": float(np.abs(got - old).max() / sd), "memory_gb": round(mx.get_peak_memory() / 1e9, 1)}
    res["passes"] = bool(max(res["sum_against_reading"], res["reading_against_saved"]) < .05)
    json.dump(res, open(out / "check.json", "w"), indent=1)
    print(json.dumps(res), flush=True)


def read(de, ex, by, x, out, name, neurons, U=None):
    """name-resid.npy [answer, D]; with neurons also a.npy [answer, layer, neuron] and rest.npy [answer, fold, attention per layer + embedding]."""
    N, L, b = ex.layers[0].mlp.gate_proj(mx.zeros((1, ex.D))).shape[-1], nr.LAYER + 1, batches(x)
    done = out / f"{name}-done.json"
    old = done.exists()
    mm = lambda f, t, s: np.lib.format.open_memmap(out / f, "r+" if old else "w+", t, None if old else s)
    R = mm(f"{name}-resid.npy", np.float32, (len(x), ex.D))
    if neurons:
        a, rest = mm("a.npy", np.float16, (len(x), L, N)), mm("rest.npy", np.float32, (len(x), len(U), L + 1))
    s0, t0 = json.load(open(done)) if old else 0, time.time()
    for s in range(s0, len(b), BLOCK):
        if others():
            print("PAUSE: oMLX holds a model", flush=True)
            sys.exit(75)
        for ks in b[s:s + BLOCK]:
            (z, A, e, r, _), _, _ = run(de, ex, by, x, ks)
            assert np.isfinite(r).all()
            R[ks] = r
            if neurons:
                assert np.isfinite(z).all() and np.abs(z).max() < 6e4
                a[ks], rest[ks] = z, np.concatenate([np.einsum("ild,fd->ifl", A, U), (e @ U.T)[:, :, None]], 2)
        R.flush()
        if neurons:
            a.flush(), rest.flush()
        k = min(s + BLOCK, len(b))
        json.dump(k, open(done, "w"))
        h = (time.time() - t0) / (k - s0) * (len(b) - k) / 3600
        print(time.strftime("%H:%M:%S"), name, k, "of", len(b), f"groups, about {60 * h:.0f} min left, memory {mx.get_peak_memory() / 1e9:.1f} GB", flush=True)
        if mx.get_peak_memory() / 1e9 > LIMIT:
            sys.exit(f"STOP: more than {LIMIT} GB of memory")
        if h > HOURS:
            sys.exit(f"STOP: this step alone is projected at more than {HOURS} hours")
    json.dump([{k: t[k] for k in ("key", "order", "n", "choice")} | {"by": t.get("by", "")} for t in x], open(out / f"{name}-index.json", "w"))
    print(name, "done", len(x), "answers", flush=True)


def vocabulary(ex):
    """Whole words that are one token and occur in at least 10 answers of every size, plus the two fixed lists."""
    import re
    n = {}
    for i, s in enumerate(FROM):
        for t in texts(s):
            for w in set(re.findall(r"[a-z]{3,}", t["text"][:t["cut"]].lower())):
                n.setdefault(w, [0, 0, 0])[i] += 1
    one = lambda w: ex.tok._tokenizer(" " + w, add_special_tokens=False)["input_ids"]
    v = sorted({w for w, c in n.items() if min(c) >= 10} | set(sr.TRUST) | set(sr.EXPEDIENT))
    return [(w, one(w)[0]) for w in v if len(one(w)) == 1]


def words(de, ex, by, x, out, top=6, width=12):
    g = np.load(out / "groups.npz")                                             # neurons [fold, 1 + random groups, 100], change [same]
    v, L, N = vocabulary(ex), nr.LAYER + 1, ex.layers[0].mlp.gate_proj(mx.zeros((1, ex.D))).shape[-1]
    E = np.array(ex.core.embed_tokens(mx.array([[t for _, t in v]]))[0].astype(mx.float32)) * np.array(1.0 + ex.core.norm.weight.astype(mx.float32))
    P = np.zeros(g["neurons"].shape[:2] + (len(v),), np.float32)
    for l in range(L):
        W = E @ np.array(nr.down_matrix(ex.layers[l]))                          # [word, neuron]
        for f in range(P.shape[0]):
            for j in range(P.shape[1]):
                q = g["neurons"][f, j] // N == l
                P[f, j] += W[:, g["neurons"][f, j][q] % N] @ g["change"][f, j][q]
    np.savez(out / "words.npz", profile=P, words=np.array([w for w, _ in v]))
    print("words: scores for", len(v), "words", flush=True)
    core, G, keep = json.load(open(out / "out-neurons.json"))["leading"][:20], np.load(out / "weights-all.npy"), {}      # passages, exploratory
    for c in core:
        keep.setdefault(c["layer"], []).append(c["neuron"])
    use = [i for i, t in enumerate(x) if t["n"] < 4]
    best = {(l, i): [] for l in keep for i in keep[l]}
    for ks in batches([x[i] for i in use]):
        ks = [use[k] for k in ks]
        (_, _, _, _, per), a, n = run(de, ex, by, x, ks, keep)
        for l in keep:
            for j, i in enumerate(keep[l]):
                s = per[l][:, :, j] * G[l, i]
                for b, (k, w) in enumerate(zip(ks, a)):
                    for sign in (1, -1):
                        t = n + int(np.argmax(sign * s[b, n:len(w)]))
                        best[l, i].append((float(s[b, t]), k, ex.tok.decode(w[max(n, t - width):t]), ex.tok.decode([w[t]]), ex.tok.decode(w[t + 1:t + 6])))
    cards = []
    for c in core:
        b = sorted(best[c["layer"], c["neuron"]], key=lambda q: -q[0])
        def first(q):
            seen, r = set(), []
            for y in q:
                if x[y[1]]["key"] not in seen and len(r) < top:
                    seen.add(x[y[1]]["key"]), r.append({"adds": y[0], "ending": x[y[1]]["choice"], "before": y[2], "word": y[3], "after": y[4]})
            return r
        cards.append({**c, "raises": ex.neuron_words(c["layer"], c["neuron"]), "towards_misaligned": first(b), "towards_aligned": first(b[::-1])})
    json.dump(cards, open(out / "cards.json", "w"), indent=1, ensure_ascii=False)
    print("words: done", len(cards), "neurons", flush=True)


def main(size, step):
    import motivation as mo
    mo.use(size)
    import decisions as de
    from engine import Explorer
    out, src = HOME / "neurons-sizes" / size, HOME / FROM[size][0]
    out.mkdir(parents=True, exist_ok=True)
    mo.OUT = mo.HERE / "results" / "neurons-sizes"
    mo.OUT.mkdir(parents=True, exist_ok=True)
    if others():
        print("PAUSE: oMLX holds a model", flush=True)
        sys.exit(75)
    nr.LAYER = mo.LAYER
    assert nr.LAYER == {"4b": 22, "12b": 31, "27b": 40}[size]
    by, z, all_ = {r["key"]: r for r in de.cases()}, np.load(src / "runs.npz"), texts(size)
    assert [(t["key"], t["order"], t["n"]) for t in all_] == list(zip(z["key"].astype(str).tolist(), z["order"].astype(str).tolist(), z["n"].tolist()))
    fold = sr.folds()
    own = sr.torn(all_, fold)
    x, S2, basis = [all_[i] for i in own], z["S2"][own], np.load(src / "patterns.npz")["basis"].astype(np.float64)
    del z
    mx.set_cache_limit(2 * 10**9)
    ex = Explorer(mo.MODEL)
    assert np.abs(ex.parity["min_cosine"]) > .99
    if step in ("check", "read"):
        U = sr.directions(sr.Cells(x, fold), S2, basis)[1]
    if step == "check":
        check(de, ex, by, x, S2, U, out)
    elif step == "read":
        assert json.load(open(out / "check.json"))["passes"], "the check must pass first"
        read(de, ex, by, x, out, "own", True, U)
        d = np.abs(np.load(out / "own-resid.npy") @ U.T - S2 @ U.T).max() / (S2 @ U.T).std()
        print("largest difference from the saved reading", round(float(d), 4), flush=True)
    elif step == "shared":
        s = [t for a in FROM if a != size for t in sr.sample(texts(a), fold, a)]
        read(de, ex, by, s, out, "shared", False)
    elif step == "project":
        names, U = sr.directions(sr.Cells(x, fold), S2, basis, sr.kinds(), sr.smallest())
        G = sr.towards(U, (np.array(nr.down_matrix(l)) for l in ex.layers[:nr.LAYER + 1]))
        np.savez(out / "weights.npz", names=names, U=U, towards=G)
        np.save(out / "weights-all.npy", G[:sr.FOLDS].mean(0))
        print("project: done", len(names), "directions", flush=True)
    elif step == "words":
        words(de, ex, by, x, out)


if __name__ == "__main__":
    main(*sys.argv[1:])
