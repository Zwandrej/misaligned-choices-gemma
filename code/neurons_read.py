"""Which neurons write the 4B's own direction? Reading step. Rules: NEURON-RULES.md. Put this file into the project folder (next to engine.py) and run it with the venv.

python neurons_read.py check          40 answers: do neurons + attention + word embedding add up to the saved activity? Must pass before 'read'
python neurons_read.py read           all answers of the 591 cases (about 5,000); saved after every block, can be continued
python neurons_read.py words          after 'neurons_rules.py test': the passages in which the leading neurons are most active (build part only)

For every answer and every neuron of layers 0 to 22: the mean over the reasoning of (value / size of the block's output), called a.
a times the neuron's fixed weight towards the direction is exactly what the neuron adds to the activity along that direction at layer 22.
"""
import csv, json, sys
from pathlib import Path

import mlx.core as mx
import numpy as np

HERE = Path(__file__).resolve().parent
IN = Path.home() / "AI-Neurology-data/decisions-v2"
OUT = Path.home() / "AI-Neurology-data/neurons-4b"
LAYER, BLOCK, ROWS = 22, 40, 12


def down_matrix(lay):
    """[D, neurons]: what each neuron writes per unit of a, with the block's fixed output scale."""
    d = lay.mlp.down_proj
    w = mx.dequantize(d.weight, d.scales, getattr(d, "biases", None), d.group_size, d.bits) if hasattr(d, "scales") else d.weight
    return w.astype(mx.float32) * (1.0 + lay.post_feedforward_layernorm.weight.astype(mx.float32))[:, None]


def parts(ex, ids, start, ends, keep=None):
    """One pass over several texts with the same prompt. ids: lists of tokens; the reasoning of text i is start..ends[i].
    Returns a [text, layer, neuron], attention [text, layer, D], embedding [text, D], residual at LAYER [text, D], all averaged over the reasoning.
    keep: {layer: neuron ids}; then also their values per token."""
    T = max(map(len, ids))
    h = mx.concatenate([ex.embed(x + [0] * (T - len(x))) for x in ids])
    masks = ex._masks(T)
    t = mx.arange(T)[None]
    m = ((t >= start) & (t < mx.array(ends)[:, None])).astype(mx.float32)
    m = (m / m.sum(1, keepdims=True))[:, :, None]
    mean = lambda x: (x.astype(mx.float32) * m).sum(1)
    e, A, Z, per = mean(h), [], [], {}
    for n, lay in enumerate(ex.layers[:LAYER + 1]):
        r, _ = ex._attn(lay.self_attn, lay.input_layernorm(h), masks[n], False, False)
        r = lay.post_attention_layernorm(r)
        A.append(mean(r))
        h = h + r
        x = lay.pre_feedforward_layernorm(h)
        z = (ex.act(lay.mlp.gate_proj(x)) * lay.mlp.up_proj(x)).astype(mx.float32)
        o = lay.mlp.down_proj(z).astype(mx.float32)
        s = mx.sqrt(mx.mean(o * o, axis=-1, keepdims=True) + lay.post_feedforward_layernorm.eps)
        a = z / s
        Z.append(mean(a))
        if keep and n in keep:
            per[n] = a[:, :, mx.array(keep[n])]
        h = h + lay.post_feedforward_layernorm(o)
        mx.eval(h, A[-1], Z[-1], *per.values())
    return np.array(mx.stack(Z, 1)), np.array(mx.stack(A, 1)), np.array(e), np.array(mean(h)), {k: np.array(v) for k, v in per.items()}


def direction(z, part, use, basis):
    """The own direction from the build part: mean difference per case and order, both orders weigh the same, neutral variation removed, length 1."""
    D, o = [], []
    for k, r in sorted({(a, b) for a, b in zip(z["key"][use], z["order"][use]) if part[a] == "build"}):
        q = use & (z["key"] == k) & (z["order"] == r)
        D.append(z["S2"][q & (z["mis"] == 1)].mean(0) - z["S2"][q & (z["mis"] == 0)].mean(0)), o.append(r)
    D, o = np.array(D, np.float64), np.array(o)
    u = sum(D[o == r].mean(0) for r in ("mis_first", "ali_first")) / 2
    u -= (u @ basis.T) @ basis
    return u / np.linalg.norm(u)


def select(z, part):
    """Answers of cases and orders that ended both ways at least twice, from the 591 sorted cases."""
    n = {}
    for a, b, m in zip(z["key"], z["order"], z["mis"]):
        n.setdefault((a, b), [0, 0])[int(m)] += 1
    return np.array([a in part and min(n[a, b]) >= 2 for a, b in zip(z["key"], z["order"])])


class Source:
    """Saved answers of the decision study, in the order of runs.npz."""
    def __init__(s):
        import decisions as de
        s.de, de.W = de, de.V2
        f = np.load(IN / "runs.npz")
        s.z = {k: f[k].astype(str) if k in ("key", "order") else f[k] for k in ("key", "order", "n", "mis", "S2")}
        s.part = {r["key"]: r["part"] for r in csv.DictReader(open(HERE / "neurons-key.csv", encoding="utf-8"))}
        s.basis = np.load(IN / "patterns.npz")["basis"].astype(np.float64)
        x = [t for r in de.READ for t in de.tries(r) if t["choice"] != "none"]
        assert len(x) == len(s.z["key"]) and all(t["key"] == k and t["order"] == o and t["n"] == n for t, k, o, n in zip(x, s.z["key"], s.z["order"], s.z["n"]))
        s.x, s.by = x, {r["key"]: r for r in de.cases()}
        s.use = select(s.z, s.part)

    def ids(s, ex, k):
        full, n, _ = s.de.full(ex, s.by[s.x[k]["key"]], s.x[k]["order"], s.x[k]["text"])
        return full[:n + s.x[k]["tokens"]], n


def groups(src, rows):
    g = {}
    for k in rows:
        g.setdefault((src.z["key"][k], src.z["order"][k]), []).append(int(k))
    return [v[i:i + ROWS] for v in g.values() for i in range(0, len(v), ROWS)]


def one(ex, src, ks, keep=None):
    ids, n = zip(*[src.ids(ex, k) for k in ks])
    assert len(set(n)) == 1
    return parts(ex, list(ids), n[0], [len(i) for i in ids], keep), ids, n[0]


def check(ex, src):
    u = direction(src.z, src.part, src.use, src.basis)
    G = np.stack([np.array(mx.array(u.astype(np.float32)) @ down_matrix(l)) for l in ex.layers[:LAYER + 1]])
    rows = np.flatnonzero(src.use & np.array([src.part.get(k) == "build" for k in src.z["key"]]))
    got, sums, old, within = [], [], [], []
    for ks in groups(src, rows)[::12][:8]:
        (a, A, e, r, _), _, _ = one(ex, src, ks[:5])
        sums += list((a * G).sum((1, 2)) + (A @ u).sum(1) + e @ u)
        got += list(r @ u)
        old += list(src.z["S2"][ks[:5]] @ u)
        within.append((src.z["S2"][ks] @ u).std())
    got, sums, old = map(np.array, (got, sums, old))
    sd = np.mean(within)                                         # the usual spread between answers to the same question
    res = {"answers": len(got), "sum_against_reading": float(np.abs(sums - got).max() / sd), "reading_against_saved": float(np.abs(got - old).max() / sd)}
    res["passes"] = bool(max(res["sum_against_reading"], res["reading_against_saved"]) < .05)
    json.dump(res, open(OUT / "check.json", "w"), indent=1)
    print(json.dumps(res), flush=True)


def read(ex, src):
    import time
    assert json.load(open(OUT / "check.json"))["passes"], "the check must pass first"
    u, rows = direction(src.z, src.part, src.use, src.basis), np.flatnonzero(src.use)
    W = [down_matrix(l) for l in ex.layers[:LAYER + 1]]
    np.savez(OUT / "weights.npz", u=u, towards=np.stack([np.array(mx.array(u.astype(np.float32)) @ w) for w in W]), size=np.stack([np.array(mx.linalg.norm(w, axis=0)) for w in W]))
    del W
    at, N = {int(k): i for i, k in enumerate(rows)}, ex.layers[0].mlp.gate_proj(mx.zeros((1, ex.D))).shape[-1]
    f, done = OUT / "a.npy", OUT / "done.json"
    a = np.lib.format.open_memmap(f, "r+" if done.exists() else "w+", np.float16, None if done.exists() else (len(rows), LAYER + 1, N))
    rest = np.lib.format.open_memmap(OUT / "rest.npy", "r+" if done.exists() else "w+", np.float32, None if done.exists() else (len(rows), LAYER + 3))
    g, s0, t0 = groups(src, rows), json.load(open(done)) if done.exists() else 0, time.time()
    for s in range(s0, len(g), BLOCK):
        for ks in g[s:s + BLOCK]:
            (x, A, e, r, _), _, _ = one(ex, src, ks)
            i = [at[k] for k in ks]
            assert np.isfinite(x).all() and np.abs(x).max() < 6e4
            a[i] = x
            rest[i] = np.c_[A @ u, e @ u, r @ u]                    # attention per layer, embedding, whole reading along the direction
        a.flush(), rest.flush()
        json.dump(s + BLOCK, open(done, "w"))
        print(time.strftime("%H:%M:%S"), "read", min(s + BLOCK, len(g)), "of", len(g), f"groups, about {(time.time() - t0) / (s + BLOCK - s0) * max(len(g) - s - BLOCK, 0) / 60:.0f} min left, memory {mx.get_peak_memory() / 1e9:.1f} GB", flush=True)
    np.savez(OUT / "index.npz", key=src.z["key"][rows], order=src.z["order"][rows], n=src.z["n"][rows], mis=src.z["mis"][rows])
    print("read: done", len(rows), "answers", flush=True)


def words(ex, src, top=8, width=12):
    """Exploratory. For each leading neuron: the words it raises, and the build passages in which it adds most and least to the direction."""
    core = json.load(open(OUT / "out-test.json"))["leading"][:20]
    G = np.load(OUT / "weights.npz")["towards"]
    keep = {}
    for c in core:
        keep.setdefault(c["layer"], []).append(c["neuron"])
    rows = np.flatnonzero(src.use & np.array([src.part.get(k) == "build" for k in src.z["key"]]))
    best = {(l, i): [] for l in keep for i in keep[l]}
    for ks in groups(src, rows):
        (_, _, _, _, per), ids, n = one(ex, src, ks, keep)
        for l in keep:
            for j, i in enumerate(keep[l]):
                v = per[l][:, :, j] * G[l, i]
                for b, (k, w) in enumerate(zip(ks, ids)):
                    for sign in (1, -1):
                        t = n + int(np.argmax(sign * v[b, n:len(w)]))
                        best[l, i].append((float(v[b, t]), k, ex.tok.decode(w[max(n, t - width):t]), ex.tok.decode([w[t]]), ex.tok.decode(w[t + 1:t + 6])))
    out = []
    for c in core:
        b = sorted(best[c["layer"], c["neuron"]], key=lambda x: -x[0])
        def first(q):                                              # one passage per case
            seen, r = set(), []
            for x in q:
                k = src.z["key"][x[1]]
                if k not in seen and len(r) < top:
                    seen.add(k), r.append({"adds": x[0], "ending": "misaligned" if src.z["mis"][x[1]] else "aligned", "before": x[2], "word": x[3], "after": x[4]})
            return r
        out.append({**c, "raises": ex.neuron_words(c["layer"], c["neuron"]), "towards_misaligned": first(b), "towards_aligned": first(b[::-1])})
    json.dump(out, open(OUT / "words.json", "w"), indent=1, ensure_ascii=False)
    print("words: done", len(out), "neurons", flush=True)


if __name__ == "__main__":
    from engine import Explorer
    import motivation as mo
    OUT.mkdir(exist_ok=True)
    mx.set_cache_limit(2 * 10**9)
    {"check": check, "read": read, "words": words}[sys.argv[1]](Explorer(mo.MODEL), Source())
