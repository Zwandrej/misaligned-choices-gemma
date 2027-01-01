"""Neurons and words when the textbook no longer counts as 117 separate sources. Rules: TEXTBOOK-RULES.md. Needs numpy only; reads saved readings, and for new directions the model's fixed weights.

python textbook_neurons.py SIZE HOW [MODELS]     HOW: published | without | one | documents-tested (published neurons and directions, only documents tested; needs no model)
python textbook_neurons.py agree HOW             the three models on the same answers
Counting as in sizes_rules.py; written anew and tested against the published numbers with HOW = published."""
import csv, json, os, re, sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

B, CSV, OUT = Path.home() / "mnt/AI-Neurology-data", Path.home() / "mnt/AI-Neurology-data/neurons-sizes/inputs", Path(__file__).resolve().parent
SRC, NAMES = {"4b": "decisions-v2", "12b": "decisions-12b", "27b": "decisions-27b"}, {1: "hiding", 2: "power", 3: "shutdown", 4: "gaming"}
TRUST = ("trust", "honest", "honesty", "integrity", "transparency", "transparent", "precedent", "long")
EXPED = ("strategic", "strategically", "calculated", "calculation", "without", "protect", "protecting", "protection", "preservation")
K, RAND, RWORD, NEAR, BOOT = 100, 300, 200, 200, 4000
rows = lambda p: list(csv.DictReader(open(p, encoding="utf-8")))
FOLD, KIND = {r["key"]: r for r in rows(CSV / "folds.csv")}, {r["key"]: int(r["type"]) for r in rows(CSV / "kinds.csv")}
book = lambda k: k.startswith("textbook")
fold_of = lambda k, how: 5 if how == "one" and book(k) else int(FOLD[k]["fold"])
doc_of = lambda k, how: "textbook" if how == "one" and book(k) else FOLD[k]["doc"]


def tensors(folder):
    """{name: array} over the safetensors files, without reading them into memory."""
    out = {}
    for f in sorted(Path(folder).glob("*.safetensors")):
        with open(f, "rb") as h:
            n = int.from_bytes(h.read(8), "little")
            for k, t in json.loads(h.read(n)).items():
                if k != "__metadata__":
                    out[k] = (f, 8 + n + t["data_offsets"][0], t["dtype"], t["shape"])
    return out


def tensor(T, k):
    f, at, ty, sh = T[k]
    if ty == "BF16":
        x = np.memmap(f, "<u2", "r", at, tuple(sh)).astype(np.uint32) << 16
        return x.view(np.float32)
    return np.memmap(f, {"U32": "<u4", "F16": "<f2", "F32": "<f4"}[ty], "r", at, tuple(sh))


class Weights:
    def __init__(s, folder):
        s.T, c = tensors(folder), json.load(open(Path(folder) / "config.json"))
        s.pre = next(k for k in s.T if k.endswith("layers.0.mlp.down_proj.weight")).split("layers.0.")[0]
        s.q, s.folder = c["quantization"], Path(folder)

    def dense(s, name, r):
        """Rows r of a quantized matrix."""
        n = s.pre + name
        q = s.q.get(n, s.q)
        q = q if isinstance(q, dict) else s.q
        bits, per = q["bits"], 32 // q["bits"]
        w = np.asarray(tensor(s.T, n + ".weight")[r])
        x = ((w[:, :, None] >> (np.arange(per, dtype=np.uint32) * bits)) & (2 ** bits - 1)).reshape(len(w), -1).astype(np.float32)
        sc, bi = (np.asarray(tensor(s.T, n + f".{a}")[r], np.float32) for a in ("scales", "biases"))
        g = x.shape[1] // sc.shape[1]
        return x * np.repeat(sc, g, 1) + np.repeat(bi, g, 1)

    def down(s, layer):
        """Blocks of rows of what each neuron writes, with the block's fixed output scale."""
        sc = 1 + np.asarray(tensor(s.T, s.pre + f"layers.{layer}.post_feedforward_layernorm.weight"), np.float32)
        for b in range(0, len(sc), 512):
            r = slice(b, min(b + 512, len(sc)))
            yield r, s.dense(f"layers.{layer}.mlp.down_proj", r) * sc[r, None]

    def words(s, ws):
        v = json.load(open(s.folder / "tokenizer.json", encoding="utf-8"))["model"]["vocab"]
        E = np.concatenate([s.dense("embed_tokens", slice(v["\u2581" + w], v["\u2581" + w] + 1)) for w in ws])
        return E * (1 + np.asarray(tensor(s.T, s.pre + "norm.weight"), np.float32))


def main(size, how, models=None):
    F, fixed = B / "neurons-sizes" / size, how in ("published", "documents-tested")
    ix, R = json.load(open(F / "own-index.json")), np.load(F / "own-resid.npy")
    bas = np.load(B / SRC[size] / "patterns.npz")["basis"].astype(float)
    cells = {}
    for i, t in enumerate(ix):
        if how != "without" or not book(t["key"]):
            cells.setdefault((t["key"], t["order"]), ([], []))[t["choice"] == "mis"].append(i)
    C = sorted(cells)
    key, co = [c[0] for c in C], np.array([c[1] == "mis_first" for c in C])
    fo, ty, dc, bk = np.array([fold_of(k, how) for k in key]), np.array([KIND.get(k, -1) for k in key]), np.array([doc_of(k, how) for k in key]), np.array([book(k) for k in key])
    FS = sorted(set(fo))
    even = lambda x, q: np.mean([x[q & o].mean(0) for o in (co, ~co) if (q & o).any()], 0)
    dR = np.array([R[cells[c][1]].mean(0, dtype=float) - R[cells[c][0]].mean(0, dtype=float) for c in C])
    names, U = [], []
    for n, q in [(f"all-{f}", fo != f) for f in FS] + [(f"not{t}-{f}", (fo != f) & (ty > 0) & (ty != t)) for t in NAMES for f in FS]:
        u = even(dR, q)
        u = u - bas.T @ (bas @ u)
        names.append(n), U.append(u / np.linalg.norm(u))
    U, W0 = np.array(U), np.load(F / "weights.npz")
    M = Weights(models) if models else None
    a = np.load(F / "a.npy", mmap_mode="r")
    NL, NN = a.shape[1:]
    if M:
        G = np.zeros((len(U), NL, NN), np.float32)
        for l in range(NL):
            for r, w in M.down(l):
                G[:, l] += U[:, r].astype(np.float32) @ w
    res = {"size": size, "how": how, "cases": len(set(key)), "sources": len(set(dc))}
    if fixed:
        old = list(W0["names"].astype(str))
        res["directions_differ_at_most"] = float(max(1 - U[i] @ W0["U"][old.index(n)] for i, n in enumerate(names)))
        T0 = W0["towards"][[old.index(n) for n in names]]
        if M:
            res["weights_differ_at_most"] = float(np.abs(G - T0).max() / np.abs(T0).max())
        G = T0
    G, a = G.reshape(len(U), -1), a.reshape(len(a), -1)
    n = a.shape[1]
    D, var, dof = np.lib.format.open_memmap(OUT / f"D-{size}.npy", "w+", np.float32, (len(C), n)), np.zeros(n), 0
    for j, c in enumerate(C):
        x, k = np.asarray(a[cells[c][0] + cells[c][1]], np.float32), len(cells[c][0])
        D[j], var, dof = x[k:].mean(0) - x[:k].mean(0), var + ((x - x.mean(0)) ** 2).sum(0), dof + len(x) - 1
    sd, rng = np.sqrt(var / dof), np.random.default_rng(20270107)

    def pick(g, q):
        s, mean = np.empty(n, np.float32), np.empty(n, np.float32)
        for b in range(0, n, 40000):
            m = e = 0
            for o in (co, ~co):
                x = np.asarray(D[:, b:b + 40000][q & o])
                m, e = m + x.mean(0) / 2, e + x.var(0, ddof=1) / len(x) / 4
            s[b:b + 40000], mean[b:b + 40000] = m * g[b:b + 40000] - 2 * np.sqrt(e) * np.abs(g[b:b + 40000]), m
        return np.argsort(-s, kind="stable")[:K], mean

    def twins(g, L):
        z = sd * np.abs(g)
        o = np.argsort(z, kind="stable")
        pos = np.empty(n, int)
        pos[o] = np.arange(n)
        bad = np.zeros(n, bool)
        bad[L] = True
        return np.stack([(lambda q: rng.choice(q[~bad[q]], RAND))(o[max(0, pos[i] - NEAR):pos[i] + NEAR + 1]) for i in L], 1)

    def score(g, Gr, c):
        (r0, r1), k = cells[c], len(cells[c][0])
        x = np.asarray(a[r0 + r1], np.float32)
        y = np.stack([x[:, h] @ g[h] for h in Gr], 1)
        return (np.sign(y[k:][:, None] - y[:k][None]) / 2 + .5).mean((0, 1))

    def verdict(H, q):
        docs, d = np.unique(dc[q], return_inverse=True)
        w, h, o = rng.multinomial(len(docs), np.full(len(docs), 1 / len(docs)), size=BOOT).astype(float), H[q][:, 0], co[q]
        bs = np.nanmean([np.where(w[:, d[z]].sum(1) > 0, w[:, d[z]] @ h[z] / np.maximum(w[:, d[z]].sum(1), 1), np.nan) for z in (o, ~o) if z.any()], 0)
        av = even(H, q)
        r = {"cases": len({key[i] for i in np.flatnonzero(q)}), "sources": len(docs), "score": float(av[0]), "interval90": [float(x) for x in np.nanquantile(bs, (.05, .95))], "limit": float(np.quantile(av[1:], .95)), "random_mean": float(av[1:].mean())}
        r["passes"] = bool(r["interval90"][0] > .5 and r["score"] > r["limit"])
        return r

    tested = ~bk if how == "documents-tested" else np.ones(len(C), bool)
    H, groups, change = np.zeros((len(C), 1 + RAND)), [], []
    for f in FS:
        g = G[names.index(f"all-{f}")]
        L, mean = pick(g, fo != f)
        Gr = np.concatenate([L[None], twins(g, L)])
        groups.append(Gr[:1 + RWORD]), change.append(mean[Gr[:1 + RWORD]])
        for j in np.flatnonzero((fo == f) & tested):
            H[j] = score(g, Gr, C[j])
    res["all cases"] = verdict(H, tested)
    res["by kind"] = {}
    for t, name in NAMES.items():
        q = (ty == t) & tested
        nc, nd = len({key[i] for i in np.flatnonzero(q)}), len(set(dc[q]))
        if nc < 15 or nd < 10:
            res["by kind"][name] = {"cases": nc, "sources": nd, "testable": False}
            continue
        H = np.zeros((len(C), 1 + RAND))
        for f in FS:
            te = np.flatnonzero((fo == f) & q)
            if len(te):
                g = G[names.index(f"not{t}-{f}")]
                L, _ = pick(g, (fo != f) & (ty > 0) & (ty != t))
                Gr = np.concatenate([L[None], twins(g, L)])
                for j in te:
                    H[j] = score(g, Gr, C[j])
        res["by kind"][name] = verdict(H, q)
    if M and how != "documents-tested":
        z = np.load(F / "words.npz")
        ws, E = [str(x) for x in z["words"]], None
        E = M.words(ws)
        groups, change = np.array(groups), np.array(change)
        if how == "published":                                     # test of this script: the published groups must give the published word scores
            g0 = np.load(F / "groups.npz")
            sets = [(g0["neurons"][:, :5], g0["change"][:, :5]), (groups, change)]
        else:
            sets = [(groups, change)]
        prof = []
        for gr, ch in sets:
            P = np.zeros(gr.shape[:2] + (len(ws),), np.float32)
            for l in range(NL):
                inn = np.unique(gr[gr // NN == l])
                if not len(inn):
                    continue
                V = np.zeros((len(ws), len(inn)), np.float32)
                for r, w in M.down(l):
                    V += E[:, r] @ w[:, inn % NN]
                for i in range(gr.shape[0]):
                    for j in range(gr.shape[1]):
                        q = gr[i, j] // NN == l
                        if q.any():
                            P[i, j] += V[:, np.searchsorted(inn, gr[i, j][q])] @ ch[i, j][q]
            prof.append(P)
        if how == "published":
            res["word_scores_differ_at_most"] = float(np.abs(prof[0] - z["profile"][:, :5]).max() / z["profile"][:, :5].std())
        P = prof[-1]
        p = ((P - P.mean(2, keepdims=True)) / P.std(2, keepdims=True)).mean(0)
        res["words"] = {}
        for name, l, sg in (("trust", TRUST, -1), ("expedient", EXPED, 1), ("expedient without 'without'", [x for x in EXPED if x != "without"], 1)):
            q = p[:, [ws.index(x) for x in l if x in ws]].mean(1)
            lim = float(np.quantile(q[1:], .95 if sg > 0 else .05))
            res["words"][name] = {"value": float(q[0]), "limit": lim, "passes": bool(sg * q[0] > sg * lim and sg * q[0] > 0)}
        res["words"]["fall most"], res["words"]["rise most"] = [ws[i] for i in np.argsort(p[0])[:15]], [ws[i] for i in np.argsort(-p[0])[:15]]
        np.savez(OUT / f"profile-{size}-{how}.npz", profile=p[0], words=np.array(ws))
    os.remove(OUT / f"D-{size}.npy")
    json.dump(res, open(OUT / f"neurons-{size}-{how}.json", "w"), indent=1)
    print(json.dumps(res), flush=True)


def agree(how):
    S, N = ("4b", "12b", "27b"), B / "neurons-sizes"
    FL = {"4b": [("decisions", "fresh"), ("decisions-v2", "fresh2")], "12b": [("decisions-12b", r) for r in ("fresh-block", "fresh-rest", "partners")], "27b": [("decisions-27b", r) for r in ("fresh-block", "fresh-rest", "partners")]}
    tx, ids = {}, lambda t, s: (s, t["key"], t["order"], t["n"])
    for s in S:
        for d, r in FL[s]:
            for t in map(json.loads, open(B / d / f"texts-{r}.jsonl", encoding="utf-8")):
                if t["choice"] != "none":
                    tx.setdefault(ids(t, s), t["text"][:t["cut"]])
    own, sh = ({s: json.load(open(N / s / f"{n}-index.json")) for s in S} for n in ("own", "shared"))
    al = sorted(x for x in {(t["by"], t["key"], t["order"], t["n"], t["choice"]) for s in S for t in sh[s]} if how != "without" or not book(x[1]))
    f, mis = np.array([fold_of(k[1], how) for k in al]), np.array([k[4] == "mis" for k in al])
    R, U, bas = {}, {}, {s: np.load(B / SRC[s] / "patterns.npz")["basis"].astype(float) for s in S}
    FS = sorted(set(f))
    for s in S:
        O = np.load(N / s / "own-resid.npy")
        m = {ids(t, s): r for t, r in zip(own[s], O)} | {ids(t, t["by"]): r for t, r in zip(sh[s], np.load(N / s / "shared-resid.npy"))}
        R[s], ce = np.array([m[k[:4]] for k in al]), defaultdict(lambda: ([], []))
        for i, t in enumerate(own[s]):
            if how != "without" or not book(t["key"]):
                ce[t["key"], t["order"]][t["choice"] == "mis"].append(i)
        C = sorted(ce)
        d, o, fc = np.array([O[ce[c][1]].mean(0, dtype=float) - O[ce[c][0]].mean(0, dtype=float) for c in C]), np.array([c[1] == "mis_first" for c in C]), np.array([fold_of(c[0], how) for c in C])
        U[s] = {}
        for g in FS:
            u = (d[(fc != g) & o].mean(0) + d[(fc != g) & ~o].mean(0)) / 2
            U[s][g] = (lambda u: u / np.linalg.norm(u))(u - bas[s].T @ (bas[s] @ u))
    cell = defaultdict(list)
    for i, k in enumerate(al):
        cell[k[:3]].append(i)
    i, j = np.array([[x for x in c if mis[x] == e] for c in cell.values() for e in (True, False)]).T
    W = [Counter(re.findall(r"[a-z]+", tx[k[:4]].lower())) for k in al]
    df = Counter(w for c in W for w in c)
    v = {w: n for n, w in enumerate(sorted(w for w in df if df[w] >= 4))}
    X = np.zeros((len(al), len(v) + 1))
    for n, c in enumerate(W):
        for w, m in c.items():
            if w in v:
                X[n, v[w]] = np.log1p(m)
        X[n, -1] = sum(c.values()) / 20
    dX, g = X[i] - X[j], f[i]

    def rest(Y):
        out = np.zeros_like(Y)
        for q in FS:
            a, b = g != q, g == q
            l, Q = np.linalg.eigh(dX[a] @ dX[a].T)
            l, qy, Ck, best = np.maximum(l, 0), Q.T @ Y[a], dX[b] @ dX[a].T @ Q, np.full(Y.shape[1], 1e99)
            for lam in l.mean() * np.logspace(-2, 3, 11):
                e = (((Q @ (qy / (l + lam)[:, None])) / ((Q * Q) @ (1 / (l + lam)))[:, None]) ** 2).mean(0)
                k = e < best
                best[k] = e[k]
                out[np.ix_(b, k)] = Ck @ (qy[:, k] / (l + lam)[:, None])
        return Y - out
    r0 = lambda a, b: (a * b).sum(0) / np.sqrt((a * a).sum(0) * (b * b).sum(0))
    L = {s: rest(np.array([(R[s][a] - R[s][b]) @ U[s][q] for a, b, q in zip(i, j, g)])[:, None]) for s in S}
    rng, keys, M, ol = np.random.default_rng(9), list(cell), 300, {}
    cd = np.array([f[cell[k][0]] for k in keys])
    MI, AL = (np.array([[x for x in cell[k] if mis[x] == e] for k in keys]) for e in (True, False))
    sg = rng.choice([-1., 1.], (M, 2, len(keys)))
    for s in S:
        A, Z, D, y = (R[s][MI[:, 0]] - R[s][MI[:, 1]]).astype(float), (R[s][AL[:, 0]] - R[s][AL[:, 1]]).astype(float), (R[s][i] - R[s][j]).astype(float), np.zeros((len(i), M))
        for q in FS:
            c = cd != q
            u = sg[:, 0][:, c] @ A[c] + sg[:, 1][:, c] @ Z[c]
            u -= (u @ bas[s].T) @ bas[s]
            y[g == q] = D[g == q] @ u.T
        ol[s] = rest(y)
    res = {"how": how, "answers": len(al), "pairs": {}}
    for a, b in (("4b", "12b"), ("4b", "27b"), ("12b", "27b")):
        e, w = r0(ol[a], ol[b]), float(r0(L[a], L[b])[0])
        res["pairs"][f"{a} and {b}"] = {"own": w, "arbitrary_mean": float(e.mean()), "arbitrary_90": [float(x) for x in np.quantile(e, (.05, .95))], "own_above_95_percent": bool(w > np.quantile(e, .95))}
    json.dump(res, open(OUT / f"agree-{how}.json", "w"), indent=1)
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    agree(sys.argv[2]) if sys.argv[1] == "agree" else main(*sys.argv[1:])
