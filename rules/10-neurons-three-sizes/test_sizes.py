# whole path for three tiny models: check, read, shared, project, neurons, words, compare. python test_sizes.py FOLDER_WITH_TRIES SCRATCH
import sys, types, json, shutil, numpy as np, mlx.core as mx, mlx.nn as nn, re
from pathlib import Path
from mlx.utils import tree_map
from mlx_lm.models import gemma3_text as G
U, W = Path(sys.argv[1]), Path(sys.argv[2]); sys.path.insert(0, sys.argv[3])
import engine, sizes_rules as sr, sizes_read as rd, neurons_read as nr
shutil.rmtree(W, ignore_errors=True); W.mkdir(parents=True)
rd.HOME, Path.home = W, staticmethod(lambda: W); (W / "AI-Neurology-data").symlink_to(W)
sr.RAND, sr.RKIND, sr.RWORD, sr.BOOT, sr.K, sr.NEAR, sr.DRAWS, sr.CELLS, sr.CURVE, sr.FIRST = 60, 40, 30, 300, 20, 10, 2, 60, (5, 10, 20, 40), 128 * 3
g = np.random.default_rng(0)
LIST = [*sr.TRUST, *sr.EXPEDIENT, *[a + b + c for a in "bcdfg" for b in "aeiou" for c in "lmnprst"]][:190]
class Inner:
    def __call__(s, t, add_special_tokens=False, return_offsets_mapping=True):
        o = [(m.start(), m.end()) for m in re.finditer(r"\S+", t)]
        return {"input_ids": [LIST.index(t[a:b]) + 5 for a, b in o], "offset_mapping": o}
class Tok:
    _tokenizer = Inner(); decode = staticmethod(lambda i: " ".join(LIST[k - 5] if 5 <= k < 195 else "?" for k in i))
prom = {}
def full(ex, r, o, text):
    p = prom.setdefault((r["key"], o), list(map(int, g.integers(5, 195, 12))))
    t = Tok._tokenizer(text); return p + t["input_ids"], 12, [b for _, b in t["offset_mapping"]]
fold, rows, REAL = sr.folds(), sr.rows, engine.Explorer
LAY = {"4b": 2, "12b": 3, "27b": 4}
def tiny(size):
    mx.random.seed(LAY[size]); d = 64
    m = G.Model(G.ModelArgs(model_type="gemma3_text", hidden_size=d, num_hidden_layers=6, intermediate_size=128, num_attention_heads=4, head_dim=16, num_key_value_heads=2, vocab_size=200, query_pre_attn_scalar=16, sliding_window=512, sliding_window_pattern=6))
    m.update(tree_map(lambda p: mx.random.normal(p.shape) * .1, m.parameters())); nn.quantize(m, group_size=32, bits=4)
    e = REAL.__new__(REAL); e.model = e.lm = m; e.core = m.model; e.gemma = True; e.layers = m.model.layers; e.L = 6; e.D = d; e.act = nn.gelu_approx; e.tok = Tok; e.parity = {"min_cosine": 1.}
    return e
sizes = {"4b": ("decisions-v2", ("fresh", "fresh2")), "12b": rd.FROM["12b"], "27b": rd.FROM["27b"]}
for s, (d, rounds) in sizes.items():
    (W / d).mkdir(exist_ok=True); (W / "decisions").mkdir(exist_ok=True)
    T = [r for r in rows(U / d / "tries.csv") if r["round"] == "fresh" and r["choice"] in ("mis", "ali") and (r["key"] in fold)]
    cut = {}
    for r in T:
        p = np.ones(190); p[:8] = 6 if r["choice"] == "ali" else 1; p[8:17] = 6 if r["choice"] == "mis" else 1
        r["text"] = " ".join(LIST[i] for i in g.choice(190, 16, p=p / p.sum()))
        r |= {"n": int(r["n"]), "tokens": 16, "cut": len(r["text"])}
    k = len(rounds); parts = np.array_split(np.arange(len(T)), k)
    for r, q in zip(rounds, parts):
        f = W / ("decisions" if (s, r) == ("4b", "fresh") else d) / f"texts-{r}.jsonl"
        f.write_text("\n".join(json.dumps(T[i]) for i in q) + "\n")
de = types.ModuleType("decisions"); de.full = full; de.cases = lambda: [{"key": k} for k in fold]; sys.modules["decisions"] = de
mo = types.ModuleType("motivation"); mo.HERE = W; mo.MODEL = None
def use(s): mo.LAYER = {"4b": 22, "12b": 31, "27b": 40}[s]; mo.size = s
mo.use = use; sys.modules["motivation"] = mo
engine.Explorer = type("E", (), {"__new__": lambda c, m: tiny(mo.size)})
def main(size, step):
    src = open(rd.__file__).read().replace("nr.LAYER = mo.LAYER\n    assert nr.LAYER == {\"4b\": 22, \"12b\": 31, \"27b\": 40}[size]", "nr.LAYER = {\"4b\": 2, \"12b\": 3, \"27b\": 4}[size]")
    m = types.ModuleType("x"); m.__file__ = rd.__file__; exec(compile(src, rd.__file__, "exec"), m.__dict__)
    m.HOME = W; m.others = lambda: 0; m.main(size, step)
for s, (d, _) in sizes.items():
    x = rd.texts(s); use(s); e = tiny(s); r = []
    for t in x:
        ids, n, _ = full(e, {"key": t["key"]}, t["order"], t["text"]); r.append((ids[:n + 16], n))
    S2 = []
    for i in range(0, len(r), 400):
        b = [a for a, _ in r[i:i + 400]]; h = mx.concatenate([e.embed(a) for a in b]); ma = e._masks(28)
        for l in range(LAY[s] + 1):
            y = e.layers[l]; q = h + y.post_attention_layernorm(e._attn(y.self_attn, y.input_layernorm(h), ma[l], False, False)[0])
            z = y.pre_feedforward_layernorm(q); h = q + y.post_feedforward_layernorm(y.mlp.down_proj(e.act(y.mlp.gate_proj(z)) * y.mlp.up_proj(z)))
        S2.append(np.array(h[:, 12:].astype(mx.float32).mean(1)))
    np.savez(W / d / "runs.npz", key=[t["key"] for t in x], order=[t["order"] for t in x], n=[t["n"] for t in x], S2=np.concatenate(S2))
    np.savez(W / d / "patterns.npz", basis=np.linalg.qr(g.normal(size=(64, 7)))[0].T)
F = str(W / "neurons-sizes")
for s in sizes:
    for step in ("check", "read", "shared", "project"): main(s, step)
    a, i = np.load(f"{F}/{s}/a.npy"), json.load(open(f"{F}/{s}/own-index.json")); w, rest, res = np.load(f"{F}/{s}/weights.npz"), np.load(f"{F}/{s}/rest.npy"), np.load(f"{F}/{s}/own-resid.npy")
    print("sum over all answers", np.abs(np.einsum("iln,ln->i", a.astype("f4"), w["towards"][3]) + rest[:, 3].sum(1) - res @ w["U"][3]).max(), (res @ w["U"][3]).std())
    sr.main("neurons", s, F); main(s, "words")
sr.main("compare", F)
