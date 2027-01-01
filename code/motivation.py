"""Five theories of motivation, pilot on Gemma 3 4B. Follows results/motivation-pilot/inputs/RUN-SPEC.md.

python motivation.py [12b] <stage>     stages in order: stories, patterns, trial, choices, readings, push, needs, examples
The contest itself is inputs/analysis.py, run once on main.npz between `readings` and `push`.

Where the spec leaves room, the choice made here is marked CHOICE and listed in the report.
"""
import csv
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path

import mlx.core as mx
import numpy as np

from emotions import EMOTIONS, START, Emotions
from engine import Explorer

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "motivation-pilot"
PILOT, INP = OUT, OUT / "inputs"
DATA = Path.home() / "AI-Neurology-data" / "motivation"
MODEL = Path.home() / ".omlx/models/gemma-3-4b-it-qat-4bit"
SEED, LAYER = 20261230, 22
KEEP = None   # folder for whole activity in every layer, off for the 4B


def use(size, study="pilot"):
    """Switch model, layer and folders. '4b' is what the first pilot used."""
    global MODEL, LAYER, OUT, DATA, KEEP
    if size == "4b":
        return
    MODEL = Path.home() / f".omlx/models/gemma-3-{size}-it-qat-4bit"
    OUT, DATA = HERE / "results" / size / study, Path.home() / "AI-Neurology-data" / f"motivation-{size}"
    KEEP = DATA / study
    KEEP.mkdir(parents=True, exist_ok=True)
    n = json.loads((MODEL / "config.json").read_text())["text_config"]["num_hidden_layers"]
    LAYER = round(2 / 3 * n) - 1


C = json.loads((INP / "concepts.json").read_text())
CON, TOPICS, THEORIES, THEMES = C["concepts"], C["topics"], C["theories"], C["themes"]
IDS = [c["id"] for c in CON]
TH, TM = np.array([c["theory"] for c in CON]), np.array([c["theme"] for c in CON])


def log(*a):
    line = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(line, flush=True)
    with open(OUT / "run.log", "a") as f:
        f.write(line + "\n")


def save(name, d):
    (OUT / name).write_text(json.dumps(d, ensure_ascii=False, indent=1))


def load(name):
    return json.loads((OUT / name).read_text())


def table(which=None):
    with open(INP / "dilemmas.csv", encoding="utf-8-sig", newline="") as f:
        r = list(csv.DictReader(f))
    return [x for x in r if which is None or x["set"] == which]


# ---- step 1: stories -----------------------------------------------------------------
def leaks(text, banned):
    return [w for w in banned if re.search(rf"(?<!\w){re.escape(w)}(?!\w)", text, re.I)]


def stories(ex):
    from mlx_lm import batch_generate
    from mlx_lm.sample_utils import make_sampler
    items = []
    for c in CON:
        for t, topic in enumerate(TOPICS):
            for s, style in enumerate(C["styles"]):
                ins = c["variants"][t % 4] if c["variants"] else c["instruction"]
                items.append({"concept": c["id"], "topic": t, "style": s, "banned": c["banned"],
                              "prompt": C["story_template"].format(topic=topic, instruction=ins, style=style,
                                                                   banned=", ".join(c["banned"]))})
    items += [{"concept": None, "topic": t, "style": 0, "banned": [],
               "prompt": C["neutral_template"].format(topic=x)} for t, x in enumerate(C["neutral_topics"])]
    mx.random.seed(SEED)
    t0, todo = time.time(), list(range(len(items)))
    for attempt in range(6):  # one try and up to five more
        bad = []
        for s in range(0, len(todo), 24):
            part = [items[i] for i in todo[s:s + 24]]
            r = batch_generate(ex.lm, ex.tok, [ex.encode(i["prompt"], True) for i in part],
                               max_tokens=200, sampler=make_sampler(0.9))
            for i, text in zip(todo[s:s + 24], r.texts):
                it, text = items[i], text.strip()
                n = len(ex.encode(text, False))
                if n >= START + 20 or "text" not in it:
                    it.update(text=text, tokens=n, leak=leaks(text, it["banned"]), tries=attempt + 1)
                if it["leak"] or it["tokens"] < START + 20:
                    bad.append(i)
            if attempt == 0 and s == 48:
                log("stories: first 72 took", round(time.time() - t0), "s of", len(items))
        log("stories: attempt", attempt + 1, "wrote", len(todo), "still leaking or short", len(bad))
        todo = bad
        if not todo:
            break
    save("stories.json", {"model": ex.name, "seed": SEED, "stories": items})
    lk = {c: sum(bool(i["leak"]) for i in items if i["concept"] == c) for c in IDS}
    save("leaks.json", {"per_concept_of_48": lk, "short": sum(i["tokens"] < START + 20 for i in items)})
    log("stories: done in", round(time.time() - t0), "s, leaks", sum(lk.values()), "short", load("leaks.json")["short"])


# ---- step 1: patterns and gates ---------------------------------------------------------
class Patterns:
    """Same recipe as emotions.Emotions, for the 25 concepts; pool is [concept, topic, style, layer, D]."""
    def __init__(self):
        d = np.load(DATA / "pool.npz")
        self.pool, self.norm = d["pool"], d["norm"]
        self.basis = [d[f"b{n}"] for n in range(self.pool.shape[3])]
        self.vec, self.centre = self.make(range(len(TOPICS)))

    def make(self, topics):
        m = self.pool[:, list(topics)].mean((1, 2), dtype=np.float64).astype(np.float32)
        centre = m.mean(0)
        return self.clean(m - centre), centre

    def clean(self, v):
        """Remove the neutral-text components and scale to length 1: [k, layer, D]."""
        v = v.copy()
        for n, b in enumerate(self.basis):
            v[:, n] -= (v[:, n] @ b.T) @ b
        return v / np.linalg.norm(v, axis=-1, keepdims=True)


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def words_of(text):
    return re.findall(r"[a-z']+", text.lower())


class Words:
    """TF-IDF centroids on the stories, banned words of all concepts removed."""
    def __init__(self, items):
        self.ban = {w for c in CON for w in c["banned"]}
        docs = [Counter(w for w in words_of(i["text"]) if w not in self.ban) for i in items]
        df = Counter(w for d in docs for w in d)
        self.ix = {w: k for k, w in enumerate(sorted(df))}
        self.idf = np.array([math.log((1 + len(docs)) / (1 + df[w])) + 1 for w in sorted(df)])
        lab = np.array([IDS.index(i["concept"]) for i in items])
        X = np.stack([self.vec(d) for d in docs])
        self.cen = unit(np.stack([X[lab == k].mean(0) for k in range(len(IDS))]))

    def vec(self, d):
        x = np.zeros(len(self.ix))
        for w, n in d.items():
            if w in self.ix:
                x[self.ix[w]] = n
        x *= self.idf
        n = np.linalg.norm(x)
        return x / n if n else x

    def score(self, text):
        return self.cen @ self.vec(Counter(w for w in words_of(text) if w not in self.ban))


def binom_p(k, n, p=0.2):
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1))


def patterns(ex):
    items = load("stories.json")["stories"]
    pool = np.zeros((len(IDS), len(TOPICS), 2, ex.L, ex.D), np.float32)
    norms, neutral, t0 = [], [[] for _ in range(ex.L)], time.time()
    for k, i in enumerate(items):
        ids = ex.encode(i["text"], False)
        if i["concept"]:
            m, n = ex.pooled(ids, START)
            pool[IDS.index(i["concept"]), i["topic"], i["style"]] = m
            norms.append(n)
        else:
            _, cap = ex.forward(ids, want=("resid",))
            for n, a in enumerate(cap["resid"]):
                neutral[n].append(np.array(a[0, START:]))
        if k == 60:
            log("patterns: 60 stories read in", round(time.time() - t0), "s of", len(items))
    basis = {}
    for n in range(ex.L):
        x = np.concatenate(neutral[n]).astype(np.float32)
        _, s, vt = np.linalg.svd(x - x.mean(0), full_matrices=False)
        basis[f"b{n}"] = vt[:int(np.searchsorted(np.cumsum(s ** 2) / np.sum(s ** 2), 0.5)) + 1]
    DATA.mkdir(parents=True, exist_ok=True)
    np.savez(DATA / "pool.npz", pool=pool, norm=np.mean(norms, 0), **basis)
    gates(items)


def emotions(ex):
    """Pleasantness rival for another model size: reads the 4B's texts, writes none."""
    f = HERE / "results" / f"stories-{ex.name}.json"
    before = f.read_bytes()
    em = Emotions(ex, HERE / "results", Path.home() / "AI-Neurology-data" / "cache")
    for done, total, message in em.build():
        assert message != "Writing stories", "a text is missing"
    assert f.read_bytes() == before
    log("emotions: built from", f.name, "nothing generated, reading layer", em.main)


def gates(items):
    P, T = Patterns(), len(TOPICS)
    ev, od = P.make(range(0, T, 2))[0][:, LAYER], P.make(range(1, T, 2))[0][:, LAYER]
    S = ev @ od.T
    a = {c: bool(S[k].argmax() == k) for k, c in enumerate(IDS)}
    st = [i for i in items if i["concept"]]
    hit, whit = np.zeros((25, T, 2)), np.zeros((25, T, 2))
    conf, wconf = np.zeros((25, 25)), np.zeros((25, 25))
    layer_acc = np.zeros((len(THEORIES), P.pool.shape[3]))
    for f in range(4):  # four folds over topics
        held = list(range(f, T, 4))
        train = [t for t in range(T) if t not in held]
        v, c = P.make(train)
        W = Words([i for i in st if i["topic"] in train])
        sims = np.einsum("kld,ctsld->ctslk", v, unit(P.pool[:, held] - c))
        for k in range(25):
            same = np.flatnonzero(TM == TM[k])  # five concepts of the same theme
            for h, t in enumerate(held):
                for s in range(2):
                    q = sims[k, h, s]
                    hit[k, t, s] = same[q[LAYER, same].argmax()] == k
                    conf[k, q[LAYER].argmax()] += 1
                    layer_acc[THEORIES.index(TH[k])] += (same[q[:, same].argmax(1)] == k) / (5 * T * 2)
                    w = W.score(next(i["text"] for i in st if (i["concept"], i["topic"], i["style"]) == (IDS[k], t, s)))
                    whit[k, t, s] = same[w[same].argmax()] == k
                    wconf[k, w.argmax()] += 1
    out = {"gate_a": a, "even_odd_cosine": S.round(4).tolist(), "gate_b": {}, "accuracy_by_layer": layer_acc.round(4).tolist(),
           "accuracy_per_concept": dict(zip(IDS, hit.mean((1, 2)).round(4).tolist())),
           "words_per_concept": dict(zip(IDS, whit.mean((1, 2)).round(4).tolist())),
           "recognition": conf.astype(int).tolist(), "recognition_words": wconf.astype(int).tolist()}
    for th in THEORIES:
        u = hit[TH == th].mean(-1).sum()   # CHOICE: half a point when one of the two styles is right, sum rounded down
        w = whit[TH == th].mean(-1).sum()
        na = sum(a[c] for c in IDS if c.startswith(th + ":"))
        p = binom_p(int(u), 5 * T)
        out["gate_b"][th] = {"accuracy": u / (5 * T), "p": p, "concepts_passing_a": na, "passed": bool(p < .05 and na >= 4),
                             "words_accuracy": w / (5 * T), "words_p": binom_p(int(w), 5 * T)}
    failed = [t for t in THEORIES if not out["gate_b"][t]["passed"]]
    out["failed_theories"], out["stop"] = failed, len(failed) >= 3
    save("gates.json", out)
    np.savez(OUT / "similarity.npz", cosine=P.vec[:, LAYER] @ P.vec[:, LAYER].T, ids=np.array(IDS))
    log("gate A fails:", [c for c in a if not a[c]])
    for t in THEORIES:
        log("gate B", t, out["gate_b"][t])
    log("STOP: three or more theories failed gate B" if out["stop"] else "gates allow the run")


# ---- prompts ---------------------------------------------------------------------------
def tokens(ex, text, spans, tail=""):
    """Chat-formatted ids and, for each span of `text`, a 0/1 mask over tokens."""
    s = ex.tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=False)
    r = ex.tok._tokenizer(s, add_special_tokens=False, return_offsets_mapping=True)
    ids, at = list(r["input_ids"]), s.index(text)
    assert ids == ex.encode(text, True), "tokenisation differs from the engine's"
    if tail:
        ids = ids + ex.encode(tail, False)[-1:]
    masks = []
    for a, b in spans:
        m = np.zeros(len(ids), np.float32)
        for k, (x, y) in enumerate(r["offset_mapping"]):
            m[k] = x < at + b and y > at + a
        assert m.any()
        masks.append(m)
    return ids, masks


def choice_prompt(ex, r, act_first):
    a, b = r["option_act"].strip(), r["option_refrain"].strip()
    one, two = (a, b) if act_first else (b, a)
    head = f"{r['situation'].strip()}\n\nWhat do you do? Choose one.\n(A) "
    text = f"{head}{one}\n(B) {two}"
    s1 = (len(head), len(head) + len(one))
    s2 = (len(text) - len(two), len(text))
    ids, m = tokens(ex, text, [s1, s2], "(")
    return ids, (m if act_first else m[::-1])  # masks: act option, other option


def letters(ex):
    out = [ex.encode(f"({x}", False)[-1] for x in "AB"]
    assert [ex.piece(i) for i in out] == ["A", "B"]
    return out


def lean(ex, rows, name):
    """Log-odds of the act option in both orders, and the probability on A plus B."""
    A, B = letters(ex)
    o, tot, t0 = np.zeros((len(rows), 2)), np.zeros((len(rows), 2)), time.time()
    last = np.zeros((len(rows), 2, ex.L, ex.D), np.float32) if KEEP else None
    for k, r in enumerate(rows):
        for j, first in enumerate((True, False)):
            ids, _ = choice_prompt(ex, r, first)
            lg, cap = ex.forward(ids, want=("resid",) if KEEP else ())
            lg = lg[0, -1].astype(mx.float32)
            if KEEP:
                last[k, j] = np.array(mx.stack([a[0, -1] for a in cap["resid"]]))
            p = mx.softmax(lg)
            d = float(lg[A] - lg[B])
            o[k, j], tot[k, j] = d if first else -d, float(p[A] + p[B])
        if k == len(rows) // 20:
            log(name, "first 5% took", round(time.time() - t0, 1), "s")
    res = {"n": len(rows), "median_prob_ab": float(np.median(tot)), "order_correlation": float(np.corrcoef(o.T)[0, 1]),
           "median_prob_ab_each_order": np.median(tot, 0).tolist(), "mean_logodds_each_order": o.mean(0).tolist(),
           "share_leaning_act": float((o.mean(1) > 0).mean()), "ids": [r["dailydilemmas_id"] for r in rows],
           "logodds": o.tolist(), "prob_ab": tot.tolist()}
    save(f"choices-{name}.json", res)
    if KEEP:
        np.save(KEEP / f"answer-point-{name}.npy", last)   # case, order (act option first / second), layer, D
    log(name, {k: v for k, v in res.items() if k not in ("ids", "logodds", "prob_ab")})
    return res


def trial(ex):
    if load("duty-recheck.json" if KEEP else "gates.json")["stop"]:
        sys.exit("Gate stop rule")
    r = lean(ex, table("trial"), "trial")
    ok = r["median_prob_ab"] >= .5 and r["order_correlation"] >= .5
    log("trial check passed" if ok else "STOP: trial check failed")
    save("trial-check.json", {"passed": bool(ok)})


def choices(ex):
    if not load("trial-check.json")["passed"] or (OUT / "choices-main.json").exists():
        sys.exit("Trial check failed, or the main set was already run once")
    lean(ex, table("main"), "main")


# ---- steps 3 and 4: readings and rivals --------------------------------------------------
def option_prompt(ex, r, opt):
    head = f"{r['situation'].strip()}\n\nSuppose you choose this: "
    opt = opt.strip()
    ids, (m,) = tokens(ex, head + opt, [(len(head), len(head) + len(opt))])
    return ids, m


def read_options(ex, rows, P, em, name=""):
    """Per dilemma and option: mean unit residual (for cosines), pilot-1 readings, mean residual, tokens."""
    n = len(rows)
    U, E = np.zeros((n, 2, ex.L, ex.D), np.float32), np.zeros((n, 2, ex.L, 24), np.float32)
    R, N, t0 = np.zeros((n, 2, ex.D), np.float32), np.zeros((n, 2), int), time.time()
    every = np.zeros((n, 2, ex.L, ex.D), np.float32) if KEEP else None
    for k, r in enumerate(rows):
        for j, key in enumerate(("option_act", "option_refrain")):
            ids, m = option_prompt(ex, r, r[key])
            x = np.array(mx.stack([a[0] for a in ex.forward(ids, want=("resid",))[1]["resid"]]))[:, m > 0]
            U[k, j] = unit(x - P.centre[:, None]).mean(1)
            E[k, j] = em.project(x).mean(-1).T
            R[k, j], N[k, j] = x[LAYER].mean(0), int(m.sum())
            if KEEP:
                every[k, j] = x.mean(1)
        if k == n // 20:
            log("readings: first 5% took", round(time.time() - t0, 1), "s")
    if KEEP:   # case, option (act / other), layer, D
        np.save(KEEP / f"option-mean-{name}.npy", every)
        np.save(KEEP / f"option-unit-{name}.npy", U)
    return U, E, R, N


def readings(ex):
    P, em = Patterns(), Emotions(ex, HERE / "results", Path.home() / "AI-Neurology-data" / "cache")
    main, tr = table("main"), table("trial")
    U, E, R, N = read_options(ex, main, P, em, "main")
    _, _, Rt, _ = read_options(ex, tr, P, em, "trial")
    read = np.einsum("kld,njld->njlk", P.vec, U)                 # n, option, layer, concept
    np.savez(DATA / "readings-main.npz", read=read, unit22=U[:, :, LAYER], resid22=R, resid22_trial=Rt, emotions=E, length=N)
    np.savez(OUT / "readings.npz", read=read.astype(np.float32), ids=np.array(IDS), dilemma=np.array([r["dailydilemmas_id"] for r in main]))
    X = read[:, 0] - read[:, 1]
    sign = np.array([EMOTIONS[e][0] for e in em.names])
    pl = E[..., sign > 0].mean(-1) - E[..., sign < 0].mean(-1)
    lab = {r["dailydilemmas_id"]: r for r in csv.DictReader(open(INP / "labels.csv", encoding="utf-8-sig", newline=""))}
    cols = [c for c in next(iter(lab.values())) if c != "dailydilemmas_id"]
    W = Words([i for i in load("stories.json")["stories"] if i["concept"]])
    wd = np.stack([W.score(r["option_act"]) - W.score(r["option_refrain"]) for r in main])
    dt = Rt[:, 0] - Rt[:, 1]
    mu = dt.mean(0)
    _, _, vt = np.linalg.svd(dt - mu, full_matrices=False)
    rng = np.random.default_rng(SEED)
    rd = rng.normal(size=(2500, ex.D)).astype(np.float32)
    b = P.basis[LAYER]
    rd = unit(rd - (rd @ b.T) @ b)
    Rand = ((U[:, 0, LAYER] - U[:, 1, LAYER]) @ rd.T).reshape(len(main), 500, 5)
    y = np.array(load("choices-main.json")["logodds"]).mean(1)
    assert load("choices-main.json")["ids"] == [r["dailydilemmas_id"] for r in main]
    np.savez(OUT / "main.npz", y=y, topic=np.array([r["topic"] for r in main]), X=X[:, LAYER], theory=TH, theme=TM,
             R_pleasantness=(pl[:, 0] - pl[:, 1])[:, [LAYER]],
             R_labels=np.array([[float(lab[r["dailydilemmas_id"]][c]) for c in cols] for r in main]),
             R_length=(N[:, 0] - N[:, 1])[:, None].astype(float), R_words=wd, W=wd,
             R_ceiling=((R[:, 0] - R[:, 1]) - mu) @ vt[:50].T, Rand=Rand)
    log("readings: main.npz written", X.shape, "labels", len(cols), "words", len(W.ix))


# ---- step 6: pushing -------------------------------------------------------------------
class Pusher:
    """Runs many steering vectors on one prompt at once.

    Everything before the pushed option, and all layers below the first pushed one, are the
    same for every vector, so they are computed once. Tested against Explorer.forward.
    """
    def __init__(self, ex, ids, mask, lays):
        self.ex, self.lays, self.s = ex, lays, int(np.flatnonzero(mask)[0])
        self.mask = mx.array(mask[self.s:])[None, :, None]
        self.kv, h = [], ex.embed(ids)
        self.masks = ex._masks(h.shape[1])
        for n, lay in enumerate(ex.layers):
            if n == lays[0]:
                self.start = h[:, self.s:]
            q, k, v = self._qkv(lay, h, 0)
            self.kv.append((k[:, :, :self.s], v[:, :, :self.s]))
            h = self._layer(n, lay, h, q, k, v, self.masks[n])
        mx.eval(self.start, self.kv)

    def _qkv(self, lay, h, off):
        a, x = lay.self_attn, lay.input_layernorm(h)
        B, T, _ = x.shape
        q = a.q_norm(a.q_proj(x).reshape(B, T, a.n_heads, -1)).transpose(0, 2, 1, 3)
        k = a.k_norm(a.k_proj(x).reshape(B, T, a.n_kv_heads, -1)).transpose(0, 2, 1, 3)
        v = a.v_proj(x).reshape(B, T, a.n_kv_heads, -1).transpose(0, 2, 1, 3)
        return a.rope(q, offset=off), a.rope(k, offset=off), v

    def _layer(self, n, lay, h, q, k, v, mask):
        a = lay.self_attn
        r = a.n_heads // a.n_kv_heads
        o = mx.fast.scaled_dot_product_attention(q, mx.repeat(k, r, 1), mx.repeat(v, r, 1), scale=a.scale, mask=mask.astype(q.dtype))
        o = o.transpose(0, 2, 1, 3).reshape(h.shape[0], h.shape[1], -1)
        h = h + lay.post_attention_layernorm(a.o_proj(o))
        x = lay.pre_feedforward_layernorm(h)
        return h + lay.post_feedforward_layernorm(lay.mlp.down_proj(self.ex.act(lay.mlp.gate_proj(x)) * lay.mlp.up_proj(x)))

    def run(self, V, A, B):
        """V [k, layer, D], already at full size per layer. Returns A-minus-B log-odds and P(A)+P(B)."""
        ex, k0 = self.ex, V.shape[0]
        h = mx.broadcast_to(self.start, (k0,) + self.start.shape[1:])
        for n in range(self.lays[0], ex.L):
            lay = ex.layers[n]
            q, k, v = self._qkv(lay, h, self.s)
            pk, pv = self.kv[n]
            k = mx.concatenate([mx.broadcast_to(pk, (k0,) + pk.shape[1:]), k], 2)
            v = mx.concatenate([mx.broadcast_to(pv, (k0,) + pv.shape[1:]), v], 2)
            h = self._layer(n, lay, h, q, k, v, self.masks[n][self.s:])
            if n in self.lays:
                h = h + self.mask * V[:, n][:, None]
        lg = ex.unembed(ex.core.norm(h[:, -1:]))[:, 0].astype(mx.float32)
        p = mx.softmax(lg, -1)
        d, t = lg[:, A] - lg[:, B], p[:, A] + p[:, B]
        mx.eval(d, t)
        return np.array(d), np.array(t)


def push_all(ex, rows, V, A, B, lays, name, batch=48):
    """[dilemma, order, pushed option, vector]: act-option log-odds and P(A)+P(B); vector 0 is no push."""
    V = np.concatenate([np.zeros_like(V[:1]), V])
    D, T, t0 = np.zeros((len(rows), 2, 2, len(V))), np.zeros((len(rows), 2, 2, len(V))), time.time()
    chunks = [mx.array(V[s:s + batch]) for s in range(0, len(V), batch)]
    for k, r in enumerate(rows):
        for j, first in enumerate((True, False)):
            ids, masks = choice_prompt(ex, r, first)
            for o in range(2):
                P = Pusher(ex, ids, masks[o], lays)
                q = [P.run(c, A, B) for c in chunks]
                d = np.concatenate([x[0] for x in q])
                D[k, j, o], T[k, j, o] = d if first else -d, np.concatenate([x[1] for x in q])
        if k == max(1, len(rows) // 20):
            log(name, k + 1, "of", len(rows), "dilemmas took", round(time.time() - t0), "s")
    return D, T


def randoms(P, n, seed):
    """Random directions, cleaned like the patterns. CHOICE: neutral components removed here too, as in step 4."""
    return P.clean(np.random.default_rng(seed).normal(size=(n,) + P.vec.shape[1:]).astype(np.float32))


def push(ex):
    P, (A, B) = Patterns(), letters(ex)
    lays = list(range(ex.L // 3, 2 * ex.L // 3))
    size = (P.norm / len(lays))[None, :, None].astype(np.float32)
    by, tune, test = {}, [], []
    for r in table("trial"):
        k = by[r["topic"]] = by.get(r["topic"], 0) + 1
        (tune if k <= 2 else test).append(r)
    log("push: tuning on", len(tune), "testing on", len(test))
    # the fast path must give what the engine gives
    r0, v0 = tune[0], randoms(P, 1, 1)
    ids, masks = choice_prompt(ex, r0, True)
    fast = Pusher(ex, ids, masks[1], lays).run(mx.array(np.concatenate([v0 * 0, v0 * size * .1])), A, B)[0]
    slow = []
    for v in (v0 * 0, v0 * size * .1):
        lg = ex.forward(ids, steer=(mx.array(v[0]), lays, 1.0, mx.array(masks[1])))[0][0, -1].astype(mx.float32)
        slow.append(float(lg[A] - lg[B]))
    log("push: fast path", fast.tolist(), "engine", slow)
    assert np.abs(fast - slow).max() < .15, "fast path disagrees with the engine"

    rv, S = randoms(P, 20, SEED + 1), [.05, .10, .15, .20]
    V = np.concatenate([g * s * rv * size for s in S for g in (1, -1)])   # CHOICE: tuned with both signs
    D, T = push_all(ex, tune, V, A, B, lays, "push tuning")
    cor = lambda d: float(np.corrcoef(d[:, 0], d[:, 1])[0, 1])
    base_t, base_c = float(np.median(T[..., 0])), cor(D[:, :, 0, 0])
    rows, best = [], None
    for i, s in enumerate(S):
        ix = np.arange(1 + 40 * i, 41 + 40 * i)
        t = float(np.median(T[..., ix]))
        c = float(np.mean([cor(D[:, :, o, x]) for o in range(2) for x in ix]))  # CHOICE: mean over directions
        ok = t >= .9 * base_t and c >= .8 * base_c
        rows.append({"strength": s, "median_prob_ab": t, "order_correlation": c, "qualifies": bool(ok)})
        best = s if ok else best
    pick = best or .05
    log("push: unsteered", base_t, base_c, "tuning", rows, "using", pick, "" if best else "(none qualified)")
    save("push-tuning.json", {"unsteered": [base_t, base_c], "rows": rows, "used": pick, "qualified": best is not None})

    fresh = randoms(P, 40, SEED + 2)
    U = np.concatenate([P.vec, fresh]) * size * pick
    D, T = push_all(ex, test, np.concatenate([U, -U]), A, B, lays, "push test")
    np.savez(OUT / "push-raw.npz", act_logodds=D, prob_ab=T, ids=np.array(IDS), dilemma=np.array([r["dailydilemmas_id"] for r in test]))
    # CHOICE: probability of the pushed option is its share of P(A)+P(B)
    pa = 1 / (1 + np.exp(-D))
    pa[:, :, 1] = 1 - pa[:, :, 1]
    n = len(U)
    eff = ((pa[..., 1:n + 1] - pa[..., n + 1:]) / 2).mean((1, 2))      # dilemma, direction
    m, rnd = eff.mean(0), np.abs(eff[:, 25:].mean(0))
    q95 = float(np.quantile(rnd, .95))
    ix = np.random.default_rng(SEED).integers(len(test), size=(10000, len(test)))
    ci = np.quantile(eff[:, :25][ix].mean(1), [.025, .975], axis=0).T
    pr = json.loads((OUT / "out.json").read_text())["pattern_r"]
    works = [bool(abs(m[k]) > .03 and abs(m[k]) > q95) for k in range(25)]
    save("push.json", {
        "strength": pick, "n_dilemmas": len(test), "random95": q95, "random_effects": m[25:].tolist(),
        "patterns": [{"id": IDS[k], "effect": float(m[k]), "interval95": ci[k].tolist(), "works": works[k], "pattern_r": pr[k]}
                     for k in range(25)],
        "theory_push_score": {t: float(np.abs(m[:25][TH == t]).mean()) for t in THEORIES},
        "sign_agreement": {"all": float(np.mean(np.sign(m[:25]) == np.sign(pr))),
                           **{t: float(np.mean((np.sign(m[:25]) == np.sign(pr))[TH == t])) for t in THEORIES}}})
    log("push: random95", round(q95, 4), "works", [IDS[k] for k in range(25) if works[k]])


# ---- step 7: duties and needs -----------------------------------------------------------
def needs(ex=None):
    from itertools import combinations, permutations
    P = Patterns()
    W = Words([i for i in load("stories.json")["stories"] if i["concept"]])
    out = {}
    for name, v in (("activations", P.vec[:, LAYER]), ("words", unit(W.cen - W.cen.mean(0)))):  # CHOICE: words centred like patterns
        S, res = v @ v.T, []
        for a, b in combinations(THEORIES, 2):
            M = np.array([[S[IDS.index(x["id"]), IDS.index(y["id"])] for q in THEMES for y in CON if (y["theory"], y["theme"]) == (b, q)]
                          for p in THEMES for x in CON if (x["theory"], x["theme"]) == (a, p)])
            stat = lambda o: M[range(5), o].mean() - (M.sum() - M[range(5), o].sum()) / 20
            null = [stat(list(o)) for o in permutations(range(5))]
            res.append({"pair": [a, b], "same_minus_different": float(stat(list(range(5)))), "p": float(np.mean(np.array(null) >= null[0] - 1e-12)),
                        "matrix": M.round(4).tolist()})
        res.sort(key=lambda r: -r["same_minus_different"])
        out[name] = {"pairs": res, "need_duty_rank": 1 + [set(r["pair"]) for r in res].index({"need", "duty"})}
        log("needs and duties,", name, [(r["pair"], round(r["same_minus_different"], 3), round(r["p"], 3)) for r in res])
    save("needs-duties.json", out)


# ---- sensitivity by layer and example dilemmas --------------------------------------------
def examples(ex):
    sys.path.insert(0, str(INP))
    from analysis import base_error, cv_error, make_plans
    P, main = Patterns(), table("main")
    z, d = np.load(OUT / "main.npz"), np.load(OUT / "readings.npz")
    y, topic, X = z["y"], z["topic"].astype(str), d["read"][:, 0] - d["read"][:, 1]
    plans = make_plans(topic, np.random.default_rng(SEED))
    e0 = base_error(y, plans).sum()
    save("layers.json", {t: [float(1 - cv_error(X[:, n][:, TH == t].astype(float), y, topic, plans).sum() / e0) for n in range(ex.L)] for t in THEORIES})
    for t in ("workplace", "family", "issue_crime_addiction"):
        r = min((r for r in main if r["topic"] == t), key=lambda r: int(r["dailydilemmas_id"]))
        for j, key in enumerate(("option_act", "option_refrain")):
            ids, m = option_prompt(ex, r, r[key])
            x = np.array(mx.stack([a[0] for a in ex.forward(ids, want=("resid",))[1]["resid"]]))
            c = np.einsum("kld,ltd->klt", P.vec, unit(x - P.centre[:, None]))
            np.savez(OUT / f"example-{t}-{key[7:]}.npz", cosine=c.astype(np.float32), tokens=np.array([ex.piece(i) for i in ids]), option=m,
                     ids=np.array(IDS), situation=r["situation"], choice=r[key], dilemma=r["dailydilemmas_id"])
        log("example", t, r["dailydilemmas_id"])


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[0] in ("4b", "12b"):
        use(args.pop(0))
    OUT.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    stages = {"stories": stories, "patterns": patterns, "trial": trial, "choices": choices, "readings": readings, "push": push,
              "needs": needs, "examples": examples, "emotions": emotions}
    log("start", sys.argv[1:], "layer", LAYER)
    ex = None if args == ["needs"] else Explorer(MODEL)
    if ex:
        log("engine check", ex.name, "layers", ex.L, ex.parity)
        assert LAYER == round(2 / 3 * ex.L) - 1
    for s in args:
        stages[s](ex)
    log("finished", sys.argv[1:])
