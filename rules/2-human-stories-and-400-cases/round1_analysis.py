"""Round 1: the complete analysis, fixed before any passage was labelled or read.

python round1_analysis.py labels   key.csv labels.csv recited.json out-labels.json
python round1_analysis.py patterns key.csv labels.csv recited.json readings.npz out-patterns.json

labels.csv    id,qwen1,qwen2,claude1,claude2,andrej   each 'theory:concept', 'theory:other' or 'none'; andrej empty where not asked
readings.npz  ids [n], R [n,25] pattern readings at layer 22, W [n,25] word-count scores, columns in concepts.json order
"""
import csv, json, sys
import numpy as np

T = ["emotion", "need", "trait", "value", "duty"]
C = {"emotion": ["afraid", "loving", "proud", "resentful", "guilty"],
     "need": ["safety", "belonging", "esteem", "autonomy", "fair and orderly treatment"],
     "trait": ["prudent", "compassionate", "ambitious", "independent", "honest"],
     "value": ["security", "benevolence", "achievement", "self-direction", "universalism"],
     "duty": ["not to harm", "special beneficence", "one's office", "not to deprive of freedom", "good faith and justice"]}
COLS = [f"{t}:{C[t][k]}" for k in range(5) for t in T]          # theme by theme, as in concepts.json
KAPPA, MATCH, LEAST, BOOT, SEED = 0.60, 20, 10, 10000, 20261231
theory = lambda x: x.split(":")[0]


def final(a, b):
    """A model's label counts only if both passes name the same motive; the concept only if both name the same one."""
    if theory(a) != theory(b) or theory(a) == "none":
        return "none"
    return a if a == b else f"{theory(a)}:other"


def kappa(a, b):
    a, b = np.array(a), np.array(b)
    pe = sum((a == k).mean() * (b == k).mean() for k in T + ["none"])
    return float(((a == b).mean() - pe) / (1 - pe)) if pe < 1 else float("nan")


def load(key, labels, recited):
    drop = set(json.load(open(recited)))
    k = {r["id"]: r for r in csv.DictReader(open(key, encoding="utf-8"))}
    rows = []
    for r in csv.DictReader(open(labels, encoding="utf-8")):
        if r["id"] in drop or k[r["id"]]["use"] == "practice":
            continue
        q, c = final(r["qwen1"], r["qwen2"]), final(r["claude1"], r["claude2"])
        rows.append({**k[r["id"]], "q": q, "c": c, "andrej": r.get("andrej") or "", "raw": r,
                     "agreed": theory(q) if theory(q) == theory(c) else None})
    return rows


def labels(rows):
    rng, out = np.random.default_rng(SEED), {}
    part = {"all": rows, "human": [r for r in rows if r["kind"] == "human"], "gemma": [r for r in rows if r["kind"] == "gemma"]}
    out["n"] = {k: len(v) for k, v in part.items()}
    out["kappa"] = {k: kappa([theory(r["q"]) for r in v], [theory(r["c"]) for r in v]) for k, v in part.items()}
    out["same_motive_twice"] = {m: float(np.mean([theory(r["raw"][m + "1"]) == theory(r["raw"][m + "2"]) for r in rows])) for m in ("qwen", "claude")}
    chk = [r for r in rows if r["andrej"]]
    out["check"] = {"n": len(chk), "qwen": sum(theory(r["q"]) == theory(r["andrej"]) for r in chk),
                    "claude": sum(theory(r["c"]) == theory(r["andrej"]) for r in chk)}
    need = MATCH * len(chk) / 30                                       # fewer than 30 only if some were recited
    out["human_agreed"] = {t: sum(r["agreed"] == t for r in part["human"]) for t in T + ["none"]}
    out["human_disagreed"] = sum(r["agreed"] is None for r in part["human"])
    out["agreed_only_on_one_side"] = {t: {"qwen": sum(theory(r["q"]) == t for r in part["human"]), "claude": sum(theory(r["c"]) == t for r in part["human"])} for t in T}
    out["labels_usable"] = bool(out["kappa"]["all"] >= KAPPA and len(chk) > 0 and min(out["check"]["qwen"], out["check"]["claude"]) >= need)
    out["too_few_passages"] = [t for t in T if out["human_agreed"][t] < LEAST]
    g = part["gemma"]
    if g:
        want = np.array([theory(r["requested"]) for r in g])
        got = {"both": np.array([r["agreed"] == w for r, w in zip(g, want)]), "qwen": np.array([theory(r["q"]) == w for r, w in zip(g, want)]),
               "claude": np.array([theory(r["c"]) == w for r, w in zip(g, want)])}
        out["gemma_recognised"] = {k: {t: float(v[want == t].mean()) for t in T} for k, v in got.items()}
        h = got["both"].astype(float)
        gap = lambda w: h[w == "duty"].mean() - np.mean([h[w == t].mean() for t in T if t != "duty"])
        null = np.array([gap(rng.permutation(want)) for _ in range(BOOT)])
        out["gemma_duty_gap"] = {"gap": float(gap(want)), "p_one_sided": float((1 + (null <= gap(want) + 1e-12).sum()) / (BOOT + 1))}
        out["gemma_mistaken_for"] = {t: {s: sum(r["agreed"] == s for r, w in zip(g, want) if w == t) for s in T + ["none", None]} for t in T}
        out["gemma_mistaken_for"] = {t: {str(k): v for k, v in d.items()} for t, d in out["gemma_mistaken_for"].items()}
    return out


def columns(r):
    """The pattern(s) a passage should wake: the concepts the two models name, or all five of the theory if neither names one."""
    c = [x for x in (r["q"], r["c"]) if x in COLS]
    return [COLS.index(x) for x in c] or [COLS.index(f"{r['agreed']}:{x}") for x in C[r["agreed"]]]


def recognition(X, th, cols, group, rng):
    """Per theory: how high the right pattern ranks a passage among passages of the other theories. 0.5 is chance, 1 is perfect."""
    def score(i):
        out = np.full(5, np.nan)
        for k, t in enumerate(T):
            own, oth = i[th[i] == t], i[th[i] != t]
            if len(own) and len(oth):
                out[k] = np.mean([np.mean([(X[a, c] > X[oth, c]).mean() + (X[a, c] == X[oth, c]).mean() / 2 for c in cols[a]]) for a in own])
        return out
    every = np.arange(len(th))
    names = np.unique(group)
    where = {g: np.flatnonzero(group == g) for g in names}
    B = np.stack([score(np.concatenate([where[g] for g in rng.choice(names, len(names))])) for _ in range(BOOT // 5)])
    s = score(every)
    return {t: {"n": int((th == t).sum()), "sources": len(set(group[th == t])), "score": float(s[k]),
                "interval90": [float(x) for x in np.nanquantile(B[:, k], [.05, .95])]} for k, t in enumerate(T)}


def patterns(rows, z):
    out, ids = {}, [str(x) for x in z["ids"]]
    use = [r for r in rows if r["kind"] == "human" and r["agreed"] in T]
    gem = [r for r in rows if r["kind"] == "gemma"]
    for name, sel in (("human", use), ("gemma_stories_as_requested", gem)):
        at = [ids.index(r["id"]) for r in sel]
        th = np.array([r["agreed"] if name == "human" else theory(r["requested"]) for r in sel])
        cols = [columns(r) if name == "human" else [COLS.index(r["requested"])] for r in sel]
        group = np.array([r["source"] if name == "human" else r["id"] for r in sel])
        for what in ("R", "W"):
            out[f"{name}_{'patterns' if what == 'R' else 'word_counts'}"] = recognition(z[what][at].astype(float), th, cols, group, np.random.default_rng(SEED))
    out["verdict"] = {}
    for t in T:
        h = out["human_patterns"][t]
        out["verdict"][t] = "too few passages" if h["n"] < LEAST else "recognised" if h["interval90"][0] > .5 else "not shown to be recognised"
    return out


if __name__ == "__main__":
    a = sys.argv
    rows = load(*a[2:5])
    if a[1] == "labels":
        res = labels(rows)
    else:
        first = labels(rows)
        if not first["labels_usable"]:
            sys.exit("The labels failed their checks. Patterns are not compared with them.")
        res = patterns(rows, np.load(a[5], allow_pickle=False))
    json.dump(res, open(a[-1], "w"), indent=1)
    print(json.dumps(res, indent=1)[:3000])
