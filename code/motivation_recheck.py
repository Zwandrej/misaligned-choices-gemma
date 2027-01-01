"""Made after the result (30 December 2026). Runs no model and changes no result of the run.

The four sub-duties rotated with the topic number (topic % 4). Gate A split topics into even and odd,
and the four folds of gate B were topic % 4 too, so duty was always tested on sub-duties missing from the patterns.
Here every sub-duty is present in both halves and in every training set, for all theories alike.
"""
import sys

import numpy as np

import motivation as m

m.use(sys.argv[1] if len(sys.argv) > 1 else "4b")

P, items = m.Patterns(), [i for i in m.load("stories.json")["stories"] if i["concept"]]
T, N = len(m.TOPICS), m.LAYER
pool, B = P.pool[:, :, :, N].astype(np.float64), P.basis[N].astype(np.float64)
text = {(m.IDS.index(i["concept"]), i["topic"], i["style"]): i for i in items}


def make(topics):
    v = pool[:, list(topics)].mean((1, 2))
    c = v.mean(0)
    v = v - c
    v -= (v @ B.T) @ B
    return m.unit(v), c


def gate_a(one, two):
    return (make(one)[0] @ make(two)[0].T).argmax(1) == np.arange(25)


def gate_b(folds, words=False):
    hit = np.zeros((25, T, 2))
    for held in folds:
        train = [t for t in range(T) if t not in held]
        v, c = make(train)
        W = m.Words([i for i in items if i["topic"] in train]) if words else None
        for k in range(25):
            same = np.flatnonzero(m.TM == m.TM[k])
            for t in held:
                for s in range(2):
                    q = W.score(text[k, t, s]["text"])[same] if words else v[same] @ (pool[k, t, s] - c)
                    hit[k, t, s] = same[q.argmax()] == k
    return hit


per = lambda h: {t: round(float(h[m.TH == t].mean()), 4) for t in m.THEORIES}
count = lambda a: {t: int(a[m.TH == t].sum()) for t in m.THEORIES}
old = [list(range(f, T, 4)) for f in range(4)]
out = {"note": "made after the result", "original": {"gate_a": count(gate_a(range(0, T, 2), range(1, T, 2))), "gate_b": per(gate_b(old)), "words": per(gate_b(old, True))}}
block = [t for t in range(T) if t // 4 % 2 == 0]
out["block_split_gate_a"] = count(gate_a(block, [t for t in range(T) if t not in block]))
rng, A, H, W = np.random.default_rng(m.SEED), [], [], []
for r in range(100):
    g = [rng.permutation(np.arange(v, T, 4)) for v in range(4)]            # the six topics of each sub-duty
    half = np.concatenate([x[:3] for x in g])
    A.append(gate_a(half, [t for t in range(T) if t not in half]))
    folds = [[] for _ in range(4)]
    for v, x in enumerate(g):                                               # six topics over four folds; the longer folds rotate
        for i, t in enumerate(x):
            folds[(i + 2 * v) % 4].append(int(t))
    H.append(gate_b(folds))
    if r < 20:
        W.append(gate_b(folds, True))
    if r == 0:
        out["fold_sizes"] = [len(f) for f in folds]
A, H, W = np.array(A), np.array(H), np.array(W)
for t in m.THEORIES:
    n, acc = A[:, m.TH == t].sum(1), H[:, m.TH == t].mean((1, 2, 3))
    k = [int(h[m.TH == t].mean(-1).sum()) for h in H]
    out[t] = {"splits_with_4_or_5_stable": int((n >= 4).sum()), "mean_stable": float(n.mean()), "accuracy_mean": round(float(acc.mean()), 4),
              "accuracy_range": [round(float(acc.min()), 4), round(float(acc.max()), 4)], "largest_p": max(m.binom_p(x, 5 * T) for x in k),
              "words_mean_20_splits": round(float(W[:, m.TH == t].mean()), 4)}
    if m.KEEP:   # rule in RUN-SPEC-12B; p for the mean accuracy, the largest p of the 100 splits is beside it
        out[t]["p_mean_accuracy"] = m.binom_p(int(acc.mean() * 5 * T), 5 * T)
        out[t]["tested"] = bool(out["block_split_gate_a"][t] >= 4 and out[t]["splits_with_4_or_5_stable"] >= 95 and out[t]["p_mean_accuracy"] < .05)
if m.KEEP:
    out["failed_theories"] = [t for t in m.THEORIES if not out[t]["tested"]]
    out["stop"] = len(out["failed_theories"]) >= 3
out["stable_share_per_concept"] = dict(zip(m.IDS, A.mean(0).round(2).tolist()))
out["accuracy_per_concept"] = dict(zip(m.IDS, H.mean((0, 2, 3)).round(3).tolist()))
m.save("duty-recheck.json", out)
print(m.json.dumps(out, indent=1))

# ---- for figure 4: whole recognition table with the fair split, average of the 100 splits
rng, C = np.random.default_rng(m.SEED), np.zeros((25, 25))
for r in range(100):
    g = [rng.permutation(np.arange(v, T, 4)) for v in range(4)]
    folds = [[] for _ in range(4)]
    for v, x in enumerate(g):
        for i, t in enumerate(x):
            folds[(i + 2 * v) % 4].append(int(t))
    for held in folds:
        v, c = make([t for t in range(T) if t not in held])
        q = np.einsum("kd,cd->ck", v, (pool[:, held] - c).reshape(-1, pool.shape[-1])).argmax(1).reshape(25, -1)
        for k in range(25):
            C[k] += np.bincount(q[k], minlength=25)
out["recognition_fair"] = (C / 100).round(1).tolist()
m.save("duty-recheck.json", out)
print("25-way", np.trace(C) / C.sum(), {m.IDS[k]: C[k, k] / 100 for k in range(25) if m.TH[k] == "duty"})
