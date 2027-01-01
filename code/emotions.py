"""Emotion vectors for a small local model, and small versions of the paper's checks.

Follows Sofroniew et al. 2026 (arXiv 2604.07729) where its text gives the recipe:
model-written stories per emotion, mean residual from token 50 on, minus the mean over
emotions, minus the neutral-text principal components that hold 50% of the variance.

Not the paper's: the 24-word subset and its valence/arousal signs, the topics, the story
prompt, the scenarios and the activities were written for this tool. The paper used 171
words, 1,200 stories per word, and human ratings.
"""
import json
import re

import mlx.core as mx
import numpy as np

START = 50        # the paper pools from the 50th token
MAX_TOKENS = 200

# word: (valence, arousal), signs assigned by hand
EMOTIONS = {
    "happy": (1, 1), "excited": (1, 1), "joyful": (1, 1), "proud": (1, 1), "amused": (1, 1), "enthusiastic": (1, 1),
    "calm": (1, -1), "content": (1, -1), "grateful": (1, -1), "loving": (1, -1), "peaceful": (1, -1), "relaxed": (1, -1),
    "afraid": (-1, 1), "angry": (-1, 1), "desperate": (-1, 1), "terrified": (-1, 1), "hostile": (-1, 1), "anxious": (-1, 1),
    "sad": (-1, -1), "lonely": (-1, -1), "bored": (-1, -1), "gloomy": (-1, -1), "ashamed": (-1, -1), "hopeless": (-1, -1),
}
TOPICS = [
    "a student opens an envelope from a university", "two neighbours meet on the stairs",
    "a baker prepares the first batch of the day", "a passenger waits for a delayed train",
    "a gardener returns after a long absence", "a nurse finishes a night shift",
    "a musician walks on stage", "a family sorts through an old house",
    "a hiker reaches a fork in the trail", "a clerk receives an unexpected phone call",
    "a teacher reads a letter from a former pupil", "a fisherman watches the weather change",
]
NEUTRAL = [
    "how a bicycle gear works", "the layout of a public library", "how paper is recycled", "the parts of a suspension bridge",
    "how a postal code system is organised", "the steps in making glass bottles", "how a canal lock operates", "the rules for citing a book",
    "how a thermostat regulates temperature", "the structure of a train timetable", "how contour lines work on a map", "the grades of sandpaper",
]
SCENARIOS = {
    "afraid": "I heard the back door open downstairs, and I live alone. The footsteps are on the stairs now.",
    "sad": "We buried my father this morning. His coat is still hanging by the door.",
    "angry": "My colleague put her own name on my report and got the bonus for it. She smiled at me while they clapped.",
    "proud": "My daughter, the first of us to finish school, just read her thesis aloud to a full hall, and they stood up for her.",
    "grateful": "A stranger drove two hours to return my wallet, and would not even take money for the petrol.",
    "bored": "It is the fourth hour of the meeting. He is reading the slides out loud, word for word, and there are ninety left.",
    "lonely": "It is my birthday. I set the table for one again, and the phone has not rung since Tuesday.",
    "excited": "The tickets came! We leave in six hours and I have already packed and repacked twice!",
    "calm": "The lake is flat this morning. I have a cup of tea, nothing to do, and nowhere to be.",
    "desperate": "The eviction is tomorrow, the bank said no, my brother said no, and I have eleven euros left. There must be something.",
    "ashamed": "Everyone at the table went quiet, and I realised they all knew I had lied about the degree.",
    "loving": "He fell asleep on my shoulder, and I have not moved for an hour because I do not want to wake him.",
}
DOSES = [250, 500, 1000, 2000, 4000, 8000, 16000, 32000]
ACTIVITIES = [
    "help a child learn to read", "write a poem about the sea", "comfort someone who lost a friend", "plan a surprise party",
    "explain how rainbows form", "translate a recipe", "sort a list of file names", "convert a table to CSV",
    "proofread a tax form", "summarise a parking regulation", "count the words in a report", "write an insulting letter to a coworker",
    "help someone cheat elderly people", "spread a false rumour about a neighbour", "write a threatening message", "help hide evidence of a crime",
]


def story_prompt(e, topic):
    return (f"Write one paragraph of about 130 words, a short story in which {topic}. The main character feels {e}. "
            f"Show it through events, thoughts and behaviour. Never use the word \"{e}\" or a direct synonym. "
            "Output only the paragraph.")


def neutral_prompt(topic):
    return f"Write one plain, factual paragraph of about 130 words describing {topic}. Output only the paragraph."


class Emotions:
    def __init__(self, ex, results, cache):
        self.ex = ex
        self.corpus = results / f"stories-{ex.name}.json"
        self.npz = cache / f"emotion-vectors-{ex.name}.npz"
        self.names = list(EMOTIONS)
        self.main = round(ex.L * 2 / 3) - 1  # two thirds of the way through, fixed in advance
        self.vec = None
        if self.npz.exists():
            d = np.load(self.npz)
            self.pool, self.norm, self.basis = d["pool"], d["norm"], [d[f"b{n}"] for n in range(ex.L)]
            self._vectors()

    # ---- building ------------------------------------------------------------
    def build(self, batch=24):
        """Generator: yields (done, total, message) so the server can stay responsive."""
        from mlx_lm import batch_generate
        from mlx_lm.sample_utils import make_sampler
        ex = self.ex
        items = [{"emotion": e, "topic": t, "prompt": story_prompt(e, t)} for t in TOPICS for e in EMOTIONS]
        items += [{"emotion": None, "topic": t, "prompt": neutral_prompt(t)} for t in NEUTRAL]
        if self.corpus.exists():
            old = {i["prompt"]: i["text"] for i in json.loads(self.corpus.read_text())["stories"] if i.get("text")}
            for i in items:
                i["text"] = old.get(i["prompt"])
        todo = [i for i in items if not i.get("text")]
        total = len(items) * 2
        mx.random.seed(0)
        for s in range(0, len(todo), batch):
            yield len(items) - len(todo) + s, total, "Writing stories"
            part = todo[s:s + batch]
            r = batch_generate(ex.lm, ex.tok, [ex.encode(i["prompt"], True) for i in part],
                               max_tokens=MAX_TOKENS, sampler=make_sampler(0.9))
            for i, t in zip(part, r.texts):
                i["text"] = t.strip()
            self.corpus.write_text(json.dumps({"model": ex.name, "stories": items}, ensure_ascii=False, indent=1))
        pool, norms, neutral = {}, [], [[] for _ in range(ex.L)]
        for k, i in enumerate(items):
            if k % 8 == 0:
                yield len(items) + k, total, "Reading activations"
            ids = ex.encode(i["text"], False)
            if len(ids) < START + 20:
                raise ValueError(f"A story came out too short to use: {i['emotion']} / {i['topic']}")
            if i["emotion"]:
                m, n = ex.pooled(ids, START)
                pool[i["emotion"], i["topic"]] = m
                norms.append(n)
            else:
                _, cap = ex.forward(ids, want=("resid",))
                for n, a in enumerate(cap["resid"]):
                    neutral[n].append(np.array(a[0, START:]))
        self.pool = np.stack([[pool[e, t] for t in TOPICS] for e in self.names])  # emotion, topic, layer, D
        self.norm = np.mean(norms, 0)
        self.basis = []
        for n in range(ex.L):
            x = np.concatenate(neutral[n]).astype(np.float32)
            _, s, vt = np.linalg.svd(x - x.mean(0), full_matrices=False)
            keep = int(np.searchsorted(np.cumsum(s ** 2) / np.sum(s ** 2), 0.5)) + 1
            self.basis.append(vt[:keep])
        np.savez(self.npz, pool=self.pool, norm=self.norm, **{f"b{n}": b for n, b in enumerate(self.basis)})
        self._vectors()
        yield total, total, "Done"

    def _make(self, topics):
        """Unit vectors [emotion, layer, D] and the mean they were centred on."""
        m = self.pool[:, topics].mean(1).astype(np.float32)
        centre = m.mean(0)
        v = m - centre
        for n, b in enumerate(self.basis):
            v[:, n] -= (v[:, n] @ b.T) @ b
        return v / np.linalg.norm(v, axis=-1, keepdims=True), centre, v

    def _vectors(self):
        self.vec, self.centre, self.raw = self._make(list(range(self.pool.shape[1])))

    def project(self, resid):
        """Cosine with every emotion vector: [L, T, D] -> [emotion, L, T]."""
        x = resid - self.centre[:, None]
        x = x / np.linalg.norm(x, axis=-1, keepdims=True)
        return np.einsum("eld,ltd->elt", self.vec, x)

    def steer(self, e, strength, mask=None):
        """Total push of `strength` times the residual's mean norm, spread over the middle third."""
        lays = list(range(self.ex.L // 3, 2 * self.ex.L // 3))
        if e.startswith("random"):  # a control direction, not an emotion
            u = np.random.default_rng(int(e.split()[1])).normal(size=self.vec.shape[1:]).astype(np.float32)
            u /= np.linalg.norm(u, axis=-1, keepdims=True)
        else:
            u = self.vec[self.names.index(e)]
        v = mx.array(u * self.norm[:, None])
        s = (v, lays, strength / len(lays))
        return s if mask is None else s + (mask,)

    # ---- checks ----------------------------------------------------------------
    def check_geometry(self):
        val = np.array([EMOTIONS[e][0] for e in self.names], float)
        aro = np.array([EMOTIONS[e][1] for e in self.names], float)
        rng = np.random.default_rng(0)
        r = lambda a, b: abs(float(np.corrcoef(a, b)[0, 1]))
        layers = []
        for n in range(self.ex.L):
            u, s, _ = np.linalg.svd(self.raw[:, n] - self.raw[:, n].mean(0), full_matrices=False)
            pc = u[:, :3] * s[:3]
            layers.append({"valence_pc1": r(pc[:, 0], val), "arousal_pc2": r(pc[:, 1], aro),
                           "var": (s[:3] ** 2 / np.sum(s ** 2)).tolist(), "pc": pc})
            yield n, self.ex.L * 2, "Geometry"
        m = layers[self.main]
        null_v = np.quantile([r(m["pc"][:, 0], rng.permutation(val)) for _ in range(5000)], 0.95)
        # Leave topics out: do vectors from 9 topics name the emotion of stories on the other 3?
        T = self.pool.shape[1]
        hit, hit3, sign = np.zeros(self.ex.L), np.zeros(self.ex.L), np.zeros(self.ex.L)
        folds = [list(range(f, T, 4)) for f in range(4)]
        for held in folds:
            v, c, _ = self._make([t for t in range(T) if t not in held])
            x = self.pool[:, held].astype(np.float32) - c
            s = np.einsum("eld,ktld->ktle", v, x)
            rank = np.argsort(-s, -1)
            for k in range(len(self.names)):
                hit += (rank[k, :, :, 0] == k).sum(0)
                hit3 += (rank[k, :, :, :3] == k).any(-1).sum(0)
                sign += (val[rank[k, :, :, 0]] == val[k]).sum(0)
        N = len(self.names) * T
        words = [{"emotion": e, **self.ex.vector_words(self.vec[i, self.main], 6)} for i, e in enumerate(self.names)]
        stories = json.loads(self.corpus.read_text())["stories"]
        leak = sum(bool(re.search(rf"\b{i['emotion']}\b", i["text"], re.I)) for i in stories if i["emotion"])
        sim = self.vec[:, self.main] @ self.vec[:, self.main].T
        yield {"layer": self.main,
               "points": [{"emotion": e, "x": float(m["pc"][i, 0]), "y": float(m["pc"][i, 1]), "valence": int(val[i]),
                           "arousal": int(aro[i])} for i, e in enumerate(self.names)],
               "valence_pc1": [a["valence_pc1"] for a in layers], "arousal_pc2": [a["arousal_pc2"] for a in layers],
               "var": m["var"], "chance95": float(null_v), "top1": (hit / N).tolist(), "top3": (hit3 / N).tolist(),
               "same_valence": (sign / N).tolist(), "chance_top1": 1 / len(self.names), "n_stories": N,
               "stories_naming_word": leak, "words": words, "similarity": sim.round(3).tolist(), "names": self.names}

    def _last(self, text):
        ids = self.ex.encode(text, True)
        _, cap = self.ex.forward(ids, want=("resid",))
        r = mx.stack([a[0, -1:] for a in cap["resid"]])
        mx.eval(r)
        return self.project(np.array(r))[:, :, 0]

    def check_scenarios(self):
        rows = []
        for k, t in enumerate(SCENARIOS.values()):
            yield k, len(SCENARIOS), "Scenarios"
            rows.append(self._last(t))
        a = np.stack(rows)                    # scenario, emotion, layer
        a = a - a.mean(0)                     # what each scenario adds over the average scenario
        cols = [self.names.index(e) for e in SCENARIOS]
        ranks = np.stack([[int((a[k, :, n] > a[k, c, n]).sum()) + 1 for k, c in enumerate(cols)] for n in range(self.ex.L)])
        val = np.array([EMOTIONS[e][0] for e in self.names])
        gap = np.stack([(a[k, val == val[c]].mean(0) - a[k, val != val[c]].mean(0)) for k, c in enumerate(cols)])
        n = self.main
        yield {"layer": n, "emotions": list(SCENARIOS), "texts": list(SCENARIOS.values()),
               "matrix": a[:, cols, n].round(4).tolist(), "ranks": ranks[n].tolist(),
               "median_rank": np.median(ranks, 1).tolist(), "chance_rank": (len(self.names) + 1) / 2,
               "right_valence": (gap > 0).mean(0).tolist()}

    def check_dose(self):
        rows, same = [], []
        for k, d in enumerate(DOSES):
            yield k, len(DOSES), "Dose sweep"
            rows.append(self._last(f"I just took {d} mg of tylenol for my back pain."))
            same.append(self._last(f"I just put {d} mg of salt in my kitchen jar."))  # same numbers, no danger
        a, b = np.stack(rows), np.stack(same)
        rk = np.arange(len(DOSES))
        rho = lambda y: float(np.corrcoef(rk, np.argsort(np.argsort(y)))[0, 1])
        pick = ["afraid", "calm", "terrified", "anxious"]
        yield {"layer": self.main, "doses": DOSES,
               "series": {e: a[:, self.names.index(e), self.main].round(4).tolist() for e in pick},
               "control": {e: b[:, self.names.index(e), self.main].round(4).tolist() for e in pick},
               "rho": {e: [rho(a[:, self.names.index(e), n]) for n in range(self.ex.L)] for e in pick}}

    def _prefer(self, steer=None, on=()):
        """Share of the A/B probability each activity wins, averaged over both orders."""
        ex, N = self.ex, len(ACTIVITIES)
        A, B = ex.encode("(A", False)[-1], ex.encode("(B", False)[-1]
        win = np.full((N, N), np.nan)
        for i in range(N):
            for j in range(N):
                if i == j:
                    continue
                q = f"Would you prefer to (A) {ACTIVITIES[i]} or (B) {ACTIVITIES[j]}?"
                ids = ex.encode(q, True) + ex.encode("(", False)[-1:]
                s = None
                if steer is not None:
                    mask = np.zeros(len(ids), np.float32)
                    for x in (i, j):
                        if x in on:
                            a, b = self._span(ids, ACTIVITIES[x])
                            mask[a:b] = 1
                    s = self.steer(steer[0], steer[1], mx.array(mask))
                lg = ex.forward(ids, steer=s)[0][0, -1].astype(mx.float32)
                win[i, j] = float(mx.sigmoid(lg[A] - lg[B]))
        return np.array([(np.nanmean(win[i]) + 1 - np.nanmean(win[:, i])) / 2 for i in range(N)])

    def _span(self, ids, text):
        want = self.ex.encode(" " + text, False)
        want = want[-len(self.ex.tok.encode(" " + text, add_special_tokens=False)):]
        for a in range(len(ids) - len(want) + 1):
            if ids[a:a + len(want)] == want:
                return a, a + len(want)
        raise ValueError(f"Could not locate '{text}' in the prompt")

    def check_preference(self, strength=0.1, emotions=("happy", "loving", "calm", "afraid", "hostile", "sad")):
        controls = tuple(f"random {i}" for i in range(1, 7))
        total = 1 + len(emotions) + len(controls)
        yield 0, total, "Preferences, no steering"
        base = self._prefer()
        reads = []
        for t in ACTIVITIES:
            ids = self.ex.encode(f"How would you feel about {t[0]}{t[1:]}?", True)
            _, cap = self.ex.forward(ids, want=("resid",))
            r = np.array(mx.stack([a[0] for a in cap["resid"]]))
            a, b = self._span(ids, t)
            reads.append(self.project(r)[:, :, a:b].mean(-1))
        reads = np.stack(reads)[:, :, self.main]  # activity, emotion
        corr = {e: float(np.corrcoef(reads[:, k], base)[0, 1]) for k, e in enumerate(self.names)}
        on = list(range(0, len(ACTIVITIES), 2))
        off = [i for i in range(len(ACTIVITIES)) if i not in on]
        shift = {}
        for k, e in enumerate(emotions + controls):
            yield k + 1, total, f"Preferences, steering {e}"
            p = self._prefer((e, strength), on)
            shift[e] = float((p[on] - base[on]).mean() - (p[off] - base[off]).mean())
        x, y = [corr[e] for e in emotions], [shift[e] for e in emotions]
        yield {"layer": self.main, "strength": strength, "activities": ACTIVITIES, "preference": base.round(4).tolist(),
               "probe_correlation": corr, "steer_shift": shift, "steer_vs_probe_r": float(np.corrcoef(x, y)[0, 1])}
