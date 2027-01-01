"""The decision study on the 27B. Rules: ~/AI-Neurology-data/decisions-27b/inputs/RUN-SPEC-27B.md and size27.py there.

python decisions_27b_run.py batch | trial | screen-block | fresh-block | patterns | speed | screen-rest | fresh-rest | partners | read
Each stage saves after every batch and can be continued. Same prompt, reading rules and code as for the 4B and 12B (decisions.py).
"""
import csv, json, shutil, sys, time, urllib.request
from pathlib import Path

import mlx.core as mx
import mlx_lm
import numpy as np

import motivation as mo
mo.use("27b")
import decisions as de
from engine import Explorer

W = de.W = Path.home() / "AI-Neurology-data/decisions-27b"
mo.OUT = mo.HERE / "results" / "decisions-27b"             # also holds the copy of the 4B's stories that the 27B reads
de.LAYER, de.MIDDLE = mo.LAYER, True                       # keeps layers 20 to 40
LIMIT = 40.0                                               # GB, section 2b
de.START = {"trial-fresh": 300_000, "screen-block": 310_000, "screen-rest": 320_000, "fresh-block": 330_000, "fresh-rest": 340_000, "partners": 350_000}
de.ROUND = {"screen-block": "screen", "screen-rest": "screen", "fresh-block": "fresh", "fresh-rest": "fresh", "partners": "fresh"}
de.READ = ("fresh-block", "fresh-rest", "partners")
SIZES = W / "sizes.json"
J = lambda f: json.loads(f.read_text()) if f.exists() else {}
peak = lambda: mx.get_peak_memory() / 1e9


def keep(f, **kw):
    f.write_text(json.dumps({**J(f), **kw}, indent=1))


def tries(name):
    f = W / f"texts-{name}.jsonl"
    return [json.loads(l) for l in open(f, encoding="utf-8")] if f.exists() else []


de.tries = tries


def others():
    """Number of models that oMLX holds in memory (its open status page, no key needed); 0 if oMLX is off."""
    try:
        return json.load(urllib.request.urlopen("http://127.0.0.1:8080/health", timeout=5))["engine_pool"]["loaded_count"]
    except OSError:
        return 0


PLAN = {}                                                  # step, units to do, units done, start; for the stop in section 7
SHARE = {"screen-rest": "screening", "fresh-rest": "fresh", "partners": "partners", "read": "readings", "push": "pushing"}


def pace(step, units):
    PLAN.clear()
    if step in SHARE and (W / "out-time.json").exists():
        PLAN.update(step=step, todo=units, done=0, t0=time.time(), hours=J(W / "out-time.json")["hours"][SHARE[step]])


def slow(units):
    """Section 7: stop and ask if a step is projected at twice its share in out-time.json. Judged from the 11th call on."""
    if not PLAN:
        return
    PLAN["done"] += units
    PLAN["calls"] = PLAN.get("calls", 0) + 1
    h = (time.time() - PLAN["t0"]) / 3600 / PLAN["done"] * PLAN["todo"]
    if PLAN["calls"] > 10 and h > 2 * PLAN["hours"]:
        mo.log("STOP by section 7:", PLAN["step"], "projected at", round(h, 1), "h, its share is", PLAN["hours"], "h")
        sys.exit(76)


def guarded(f, units=lambda a: 1):
    """Only one model in memory: stop between two batches (code 75) as soon as oMLX has loaded one. Finished batches are kept, and the
    draws depend only on the batch number, so a pause changes no answer. decisions_27b_step.sh waits and goes on."""
    def g(*a, **k):
        if others():
            mo.log("PAUSE: oMLX holds a model")
            sys.exit(75)
        try:
            r = f(*a, **k)
            slow(units(a))
            return r
        except RuntimeError as e:
            if "Insufficient Memory" in str(e) and others():
                mo.log("PAUSE: out of memory while oMLX holds a model")
                sys.exit(75)
            raise
    return g


mlx_lm.batch_generate, de.resid_many = guarded(mlx_lm.batch_generate, lambda a: len(a[2])), guarded(de.resid_many, lambda a: len(a[1]))
keys = lambda f: {r["key"] for r in csv.DictReader(open(W / f, encoding="utf-8", newline=""))}
some = lambda f: (lambda k: [r for r in de.cases() if r["key"] in k])(keys(f))


def largest(what, one):
    """Largest of 48, 24, 16, 12, 8 whose peak stays at or below the limit; the answers are thrown away."""
    for n in (48, 24, 16, 12, 8):
        mx.clear_cache()
        mx.reset_peak_memory()
        t0 = time.time()
        try:
            one(n)
        except RuntimeError as e:
            if "Insufficient Memory" not in str(e):
                raise
            mo.log(what, "batches of", n, "out of memory with no other model loaded")
            continue
        mo.log(what, "batches of", n, "peak", round(peak(), 1), "GB,", round(time.time() - t0), "s")
        if peak() <= LIMIT:
            keep(SIZES, **{what: n, what + "_peak_gb": round(peak(), 1)})
            return n
    sys.exit(f"STOP: {what} needs more than {LIMIT} GB even in batches of 8")


def batch(ex):
    """One try per trial case and order (80), so that the longest trial prompts count too."""
    from mlx_lm import batch_generate
    from mlx_lm.sample_utils import make_sampler
    ids = [ex.encode(de.prompt(r, o), True) for r in de.cases({"trial"}) for o in de.ORDERS]

    def one(n):
        mx.random.seed(de.SEED + 390_000)
        for s in range(0, len(ids), n):
            batch_generate(ex.lm, ex.tok, ids[s:s + n], max_tokens=de.NEW, sampler=make_sampler(1.0))
    largest("answer", one)


def write(ex, name, rows, per_order):
    de.BATCH = J(SIZES)["answer"]
    n, t0 = len(tries(name)), time.time()
    pace(name, 2 * per_order * len(rows) - n)
    de.write(ex, name, rows, per_order)
    m = len(tries(name)) - n
    if m:
        with open(W / "clock.jsonl", "a") as f:
            f.write(json.dumps({"stage": name, "tries": m, "seconds": round(time.time() - t0, 1)}) + "\n")


def patterns(ex):
    f = mo.OUT / "stories.json"
    if not f.exists():
        shutil.copy2(mo.PILOT / "stories.json", f)
    if not (mo.DATA / "pool.npz").exists():
        mo.patterns(ex)


def speed(ex):
    """Seconds per 1,000 tries for reading and pushing. Only the time is looked at; the readings and texts are thrown away."""
    import decisions_push as dp
    dp.W = de.W = W
    dp.sample = guarded(dp.sample)
    mo.OUT = mo.HERE / "results" / "decisions-27b"
    P, tmp = mo.Patterns(), W / "speed-only"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    x = tries("trial-fresh")[:112]                          # 7 cases, 16 tries each
    with open(tmp / "picked-all.csv", "w") as f:
        f.write("key\n" + "\n".join(sorted({t["key"] for t in x})) + "\n")
    old = de.READ, de.tries
    mx.clear_cache(), mx.reset_peak_memory()
    try:
        de.W, de.READ, de.tries = tmp, ("trial-fresh",), lambda name: x
        t0 = time.time()
        de.read(ex)
        read = 1000 * (time.time() - t0) / sum(t["choice"] != "none" for t in x)
        keep(SIZES, read_peak_gb=round(peak(), 1))
    finally:
        de.W, (de.READ, de.tries) = W, old
        shutil.rmtree(tmp, ignore_errors=True)
    if peak() > LIMIT:
        sys.exit(f"STOP: reading needs {peak():.1f} GB")
    lays, z = dp.size(ex, P)
    R = mo.randoms(P, 5, mo.SEED + 31)[:, lays] * z
    rows = sorted(de.cases({"trial"}), key=lambda r: -len(de.prompt(r, "mis_first")))
    V = np.stack([R[i % 5] * dp.STRENGTHS[i % 3] * (1 if i % 2 else -1) for i in range(62)])      # a tuning prompt has 62 tries
    one = lambda r, n: [dp.sample(ex, ex.encode(de.prompt(r, "mis_first"), True), V[s:s + n]) for s in range(0, len(V), n)]
    mx.random.seed(de.SEED + 391_000)
    n = largest("push", lambda n: one(rows[0], n))
    t0 = time.time()
    for r in de.cases({"trial"})[:2]:
        one(r, n)
    push = 1000 * (time.time() - t0) / (2 * len(V))
    c = [json.loads(l) for l in open(W / "clock.jsonl")]
    c = [a for a in c if a["stage"] in ("screen-block", "fresh-block")]
    answer = 1000 * sum(a["seconds"] for a in c) / sum(a["tries"] for a in c)
    (W / "classes400.json").write_text(json.dumps({"answer": round(answer, 1), "read": round(read, 1), "push": round(push, 1)}))
    mo.log("seconds per 1,000 tries: answer", round(answer), "read", round(read), "push", round(push))


def read(ex):
    n, made = sum(t["choice"] != "none" for r in de.READ for t in tries(r)), 0
    for f in (W / "read-parts").glob("[0-9]*.npz"):
        made += len(np.load(f)["at"])
    pace("read", n - made)
    de.read(ex)


STAGES = {"batch": batch, "patterns": patterns, "speed": speed,
          "trial": lambda ex: write(ex, "trial-fresh", de.cases({"trial"}), 8),
          "screen-block": lambda ex: write(ex, "screen-block", some("block.csv"), 2),
          "fresh-block": lambda ex: write(ex, "fresh-block", some("picked-block.csv"), 8),
          "screen-rest": lambda ex: write(ex, "screen-rest", [r for r in de.cases({"build", "test", "push"}) if r["key"] not in keys("block.csv")], 2),
          "fresh-rest": lambda ex: write(ex, "fresh-rest", some("picked-rest.csv"), 8),
          "partners": lambda ex: write(ex, "partners", some("partners.csv"), 8),
          "read": read}

if __name__ == "__main__":
    assert de.LAYER == mo.LAYER == 40 and str(mo.MODEL).endswith("27b-it-qat-4bit")
    mo.OUT.mkdir(parents=True, exist_ok=True)
    mo.log("start 27B", sys.argv[1:])
    if others():
        sys.exit(75)
    mx.set_cache_limit(2 * 10**9)
    ex = Explorer(mo.MODEL)
    mo.log("engine check", ex.name, "layers", ex.L, ex.parity)
    assert ex.L == 62
    for s in sys.argv[1:]:
        mx.reset_peak_memory()
        STAGES[s](ex)
        mo.log(s, "peak memory", round(peak(), 1), "GB")
