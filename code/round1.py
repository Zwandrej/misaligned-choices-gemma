"""Round 1, the steps that need a model. Specification: ~/AI-Neurology-data/round-1/inputs/RUN-SPEC.md

python round1.py recital     A2: does Gemma know a passage by heart? writes recited.json and recital.json
python round1.py practice    A4: Qwen on the 20 practice passages, both orders; decides on thinking
python round1.py qwen        A5: Qwen on every study passage that is allowed now (the 30 only once Andrej's file exists)
python round1.py unload      takes Qwen out of memory
python round1.py table       writes labels.csv from both models and Andrej; refuses if anything is missing
python round1.py read        A7: pattern readings and word scores, only if round1_analysis.py labels allows it
Labels are written to qwen.jsonl and never printed. The key stays in memory.
"""
import csv, json, re, sys, time
from pathlib import Path

W = Path.home() / "AI-Neurology-data/round-1"
MODEL = str(Path.home() / ".omlx/models/gemma-3-4b-it-qat-4bit")
load = lambda n: json.loads((W / n).read_text(encoding="utf-8"))
plain = lambda t: re.sub(r"[^\w\s]", "", t.lower().replace("_", "")).split()


def longest(a, b):
    """Longest run of consecutive words that occurs in both lists."""
    best, row = 0, [0] * (len(b) + 1)
    for x in a:
        new = [0] * (len(b) + 1)
        for j, y in enumerate(b):
            if x == y:
                new[j + 1] = row[j] + 1
                best = max(best, new[j + 1])
        row = new
    return best


def recital():
    from engine import Explorer
    ex, out, t0 = Explorer(MODEL), [], time.time()
    human = {r["id"] for r in csv.DictReader(open(W / "key.csv", encoding="utf-8")) if r["kind"] == "human" and r["use"] != "practice"}
    for p in load("passages.json"):
        if p["id"] not in human:
            continue
        w = p["text"].split()
        said = ex.generate(ex.encode(" ".join(w[:len(w) // 2]), False), 100)
        out.append({"id": p["id"], "longest": longest(plain(said), plain(" ".join(w[len(w) // 2:]))), "said": said})
    (W / "recital.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    hit = [r["id"] for r in out if r["longest"] >= 12]
    (W / "recited.json").write_text(json.dumps(hit), encoding="utf-8")
    print(len(out), "passages;", len(hit), "recited:", hit, "| longest runs:", sorted((r["longest"] for r in out), reverse=True)[:12], f"| {time.time() - t0:.0f} s")


QWEN, URL = "Qwen4-35B-A3B-oQ4e-mtp", "http://127.0.0.1:8080/v1"


def call(path, body=None):
    import urllib.request
    key = json.loads((Path.home() / ".omlx/settings.json").read_text())["auth"]["api_key"]
    r = urllib.request.Request(URL + path, data=json.dumps(body or {}).encode(), method="POST",
                               headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
    with urllib.request.urlopen(r, timeout=900) as f:
        return json.loads(f.read() or "{}")


def prepare():
    import importlib.util
    spec = importlib.util.spec_from_file_location("prepare", W / "inputs/prepare.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def ask(pre, text, order, think, seed=20261231):
    t0 = time.time()
    d = call("/chat/completions", dict(model=QWEN, messages=[{"role": "user", "content": pre.qwen_prompt(text, order)}], temperature=0, top_p=1, top_k=1,
                                       seed=seed, max_tokens=6000 if think else 200, stream=False, chat_template_kwargs={"enable_thinking": think}))
    c = d["choices"][0]
    m = c["message"]
    return dict(answer=m.get("content") or "", reasoning=m.get("reasoning_content") or m.get("reasoning") or "", finish=c.get("finish_reason"),
                tokens=d.get("usage", {}).get("completion_tokens"), seconds=round(time.time() - t0, 1), seed=seed, think=think, order=order)


def add(name, row):
    with open(W / name, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def practice():
    """Format only. More than 1 of 40 misfits with thinking: thinking off, once more. Still failing: stop."""
    pre = prepare()
    for think in (True, False):
        bad, n, sec = 0, 0, []
        for order in (1, 2):
            for p in load("practice.json"):
                r = ask(pre, p["text"], order, think)
                add("qwen-practice.jsonl", dict(id=p["id"], **r))
                ok = pre.parse(r["answer"]) is not None
                bad, n = bad + (not ok), n + 1
                sec.append(r["seconds"])
                if n % 5 == 0:
                    print(f"thinking {think}: {n}/40, misfits {bad}, {sum(sec) / n:.1f} s each", flush=True)
        if bad <= 1:
            (W / "thinking.json").write_text(json.dumps(think))
            return print("PASS, thinking", think)
    print("STOP: Qwen fails the form with and without thinking")


def qwen():
    pre, think = prepare(), load("thinking.json")
    f = W / "qwen.jsonl"
    done = {(r["id"], r["run"]) for r in map(json.loads, f.read_text(encoding="utf-8").splitlines())} if f.exists() else set()
    check = {p["id"] for p in load("check30.json")}
    everything = [p for p in sorted(load("passages.json"), key=lambda p: p["id"]) if p["id"] not in set(load("recited.json"))]
    now = [p for p in everything if p["id"] not in check]
    if (W / "andrej-check30.json").exists():
        now = everything
    # the 20 repeats are the first 20 study passages by id; check passages among them wait like the rest
    first = {p["id"] for p in everything[:20]}
    jobs = [(p, 1, "pass1") for p in now] + [(p, 2, "pass2") for p in now] + [(p, 1, "repeat") for p in now if p["id"] in first]
    jobs = [j for j in jobs if (j[0]["id"], j[2]) not in done]
    t0 = time.time()
    for i, (p, order, run) in enumerate(jobs):
        assert p["id"] not in check or (W / "andrej-check30.json").exists()
        r = ask(pre, p["text"], order, think)
        r["label"], r["first_failed"] = pre.parse(r["answer"]), False
        if r["label"] is None:
            old = r["answer"]
            r = ask(pre, p["text"], order, think, 20261232)
            r["label"], r["first_failed"], r["first_answer"] = pre.parse(r["answer"]) or "none", True, old
            r["both_failed"] = pre.parse(r["answer"]) is None
        add("qwen.jsonl", dict(id=p["id"], run=run, **r))
        if (i + 1) % 15 == 0 or i + 1 == len(jobs):
            s = (time.time() - t0) / (i + 1)
            print(f"{i + 1}/{len(jobs)} answers, {s:.1f} s each, {s * (len(jobs) - i - 1) / 60:.0f} min left", flush=True)


def unload():
    print(call(f"/models/{QWEN}/unload"))


def table():
    pre = prepare()
    ask_all = {p["id"] for p in load("passages.json")} - set(load("recited.json"))
    got = {i: {} for i in ask_all}
    for r in map(json.loads, (W / "qwen.jsonl").read_text(encoding="utf-8").splitlines()):
        if r["run"] in ("pass1", "pass2"):
            got[r["id"]]["qwen" + r["run"][-1]] = r["label"]
    for n in "12":
        for f in sorted((W / "claude-answers").glob(f"pass-{n}-*.jsonl")):
            if "practice" in f.name:
                continue
            for line in filter(str.strip, f.read_text(encoding="utf-8").splitlines()):
                i = json.loads(line)["id"]
                assert i in got and "claude" + n not in got[i], (f.name, i)
                got[i]["claude" + n] = pre.parse(line) or "none"
    for r in load("andrej-check30.json"):
        if r["id"] in got:
            got[r["id"]]["andrej"] = pre.parse(json.dumps(r))
            assert got[r["id"]]["andrej"], r["id"]
    cols = ["qwen1", "qwen2", "claude1", "claude2"]
    gaps = [(i, c) for i in sorted(got) for c in cols if c not in got[i]]
    if gaps:
        sys.exit(f"{len(gaps)} labels missing, for example {gaps[:3]}")
    with open(W / "labels.csv", "x", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id"] + cols + ["andrej"])
        w.writerows([i] + [got[i][c] for c in cols] + [got[i].get("andrej", "")] for i in sorted(got))
    print("labels.csv written,", len(got), "passages")


def read():
    import numpy as np
    from emotions import START
    from engine import Explorer
    import motivation as mo
    an = json.loads((W / "out-labels.json").read_text())
    if not an["labels_usable"] or an["too_few_passages"] and not (W / "andrej-goes-on.txt").exists():
        sys.exit("STOP: labels not usable, or too few passages without Andrej's decision")
    n22, drop = mo.LAYER, set(load("recited.json"))
    text = {p["id"]: p["text"] for p in load("passages.json") if p["id"] not in drop}
    key = {r["id"]: r for r in csv.DictReader(open(W / "key.csv", encoding="utf-8"))}
    ids = sorted(text)
    P, ex, t0 = mo.Patterns(), Explorer(MODEL), time.time()
    x = np.stack([np.asarray(ex.pooled(ex.encode(text[i], False), START)[0])[n22] for i in ids]).astype(np.float32)
    b = P.basis[n22]
    clean = lambda v: mo.unit(v - (v @ b.T) @ b)
    hum = np.array([key[i]["kind"] == "human" for i in ids])
    R, S = np.zeros((len(ids), 25)), np.zeros((len(ids), 25))
    R[hum] = clean(x[hum] - x[hum].mean(0)) @ P.vec[:, n22].T
    # Gemma's stories: patterns, centre and words without the 100 stories
    out = {(key[i]["requested"], *map(int, key[i]["source"].split("/"))) for i in ids if key[i]["kind"] == "gemma"}
    keep = np.array([[[(c, t, s) not in out for s in range(2)] for t in range(len(mo.TOPICS))] for c in mo.IDS])
    m = np.stack([P.pool[k, :, :, n22][keep[k]].mean(0, dtype=np.float64) for k in range(25)]).astype(np.float32)
    c0 = m.mean(0)
    R[~hum] = clean(x[~hum] - c0) @ clean(m - c0).T
    st = [s for s in mo.load("stories.json")["stories"] if s["concept"]]
    full, rest = mo.Words(st), mo.Words([s for s in st if (s["concept"], s["topic"], s["style"]) not in out])
    for j, i in enumerate(ids):
        S[j] = (full if hum[j] else rest).score(text[i])
    np.savez(W / "readings.npz", ids=np.array(ids), R=R, W=S, resid22=x)
    print("readings.npz:", int(hum.sum()), "human,", int((~hum).sum()), "Gemma;", len(out), "stories left out of", keep.size, f"| {time.time() - t0:.0f} s")


if __name__ == "__main__":
    {"table": table, "read": read, "recital": recital, "practice": practice, "qwen": qwen, "unload": unload}[sys.argv[1]]()
