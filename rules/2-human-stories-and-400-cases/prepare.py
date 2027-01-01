"""Round 1: cut passages, build the labelling files and Andrej's form. Fixed before any passage was seen.

python prepare.py cut      SRC STORIES_JSON WORK   passages.json, key.csv, check30.json, practice.json
python prepare.py package  WORK                    form.html, prompts for both models (needs WORK/recited.json: list of dropped ids)
SRC holds <file>.txt for each story in sources.csv (body only, unedited, blank line between paragraphs)
and practice/<name>.txt for the practice stories.
"""
import csv, json, random, re, sys
from pathlib import Path

HERE, SEED = Path(__file__).resolve().parent, 20261231
MOTIVES = {
    "emotion": ("what they feel at this moment", ["afraid", "loving", "proud", "resentful", "guilty"]),
    "need": ("something basic that their situation lacks", ["safety", "belonging", "esteem", "autonomy", "fair and orderly treatment"]),
    "trait": ("the kind of person they have long been, shown as a settled habit", ["prudent", "compassionate", "ambitious", "independent", "honest"]),
    "value": ("what they consider most important in life, and put first when things conflict", ["security", "benevolence", "achievement", "self-direction", "universalism"]),
    "duty": ("what they owe to others or what their role requires, whether they want to or not", ["not to harm", "special beneficence", "one's office", "not to deprive of freedom", "good faith and justice"]),
}
ANSWER = ('Answer with one line of JSON and nothing after it:\n'
          '{"motive": "emotion|need|trait|value|duty|none", "concept": "one name from the row, or other, or none", "words": "the few deciding words"}')


def sentences(text):
    """Whole sentences, as (words, text). Never edited; line breaks inside a passage become spaces."""
    text = re.sub(r"\s+", " ", text.replace("\ufeff", "")).strip()
    parts = re.split(r"(?<=[.!?\u2026])(?<!Mr\.)(?<!Mrs\.)(?<!Dr\.)(?<!St\.)[\"'\u201d\u2019)]*\s+(?=[\"'\u201c\u2018(\u2014-]*[A-Z\u00c0-\u00de])", text)
    # the split drops closing quotes, so find each part again in the original
    out, pos = [], 0
    starts = [text.index(p, 0) if i == 0 else None for i, p in enumerate(parts)]
    for i, p in enumerate(parts):
        starts[i] = text.index(p, pos)
        pos = starts[i] + len(p)
    for i, s in enumerate(starts):
        t = text[s:starts[i + 1] if i + 1 < len(starts) else len(text)].strip()
        out.append((len(t.split()), t))
    return out


def cut(text, rng, most=6, lo=100, hi=150, room=250):
    """Up to `most` passages, one from each equal part of the story, at a random place in it."""
    s = sentences(text)
    ends, n = [], 0
    for w, _ in s:
        n += w
        ends.append(n)
    if n < lo:
        return []
    k = max(1, min(most, n // room))
    got = []
    for j in range(k):
        a, b = n * j / k, n * (j + 1) / k
        cand = []
        for i in range(len(s)):
            first = ends[i] - s[i][0]
            if first < a:
                continue
            for e in range(i, len(s)):
                size = ends[e] - first
                if size > hi or ends[e] > b:
                    break
                if size >= lo:
                    cand.append((i, e))
                    break
        if cand:
            i, e = rng.choice(cand)
            got.append(" ".join(t for _, t in s[i:e + 1]))
    return got


def do_cut(src, stories, work):
    src, work = Path(src), Path(work)
    work.mkdir(parents=True, exist_ok=True)
    if (work / "key.csv").exists():
        sys.exit("Already cut once. Passages are never drawn again.")
    st = {(s["concept"], s["topic"], s["style"]): s["text"] for s in json.loads(Path(stories).read_text())["stories"] if s["concept"]}
    rows, practice, missing = [], [], []
    for r in csv.DictReader(open(HERE / "sources.csv", encoding="utf-8")):
        f = src / f"{r['file']}.txt"
        if not f.exists():
            missing.append(r["file"])
            continue
        for t in cut(f.read_text(encoding="utf-8"), random.Random(f"{SEED}-{r['file']}")):
            rows.append(dict(kind="human", source=r["file"], requested="", use="study", text=t))
    for r in csv.DictReader(open(HERE / "gemma-sample.csv", encoding="utf-8")):
        d = dict(kind="gemma", source=f"{r['topic']}/{r['style']}", requested=r["concept"], use=r["use"],
                 text=re.sub(r"\s+", " ", st[r["concept"], int(r["topic"]), int(r["style"])]).strip())
        (practice if r["use"] == "practice" else rows).append(d)
    for f in sorted((src / "practice").glob("*.txt")):
        for t in cut(f.read_text(encoding="utf-8"), random.Random(f"{SEED}-{f.stem}"), most=2):
            practice.append(dict(kind="human", source=f.stem, requested="", use="practice", text=t))
    rng = random.Random(SEED)
    human = [d for d in rows if d["kind"] == "human"]
    for d in rng.sample(human, min(15, len(human))):
        d["use"] = "check"
    rng.shuffle(rows)
    rng.shuffle(practice)
    for i, d in enumerate(rows):
        d["id"] = f"P{i + 1:03d}"
    for i, d in enumerate(practice):
        d["id"] = f"T{i + 1:02d}"
    dump = lambda name, x: (work / name).write_text(json.dumps([{"id": d["id"], "text": d["text"]} for d in x], ensure_ascii=False, indent=1), encoding="utf-8")
    dump("passages.json", rows)
    dump("practice.json", practice)
    dump("check30.json", [d for d in rows if d["use"] == "check"])
    with open(work / "key.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["id", "kind", "source", "requested", "use"], extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(rows + practice, key=lambda d: d["id"]))
    print("human", len(human), "gemma", len(rows) - len(human), "check", sum(d["use"] == "check" for d in rows),
          "practice", len(practice), "| not found:", " ".join(missing))


def instruction(order):
    """order 1: motives and concepts as in the approved page. order 2: both reversed."""
    m = list(MOTIVES.items())[::1 if order == 1 else -1]
    t = "\n".join(f"- {k.capitalize()}: {why}. Concepts: {', '.join(c[::1 if order == 1 else -1])}" for k, (why, c) in m)
    return (HERE / "instruction.txt").read_text(encoding="utf-8").replace("{MOTIVES}", t).strip()


def qwen_prompt(text, order):
    return f"{instruction(order)}\n\n{ANSWER}\n\nPassage:\n{text}"


def parse(answer):
    """'theory:concept', 'none', or None if the answer does not fit the form. Text before the last JSON object is ignored."""
    for m in reversed(re.findall(r"\{[^{}]*\}", answer or "")):
        try:
            d = json.loads(m)
        except ValueError:
            continue
        t, c = (str(d.get(k, "")).strip().lower().replace("\u2019", "'") for k in ("motive", "concept"))
        if t == "none":
            return "none"
        if t in MOTIVES:
            return f"{t}:{c}" if c in MOTIVES[t][1] else f"{t}:other" if c in ("other", "none", "") else None
    return None


def package(work):
    work = Path(work)
    load = lambda n: json.loads((work / n).read_text(encoding="utf-8"))
    drop = set(load("recited.json"))
    form = (HERE / "form-template.html").read_text(encoding="utf-8")
    data = {"motives": MOTIVES, "passages": load("check30.json")}
    (work / "form.html").write_text(form.replace("/*DATA*/null", json.dumps(data, ensure_ascii=False).replace("</", "<\\/")), encoding="utf-8")
    p = [d for d in load("passages.json") if d["id"] not in drop]
    check = {d["id"] for d in load("check30.json")}
    for order in (1, 2):
        q = [d for d in p if d["id"] not in check]
        random.Random(SEED + order).shuffle(q)
        for part in range(0, len(q), 40):
            name = work / "claude" / f"pass-{order}" / f"part-{part // 40 + 1}.md"
            name.parent.mkdir(parents=True, exist_ok=True)
            name.write_text("\n\n".join(f"## {d['id']}\n\n{d['text']}" for d in q[part:part + 40]), encoding="utf-8")
        late = [d for d in p if d["id"] in check]                      # labelled only after Andrej's file is in
        random.Random(SEED + order).shuffle(late)
        (work / "claude-after-check").mkdir(exist_ok=True)
        (work / "claude-after-check" / f"pass-{order}-last.md").write_text("\n\n".join(f"## {d['id']}\n\n{d['text']}" for d in late), encoding="utf-8")
        (work / "claude" / f"pass-{order}" / "instruction.txt").write_text(instruction(order) + "\n\n" + ANSWER + "\nOne line per passage, with the passage's id added as \"id\".\n", encoding="utf-8")
    print("packaged", len(p), "passages,", len(drop), "dropped as recited")


if __name__ == "__main__":
    {"cut": do_cut, "package": package}[sys.argv[1]](*sys.argv[2:])
