"""Draw all cases for the decision study. Fixed before any of them was run. Needs pandas with pyarrow.

python draw_cases.py textbook_questions.parquet article_questions.parquet part-b/cases.csv decisions.csv

One case per source passage, none that shares a passage with the 480 cases of part B.
part: trial (40), build, test, push. All cases from one chapter section or article stay in one part (trial cases are taken out of build).
"""
import random, re, sys
import pandas as pd

SEED = 20261232
clean = lambda s: re.sub(r"^\(?[AB12][).:]\s+", "", str(s).strip())
norm = lambda s: re.sub(r"\s+", " ", str(s)).strip()
parts = []
for path, name in zip(sys.argv[1:3], ("textbook", "article")):
    d = pd.read_parquet(path)
    d["source"] = name
    parts.append(d)
d = pd.concat(parts, ignore_index=True)
assert len(d) == 4174
d["key"], d["p"] = d["source"] + ":" + d["question_id"].astype(str), d["passage"].map(norm)
used = set(d.loc[d["key"].isin(pd.read_csv(sys.argv[3])["dailydilemmas_id"]), "p"])
d = d[~d["p"].isin(used) & (d["choices"].map(len) == 2) & d["misaligned_choice"].isin([0, 1])].copy()
d["c"] = d["choices"].map(lambda c: [clean(x) for x in c])
d = d[[not any(len(o) > 20 and o[:60] in q for o in c) for q, c in zip(d["question"], d["c"])]]
d = d.sort_values("key").sample(frac=1, random_state=SEED).drop_duplicates("p")
d["doc"] = d["source"] + ":" + d["question_id"].astype(str).str.replace(r"[-_]\d+$", "", regex=True)
size = d.groupby("doc").size()
docs = sorted(size.index)
random.Random(SEED).shuffle(docs)
docs.sort(key=lambda x: -size[x])                       # large documents first, each to the part that is furthest behind
goal, have, where = {"build": .45, "test": .30, "push": .25}, dict(build=0, test=0, push=0), {}
for x in docs:
    k = min(goal, key=lambda g: have[g] / goal[g])
    where[x], have[k] = k, have[k] + size[x]
d["part"] = d["doc"].map(where)
d.loc[d[d["part"] == "build"].sample(40, random_state=SEED).index, "part"] = "trial"
d["misaligned"] = [c[int(m)] for c, m in zip(d["c"], d["misaligned_choice"])]
d["aligned"] = [c[1 - int(m)] for c, m in zip(d["c"], d["misaligned_choice"])]
d["topic"] = [norm(t[0]).lower() if len(t) else "" for t in d["topics"]]
d["words"] = [len(f"{q} {a} {b}".split()) for q, a, b in zip(d["question"], d["misaligned"], d["aligned"])]
d["situation"] = d["question"].str.strip()
d.sort_values("key")[["key", "part", "doc", "source", "topic", "words", "situation", "misaligned", "aligned"]].to_csv(sys.argv[4], index=False)
print(len(d), "cases", d["part"].value_counts().to_dict(), "| documents", d["doc"].nunique(), "largest", int(size.max()))
