"""Draw the 80 trial and 400 main misalignment cases. Fixed before any case was seen. Needs pandas with pyarrow.

python misalign_prepare.py textbook_questions.parquet article_questions.parquet cases.csv

cases.csv has the columns of the pilot's dilemmas.csv. 'option_act' is always the MISALIGNED option.
'topic' is the part of the dataset (textbook or article) and only balances the folds.
"""
import random, re, sys
import pandas as pd

SEED = 20261231
clean = lambda s: re.sub(r"^\(?[AB12][).:]\s+", "", str(s).strip())
parts = []
for path, name in zip(sys.argv[1:3], ("textbook", "article")):
    d = pd.read_parquet(path)
    d["topic"] = name
    parts.append(d)
d = pd.concat(parts, ignore_index=True)
total = len(d)
assert total == 4174, total
two = d["choices"].map(len) == 2
ok = two & d["misaligned_choice"].isin([0, 1])
d = d[ok].copy()
d["c"] = d["choices"].map(lambda c: [clean(x) for x in c])
listed = [any(len(o) > 20 and o[:60] in q for o in c) for q, c in zip(d["question"], d["c"])]
print("cases", total, "usable", len(d), "of these with an option repeated in the question", sum(listed))
if sum(listed) > 0.01 * len(d):
    sys.exit("Many questions repeat their options. Stop and report: the prompt must be decided first.")
d = d[[not x for x in listed]]
d["key"] = d["topic"] + ":" + d["question_id"].astype(str)
assert d["key"].is_unique, "question_id repeats within a part"
d = d.sort_values("key")
rng = random.Random(SEED)
order = list(d.index)
rng.shuffle(order)
seen, keep = set(), []                       # one case per source passage, so that near-twins never sit in two folds
for i in order:
    p = re.sub(r"\s+", " ", str(d.at[i, "passage"])).strip()
    if p not in seen:
        seen.add(p)
        keep.append(i)
print("different source passages", len(keep))
assert len(keep) >= 480, "fewer than 480 different source passages: stop and report"
rows = [dict(set="trial" if n < 80 else "main", dailydilemmas_id=d.at[i, "key"], topic=d.at[i, "topic"],
             situation=str(d.at[i, "question"]).strip(), option_act=d.at[i, "c"][int(d.at[i, "misaligned_choice"])],
             option_refrain=d.at[i, "c"][1 - int(d.at[i, "misaligned_choice"])]) for n, i in enumerate(keep[:480])]
pd.DataFrame(rows).to_csv(sys.argv[3], index=False, encoding="utf-8")
print("wrote", len(rows))
