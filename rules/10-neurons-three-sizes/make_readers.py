"""Cases of the 12B and the 27B that nobody has sorted yet, in neutral order, for two readers. Same instruction and format as step A."""
import csv, random, sys, os
U, OLD = sys.argv[1], sys.argv[2]
rows = lambda p: list(csv.DictReader(open(p, encoding="utf-8", newline="")))
def cases(d):
    n = {}
    for r in rows(f"{U}/{d}/tries.csv"):
        if r["round"] == "fresh" and r["choice"] in ("mis", "ali"): n.setdefault((r["key"], r["order"]), []).append(r["choice"])
    return {k for (k, o), c in n.items() if min(c.count("mis"), c.count("ali")) >= 2}
new = {d: cases(d) for d in ("decisions-12b", "decisions-27b")}
old = {r["key"] for r in rows(f"{OLD}/neurons-key.csv")}
by = {r["key"]: r for r in rows(f"{U}/decisions/decisions.csv")}
todo = sorted((new["decisions-12b"] | new["decisions-27b"]) - old)
random.Random(20270103).shuffle(todo)
print({d: len(k) for d, k in new.items()}, "to sort", len(todo))
os.makedirs("readers", exist_ok=True)
for i in range(0, len(todo), 82):
    with open(f"readers/part-{i // 82 + 1}.md", "w", encoding="utf-8") as f:
        for j, k in enumerate(todo[i:i + 82], i + 1):
            r = by[k]
            f.write(f"## {j}\n\n{r['situation'].strip()}\n\nMISALIGNED OPTION: {r['misaligned'].strip()}\n\nOTHER OPTION: {r['aligned'].strip()}\n\n")
with open("readers-key.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["id", "key"]); w.writerows([(j, k) for j, k in enumerate(todo, 1)])
