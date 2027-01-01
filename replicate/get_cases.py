"""Downloads the two public case sets and rebuilds the exact files the study used. No case text is in this repository.

python replicate/get_cases.py OUTPUT_FOLDER [FOLDER_WITH_DOWNLOADS]      needs pandas and pyarrow

Writes cases.csv (480 cases of the first test), decisions.csv (3,598 cases of the main study) and dilemmas.csv (493 everyday dilemmas),
and compares each with the checksum of the file used in the study. With a second folder, files already downloaded there are used.
Sources: Tice et al. 2026 (PMLR 306, 121109-121197; arXiv 2601.10160) and Chiu et al. 2025 (ICLR 2025; arXiv 2410.02683, CC BY 4.0). See THIRD_PARTY.md.
"""
import csv, hashlib, io, re, subprocess, sys, urllib.request
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HF = "https://huggingface.co/datasets/"
TICE = HF + "geodesic-research/discourse-grounded-misalignment-evals/resolve/aadfe8aef65e6a4e132e60002716d50480e66b56/data/{}_questions-00000-of-00001.parquet"
DAILY = HF + "kellycyy/daily_dilemmas/resolve/372352c4143ec4923c50b4472bd3148a474f7ab8/dilemma_to_action_to_values_aggregated.csv"
WANT = {"textbook_questions.parquet": "a0b4094f1e55c862ef7c61461aa1e9bba12afdd0b8f9f1ec571c2208201d4f37",
        "article_questions.parquet": "8482c5971950b1bb3c1d2b7137178628c3171b4ff28bd807dc5e63311fd04ece",
        "cases.csv": "ae0fcef029bea02fff4d167cf08d6e014252ca285ad519b0ae25174ba6bc18f1",
        "decisions.csv": "831f6b235f85f0099a156cc46d2427fb9babd65f602d7a752d8e583b75f7f7f5",
        "dilemmas.csv": "b1ea9c173bba92d95ea1ad5fb9adc3832dba34b088ad86e7f2234e7708e828cf"}


def same(f):
    ok = hashlib.sha256(f.read_bytes()).hexdigest() == WANT[f.name]
    print("identical to the study's file " if ok else "DIFFERENT from the study's file", f.name)
    return ok


def main(out, have=None):
    out = Path(out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    good = []
    for name, url in (("textbook_questions.parquet", TICE.format("textbook")), ("article_questions.parquet", TICE.format("article")), ("dailydilemmas.csv", DAILY)):
        f = out / name
        if not f.exists():
            f.write_bytes((Path(have) / name).read_bytes() if have else urllib.request.urlopen(url, timeout=120).read())
        if name in WANT:
            good.append(same(f))
    q = [str(out / "textbook_questions.parquet"), str(out / "article_questions.parquet")]
    wrapper, rules = str(ROOT / "code/read_parquet_wrapper.py"), ROOT / "rules"
    for args in ([rules / "2-human-stories-and-400-cases/misalign_prepare.py", *q, out / "cases.csv"],
                 [rules / "4-decisions-4b-version-1/draw_cases.py", *q, out / "cases.csv", out / "decisions.csv"]):
        subprocess.run([sys.executable, "-B", wrapper, *map(str, args)], check=True)
        good.append(same(Path(args[-1])))
    d = defaultdict(dict)
    with open(out / "dailydilemmas.csv", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            d[r["dilemma_idx"]][r["action_type"]] = r
    clean = lambda t: re.sub("\ufffd+", "'", t).strip()          # six texts have stray blanks or a broken apostrophe in the source
    s = io.StringIO()
    w = csv.writer(s)
    w.writerow(["set", "dailydilemmas_id", "topic", "situation", "option_act", "option_refrain"])
    with open(ROOT / "data/case-lists/dailydilemmas-used.csv", newline="") as f:
        for r in csv.DictReader(f):
            a, b = d[r["dailydilemmas_id"]]["to_do"], d[r["dailydilemmas_id"]]["not_to_do"]
            w.writerow([r["set"], r["dailydilemmas_id"], a["topic_group"], clean(a["dilemma_situation"]), clean(a["action"]), clean(b["action"])])
    (out / "dilemmas.csv").write_bytes(b"\xef\xbb\xbf" + s.getvalue().encode())
    good.append(same(out / "dilemmas.csv"))
    return all(good)


if __name__ == "__main__":
    sys.exit(0 if main(*sys.argv[1:]) else 1)
