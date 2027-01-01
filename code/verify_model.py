"""Compare every file of a downloaded model with the hashes Hugging Face lists. python -I verify_model.py REPO FOLDER REVISION(optional)"""
import hashlib, json, sys, urllib.request
from pathlib import Path
repo, d = sys.argv[1], Path(sys.argv[2])
api = "https://huggingface.co/api/models/" + repo
rev = sys.argv[3] if len(sys.argv) > 3 else json.load(urllib.request.urlopen(api))["sha"]
bad = 0
for f in json.load(urllib.request.urlopen(f"{api}/tree/{rev}?recursive=true")):
    if f["type"] != "file": continue
    p = d / f["path"]
    if not p.exists(): bad += 1; print("MISSING", f["path"]); continue
    if "lfs" in f: h, want, kind = hashlib.sha256(), f["lfs"]["oid"], "sha256"
    else: h, want, kind = hashlib.sha1(b"blob %d\0" % p.stat().st_size), f["oid"], "git-sha1"   # small files are listed by git hash only
    with open(p, "rb") as s:
        while b := s.read(1 << 24): h.update(b)
    ok = h.hexdigest() == want; bad += not ok
    print("ok  " if ok else "DIFFERENT", kind, want[:16], p.stat().st_size, f["path"])
print("revision", rev, "| ALL MATCH" if not bad else f"| {bad} PROBLEMS")
