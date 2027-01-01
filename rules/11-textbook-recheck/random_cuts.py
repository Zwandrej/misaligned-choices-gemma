"""Follow-up fixed in TEXTBOOK-RULES.md: as many cases as the textbook has are left out at random, by whole source; the same tests again. python reduce.py REPO WORK DRAWS"""
import sys
draws=int(sys.argv.pop(3)) if len(sys.argv)>3 else 20
sys.argv=["tr","run",sys.argv[1],sys.argv[2]]
sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import json, numpy as np, textbook_recheck as tr
from multiprocessing import Pool
E=None
def draw(n):
    how=f"rand{n}"; rng=np.random.default_rng(9000+n)
    for s in tr.SIZES:
        cl=tr.v.rows(tr.WORK/s/"classes-published.csv"); out=set()
        for part in ("build","test","push"):
            r=[x for x in cl if x["part"]==part]; want=sum(tr.book(x["key"]) for x in r); got=0
            for d in rng.permutation(sorted({x["doc"] for x in r})):
                if got>=want: break
                out.add(d); got+=sum(x["doc"]==d for x in r)
        tr.write(tr.WORK/s/f"classes-{how}.csv",[{**x,"part":"left out" if x["doc"] in out else x["part"]} for x in cl])
    r={"weights_of_the_4b":{s:{c:tr.own_weights(s,c,how) if s=="4b" else tr.carried_over(s,c,how) for c in tr.SCOPES} for s in tr.SIZES},"own_weights":{s:{c:tr.own_weights(s,c,how) for c in tr.SCOPES} for s in ("12b","27b")},"six_patterns":{s:tr.six(s,how) for s in tr.SIZES}}
    return r
if __name__=="__main__":
    o=json.load(open(tr.WORK/"out.json"))["readings"]["without"]; res=json.load(open(tr.WORK/"reduce.json")) if (tr.WORK/"reduce.json").exists() else []
    with Pool(4) as p:
        for r in p.imap(draw,range(len(res),draws)):
            r["pushing"],r["kinds"]=o["pushing"],o["kinds"]; res.append({"claims":tr.claims(r),"r":r}); json.dump(res,open(tr.WORK/"reduce.json","w")); print(len(res),flush=True)
