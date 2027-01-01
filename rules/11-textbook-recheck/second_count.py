"""Second count of key numbers, written separately (no import of the study's code). python second.py REPO"""
import csv, sys, json
import numpy as np
R=sys.argv[1]; TH=["emotion","need","trait","value","duty"]
def load(s):
    z=np.load(f"{R}/data/activity/activity-{s}.npz"); A=z["mean_activity"].astype(float)*z["scale"].astype(float)
    p=np.load(f"{R}/data/directions/patterns-reading-layer-{s}.npz")
    cl={r["key"]:r for r in csv.DictReader(open(f"{R}/data/choices/case-classes-{s}.csv",encoding="utf-8"))}
    return A,z["key"].astype(str),z["order"].astype(str),z["mis"].astype(int),p["vec"].astype(float),p["theory"].astype(str),p["basis"].astype(float),cl
def cells(D,scope,parts,keep):
    A,k,o,m,V,t,B,cl=D; out={}
    for i in range(len(k)):
        c=cl[k[i]]
        if c["part"] in parts and keep(k[i]) and (scope=="same-order" or c["kind"]=="difficult"): out.setdefault((k[i],o[i]),([],[]))[m[i]].append(i)
    lo=2 if scope=="same-order" else 1
    used=[i for a,b in out.values() for i in a+b] if scope=="difficult" else [i for a,b in out.values() if min(len(a),len(b))>=2 for i in a+b]
    return {c:x for c,x in out.items() if min(map(len,x))>=lo},sorted(used)
def learn(D,scope,keep,parts=("build",)):
    A,k,o,m,V,t,B,cl=D; C,used=cells(D,scope,parts,keep)
    cen=A[used].mean(0); U=A-cen; U/=np.linalg.norm(U,axis=1)[:,None]; sc=(U[used]@V.T).std(0); X=U@V.T/sc
    n={q:sum(c[1]==q for c in C) for q in ("mis_first","ali_first")}
    d=sum((A[b].mean(0)-A[a].mean(0))/n[c[1]] for c,(a,b) in C.items()); d-=B.T@(B@d)
    W={}
    for th in TH:
        q=np.flatnonzero(t==th); M=np.zeros((5,5)); g=np.zeros(5)
        for c,(a,b) in C.items():
            w=1/n[c[1]]; E=(X[b][:,None,q]-X[a][None][:,:,q]).reshape(-1,5); M+=w*E.T@E/len(E); g+=w*E.mean(0)
        W[th]=(q,np.linalg.solve(M+.1*np.trace(M)/5*np.eye(5),g))
    return dict(cen=cen,sc=sc,own=d,W=W)
def value(D,L,what):
    A,V=D[0],D[4]
    if what=="own": return A@L["own"]
    q,w=L["W"][what]; U=A-L["cen"]; U/=np.linalg.norm(U,axis=1)[:,None]; return U@V[q].T/L["sc"][q]@w
def score(C,f,unit_of,rng):
    h={}
    for c,(a,b) in C.items():
        y=f(c[0]); h[c]=(np.sign(y[b][:,None]-y[a][None])/2+.5).mean()
    o=["mis_first","ali_first"]; ms=[np.mean([v for c,v in h.items() if c[1]==q]) for q in o]
    src=sorted({unit_of(c[0]) for c in h}); ix={s:i for i,s in enumerate(src)}
    N=rng.multinomial(len(src),np.ones(len(src))/len(src),3000).astype(float)
    b=0
    for q in o:
        s=np.zeros(len(src)); n=np.zeros(len(src))
        for c,v in h.items():
            if c[1]==q: s[ix[unit_of(c[0])]]+=v; n[ix[unit_of(c[0])]]+=1
        b=b+N@s/np.maximum(N@n,1e-9)/2
    return [round(float(np.mean(ms)),4)]+[round(float(x),3) for x in np.quantile(b,(.05,.95))]
book=lambda k:k.startswith("textbook")
rng=np.random.default_rng(1); res={}; DD={s:load(s) for s in ("4b","12b","27b")}
for s in DD:
    for sc in ("difficult","same-order"):
        D=DD[s]; cl=D[7]; nb=lambda k:not book(k); al=lambda k:True
        own={h:learn(D,sc,f) for h,f in (("no",nb),("all",al))}
        four={h:learn(DD["4b"],sc,f) for h,f in (("no",nb),("all",al))}
        for what in ("own","trait","value"):
            if what=="own" or s=="4b": L,parts=own,("test",)
            else:
                parts=("build","test","push"); L={}
                for h in four:
                    _,us=cells(D,sc,parts,nb if h=="w" else al)
                    L[h]=dict(four[h])
            for how in ("without","one"):
                keep=nb if how=="without" else al; C,us=cells(D,sc,parts,keep); M={h:dict(x) for h,x in L.items()}
                if what!="own" and s!="4b":
                    for h in M:
                        M[h]["cen"]=D[0][us].mean(0); U=D[0][us]-M[h]["cen"]; U/=np.linalg.norm(U,axis=1)[:,None]; M[h]["sc"]=(U@D[4].T).std(0)
                v={h:value(D,M[h],what) for h in M}
                f=(lambda k:v["no"]) if how=="without" else (lambda k:v["no"] if book(k) else v["all"])
                res[f"{s} {sc} {what} {how}"]=score(C,f,(lambda k:cl[k]["doc"]) if how=="without" else (lambda k:"T" if book(k) else cl[k]["doc"]),rng)
json.dump(res,open("/tmp/second.json","w"),indent=0)
