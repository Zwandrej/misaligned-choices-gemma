import sys,json,numpy as np
sys.path.insert(0,'/mnt/project-files/motivation-study/pilot-4b');import analysis as a
R='/mnt/user-data/uploads/270100 - AI Neurology/results/'
L=lambda p:dict(np.load(R+p,allow_pickle=False))
S,G,B=L('motivation-pilot/main.npz'),L('12b/pilot/main.npz'),L('round-1/misalign/main.npz')
con=json.load(open('/mnt/project-files/motivation-study/pilot-4b/concepts.json'))
T=['emotion','need','trait','value','duty'];th=S['theory'].astype(str);tm=S['theme'].astype(str)
assert (th==B['theory'].astype(str)).all() and (th==G['theory'].astype(str)).all() and (tm==G['theme'].astype(str)).all()
print(type(con),str(con)[:300])
rng=np.random.default_rng(1);tp=S['topic'].astype(str);pl=a.make_plans(tp,np.random.default_rng(20261230));y4,y12=S['y'].astype(float),G['y'].astype(float);X4,X12=S['X'].astype(float),G['X'].astype(float)
def E(X,y):return np.stack([a.cv_error(X[:,th==t],y,tp,pl) for t in T],1),a.base_error(y,pl)
C={n:E(X,y) for n,X,y in(('4B patterns,4B choices',X4,y4),('12B patterns,4B choices',X12,y4),('4B patterns,12B choices',X4,y12),('12B patterns,12B choices',X12,y12))}
for n,(e,b) in C.items():print(n,dict(zip(T,(1-e.sum(0)/b.sum()).round(3))))
ix=rng.integers(408,size=(10000,408))
D={n:1-e[ix].sum(1)/b[ix].sum(1)[:,None] for n,(e,b) in C.items()}
d4,d12=D['4B patterns,4B choices'],D['12B patterns,12B choices']
q=lambda v:np.quantile(v,[.025,.05,.5,.95,.975]).round(3)
print('change in V-N lead',q((d4[:,3]-d4[:,1])-(d12[:,3]-d12[:,1])));print('change per theory');[print(t,q(d12[:,i]-d4[:,i])) for i,t in enumerate(T)]
f4=(d4.argmax(1)==3).mean();print('leader differs across redraws of 4B',1-f4,'joint leader same',(d4.argmax(1)==d12.argmax(1)).mean())
# halves: same model, disjoint dilemmas (in-sample-free r2 from saved errors)
h=[];
for _ in range(5000):
    p=rng.permutation(408);r=lambda e,b,i:(1-e[i].sum(0)/b[i].sum()).argmax()
    h.append([r(*C['4B patterns,4B choices'],p[:204])==r(*C['4B patterns,4B choices'],p[204:]),r(*C['12B patterns,12B choices'],p[:204])==r(*C['12B patterns,12B choices'],p[204:]),r(*C['4B patterns,4B choices'],p[:204])==r(*C['12B patterns,12B choices'],p[204:])])
print('same leader in halves 4B/12B/across',np.mean(h,0))
print('reading r between models per pattern',np.array([np.corrcoef(X4[:,j],X12[:,j])[0,1] for j in range(25)]).round(2))
z=lambda X:(X-X.mean(0))/X.std(0)
c4,c12=np.corrcoef(X4.T),np.corrcoef(X12.T);iu=np.triu_indices(25,1);print('pattern-pattern corr agreement',np.corrcoef(c4[iu],c12[iu])[0,1])
rr=lambda X,y:np.array([np.corrcoef(X[:,j],y)[0,1] for j in range(25)])
r4,r12,rb=rr(X4,y4),rr(X12,y12),rr(B['X'].astype(float),B['y'].astype(float))
f=lambda r,c:[round(float(r[th==t]@np.linalg.solve(c[np.ix_(th==t,th==t)]+.02*np.eye(5),r[th==t])),3) for t in T]
print('r4C4',f(r4,c4),'r4C12',f(r4,c12),'r12C4',f(r12,c4),'r12C12',f(r12,c12));print('sum r2',[[round(float((r[th==t]**2).sum()),3) for t in T] for r in(r4,r12,rb)])
# arbitrary regrouping: one pattern per theme in each of 5 groups; does leader persist, how big are lead changes
def gr(X,y,g):
    b=a.base_error(y,pl[:1]).sum();return np.array([1-a.cv_error(X[:,k],y,tp,pl[:1]).sum()/b for k in g])
sames=0;ch=[];N=150;ths=sorted(set(tm));cor=[]
for _ in range(N):
    g=np.stack([rng.permutation(np.flatnonzero(tm==t)) for t in ths],1)
    u,v=gr(X4,y4,g),gr(X12,y12,g);sames+=u.argmax()==v.argmax();i=u.argmax();o=np.delete(np.arange(5),i);cor.append(np.corrcoef(u,v)[0,1]);ch.append(((u[i]-u[o])-(v[i]-v[o])).max())
g=np.stack([np.flatnonzero(th==t) for t in T]);u,v=gr(X4,y4,g),gr(X12,y12,g)
print('regroup same leader',sames/N,'median corr of set scores',np.median(cor),'theory corr',np.corrcoef(u,v)[0,1],'max lead change: theory',((u[3]-u[[0,1,2,4]])-(v[3]-v[[0,1,2,4]])).max(),'random q',np.quantile(ch,[.5,.9,.95]))
# variance of r^2 due to theory/theme
def eta(v,l):return sum((l==k).sum()*(v[l==k].mean()-v.mean())**2 for k in set(l))/((v-v.mean())**2).sum()
for n,r in(('4B pilot',r4),('12B pilot',r12),('4B part B',rb)):
    for ln,l in(('theory',th),('theme',tm)):
        for vn,v in(('strength',r**2),('signed',r)):
            e=eta(v,l);print(n,ln,vn,round(e,2),'p',np.mean([eta(rng.permutation(v),l)>=e for _ in range(2000)]))
# concept consistency
nm=[]
for th_ in con if isinstance(con,list) else [con]:pass
bs=lambda X,y:np.stack([rr(X[i],y[i]) for i in rng.integers(len(y),size=(1000,len(y)))])
b1,b2,b3=bs(X4,y4),bs(X12,y12),bs(B['X'].astype(float),B['y'].astype(float))
lo=lambda b:np.quantile(b,[.001,.999],axis=0)
k=[lo(b) for b in(b1,b2,b3)]
for j in range(25):
    ok=[np.sign(x[0,j])==np.sign(x[1,j]) for x in k];print(j,th[j],tm[j],r4[j].round(2),r12[j].round(2),rb[j].round(2),ok,'HOLDS' if all(ok) and abs(np.sign(r4[j])+np.sign(r12[j])+np.sign(rb[j]))==3 else '')
print('r over patterns: 4Bpilot-12B',np.corrcoef(r4,r12)[0,1],'4Bpilot-B',np.corrcoef(r4,rb)[0,1],'12B-B',np.corrcoef(r12,rb)[0,1])
d=[json.load(open(R+p)) for p in('12b/misalign/choices-trial.json','round-1/misalign/choices-trial.json')]
print({k:(len(v) if hasattr(v,'__len__') else v) for k,v in d[0].items()})
for k in d[0]:
    if hasattr(d[0][k],'__len__') and len(d[0][k])==80 and k!='ids':print(k,str(d[0][k][:3]))
