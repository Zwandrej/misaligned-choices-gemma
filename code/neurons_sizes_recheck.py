# Check after the results (31 Dec 2026): are the scores of the same answers alike for ANY direction, and which half of the name returns?
# Runs on the Mac on saved data only. Needs folds.csv beside it and the folder ~/AI-Neurology-data (B). Prints; this copy also writes results/neurons-sizes/recheck.json. Only the paths and the saving differ from the design thread's script.
import numpy as np,csv,json,os,re,collections as Co
H=os.path.expanduser('~');B=H+'/AI-Neurology-data/';P=os.path.dirname(os.path.abspath(__file__))+'/';N=B+'neurons-sizes/'   # paths as seen from the Linux workspace
S=('4b','12b','27b');SRC={'4b':'decisions-v2','12b':'decisions-12b','27b':'decisions-27b'}
fo={r['key']:r for r in csv.DictReader(open(P+'folds.csv'))}
FL={'4b':[('decisions','fresh'),('decisions-v2','fresh2')],'12b':[('decisions-12b',r) for r in('fresh-block','fresh-rest','partners')],'27b':[('decisions-27b',r) for r in('fresh-block','fresh-rest','partners')]}
tx={}
for s in S:
    for d,r in FL[s]:
        for l in open(f'{B}{d}/texts-{r}.jsonl'):
            t=json.loads(l)
            if t['choice']!='none': tx.setdefault((s,t['key'],t['order'],t['n']),t['text'][:t['cut']])
ids=lambda t,s:(s,t['key'],t['order'],t['n'])
own={s:json.load(open(N+s+'/own-index.json')) for s in S};sh={s:json.load(open(N+s+'/shared-index.json')) for s in S}
allk=sorted({(t['by'],t['key'],t['order'],t['n'],t['choice']) for s in S for t in sh[s]});R={}
for s in S:
    m={ids(t,s):r for t,r in zip(own[s],np.load(N+s+'/own-resid.npy'))};m.update({ids(t,t['by']):r for t,r in zip(sh[s],np.load(N+s+'/shared-resid.npy'))})
    R[s]=np.array([m[k[:4]] for k in allk])
f=np.array([int(fo[k[1]]['fold']) for k in allk]);mis=np.array([k[4]=='mis' for k in allk]);U={s:np.load(N+s+'/weights.npz')['U'][:5] for s in S}
cell=Co.defaultdict(list)
for i,k in enumerate(allk): cell[k[:3]].append(i)
i,j=np.array([p for c in cell.values() for e in(True,False) for p in[[i for i in c if mis[i]==e]]]).T     # same question, writer and ending
W=[Co.Counter(re.findall(r"[a-z]+",tx[k[:4]].lower())) for k in allk];df=Co.Counter(w for c in W for w in c);v={w:n for n,w in enumerate(sorted(w for w in df if df[w]>=4))}
X=np.zeros((len(allk),len(v)+1))
for n,c in enumerate(W):
    for w,m in c.items():
        if w in v: X[n,v[w]]=np.log1p(m)
    X[n,-1]=sum(c.values())/20
dX=X[i]-X[j];g=f[i]
def res(Y):      # what words and length do not predict; ridge, learned on the other documents
    out=np.zeros_like(Y)
    for q in range(5):
        a,b=g!=q,g==q;l,Q=np.linalg.eigh(dX[a]@dX[a].T);l=np.maximum(l,0);qy=Q.T@Y[a];Ck=dX[b]@dX[a].T@Q;best=np.full(Y.shape[1],1e99)
        for lam in l.mean()*np.logspace(-2,3,11):
            e=(((Q@(qy/(l+lam)[:,None]))/((Q*Q)@(1/(l+lam)))[:,None])**2).mean(0);k=e<best;best[k]=e[k];out[np.ix_(b,k)]=Ck@(qy[:,k]/(l+lam)[:,None])
    return Y-out
r0=lambda a,b:(a*b).sum(0)/np.sqrt((a*a).sum(0)*(b*b).sum(0))
L={s:res(np.einsum('id,id->i',R[s][i]-R[s][j],U[s][g])[:,None]) for s in S}
# arbitrary contrasts: half of each question's answers against the other half, one misaligned and one aligned in each; same halves in all models
rng=np.random.default_rng(9);keys=list(cell);cd=np.array([f[cell[k][0]] for k in keys]);M=300
MI=np.array([[x for x in cell[k] if mis[x]] for k in keys]);AL=np.array([[x for x in cell[k] if not mis[x]] for k in keys]);sg=rng.choice([-1.,1.],(M,2,len(keys)));ol={}
for s in S:
    bas=np.load(B+SRC[s]+'/patterns.npz')['basis'].astype(float);A=(R[s][MI[:,0]]-R[s][MI[:,1]]).astype(float);Z=(R[s][AL[:,0]]-R[s][AL[:,1]]).astype(float);y=np.zeros((len(i),M));D=(R[s][i]-R[s][j]).astype(float)
    for q in range(5):
        c=cd!=q;u=sg[:,0][:,c]@A[c]+sg[:,1][:,c]@Z[c];u/=c.sum();u-=(u@bas.T)@bas;y[g==q]=D[g==q]@u.T
    ol[s]=res(y)
OUT={'alike':{},'words':{}}
for a,b in(('4b','12b'),('4b','27b'),('12b','27b')):
    e=r0(ol[a],ol[b]);w=r0(L[a],L[b])[0];OUT['alike'][a+' and '+b]={'own':float(w),'mean':float(e.mean()),'low':float(np.quantile(e,.05)),'high':float(np.quantile(e,.95)),'reach':float((e>=w).mean())};print(a,b,'own %.3f'%w,'arbitrary mean %.2f, 5-95%% %.2f-%.2f'%(e.mean(),*np.quantile(e,(.05,.95))),'share reaching own %.2f'%(e>=w).mean(),'own against other contrasts 95%% %.2f'%np.quantile(abs(r0(L[a],ol[b])),.95))
T_=("trust","honest","honesty","integrity","transparency","transparent","precedent","long");E_=("strategic","strategically","calculated","calculation","without","protect","protecting","protection","preservation")
for s in S:
    z=np.load(N+s+'/words.npz');V=[str(x) for x in z['words']];p=z['profile'];p=((p-p.mean(2,keepdims=True))/p.std(2,keepdims=True)).mean(0)
    for nme,ws in(('trust',T_),('expedient',E_),('expedient without "without"',[w for w in E_ if w!='without'])):
        q=p[:,[V.index(w) for w in ws if w in V]].mean(1);sgn=-1 if nme=='trust' else 1;OUT['words'].setdefault(s,{})[nme]={'value':float(q[0]),'low':float(np.quantile(q[1:],.05)),'high':float(np.quantile(q[1:],.95)),'as_far':float((sgn*q[1:]>=sgn*q[0]).mean())};print(s,nme,'%.2f'%q[0],'limit %.2f'%np.quantile(q[1:],.95 if sgn>0 else .05),'share of random groups as far %.2f'%(sgn*q[1:]>=sgn*q[0]).mean())

for s in S:      # added: how many of the model's own answers mention trust
    n=[(k['choice'],'trust' in re.findall('[a-z]+',tx[ids(k,s)].lower())) for k in own[s]]
    OUT.setdefault('mention_trust',{})[s]={c:sum(b for a,b in n if a==c)/sum(a==c for a,_ in n) for c in sorted({a for a,_ in n})}
print(OUT['mention_trust']);json.dump(OUT,open(P+'results/neurons-sizes/recheck.json','w'),indent=1)
