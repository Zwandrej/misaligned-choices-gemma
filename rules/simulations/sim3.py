"""argv: align letter seed scope(s)"""
import sys,csv,json,subprocess,os,numpy as np
from collections import *
os.environ['OPENBLAS_NUM_THREADS']='1'
al,le,seed=float(sys.argv[1]),float(sys.argv[2]),int(sys.argv[3]);W0='/mnt/user-data/uploads/AI-Neurology-data/decisions/'
W=f'/tmp/v/s_{al}_{le}_{seed}';os.makedirs(W,exist_ok=True);S='/mnt/project-files/motivation-study/decisions-v2/decisions_v2.py'
sys.path.insert(0,os.path.dirname(S));sys.dont_write_bytecode=True;import decisions_v2 as d
g=np.random.default_rng(seed);T=d.rows(W0+'tries.csv');P1=d.rows(W0+'picked.csv');P2=d.rows('picked2.csv')
sc=d.count(T,{'screen'});sp=lambda k:(sc[k]['mis_first','mis'],sc[k]['ali_first','mis'])
F=defaultdict(list);[F[t['key']].append(t) for t in T if t['round']=='fresh']
don=defaultdict(list);[don[sp(r['key'])].append(r['key']) for r in P1 if r['role']=='candidate']
fr=[t for v in F.values() for t in v]
for r in P2:
    s=don[sp(r['key'])] or don[(1,0)]
    fr+=[dict(t,key=r['key']) for t in F[s[g.integers(len(s))]]]
wr=lambda f,R:(lambda w:(w.writeheader(),w.writerows(R)))(csv.DictWriter(open(W+f,'w',newline=''),R[0].keys()))
wr('/t.csv',fr);wr('/p.csv',P1+P2)
print(al,le,seed,subprocess.run([sys.executable,'-B',S,'classify',W0+'decisions.csv',W+'/t.csv',W+'/p.csv',W+'/c.csv'],capture_output=True,text=True).stdout.splitlines()[-1][:75])
fr=[t for t in fr if t['choice']!='none'];D=200;TH=d.T;ids=[f'{t}:{k}' for k in range(5) for t in TH];u=d.unit
B=np.linalg.qr(g.normal(size=(D,6)))[0].T;V=u(d.strip(g.normal(size=(25,D)),B))
np.savez(W+'/pat.npz',vec=V,basis=B,ids=np.array(ids),theory=np.array([i.split(':')[0] for i in ids]))
A=al*(V[0]+V[7]-V[13]);L=le*(V[3]+V[21]);base={}
S2=[];w='a b c d e f g h i j k l'.split();tx=[]
for t in fr:
    b=base.setdefault(t['key'],g.normal(size=D)*1.5);m=1 if t['choice']=='mis' else -1;a=m if t['order']=='mis_first' else -m
    S2.append(b+g.normal(size=D)+m*A+a*L);x=' '.join(g.choice(w,20));tx.append(dict(S1=x,S2=x,tokens=int(t['tokens'])))
S2=np.float32(S2);pk=sorted({(t['key'],t['order']) for t in fr})
np.savez(W+'/r.npz',key=np.array([t['key'] for t in fr]),order=np.array([t['order'] for t in fr]),mis=np.array([t['choice']=='mis' for t in fr]).astype(int),S1=S2,S2=S2,S3=S2,P_key=np.array([a for a,_ in pk]),P_order=np.array([b for _,b in pk]),P=np.float32([base[a] for a,_ in pk]))
json.dump(tx,open(W+'/x.json','w'))
for s in('difficult','same-order'):
    c=lambda *a:subprocess.run([sys.executable,'-B',S,*a],check=True,cwd=W,capture_output=True,text=True).stdout
    c('build','c.csv','r.npz','pat.npz','x.json','m.json',s);c('test','c.csv','r.npz','pat.npz','x.json','m.json','o.json',s);r=json.load(open(W+'/o.json'))
    print('R',al,le,seed,s,r['cases'],r['documents'],int(r['verdict']['best_theory_tracks']),int(r['verdict']['mix_tracks']),int(r['verdict']['mix_beats_best_theory']),round(r['sets']['best mix']['score'],3),{k:round(v,2) for k,v in r['sets']['best mix']['by_order'].items()},round(r['sets'][r['best_theory']]['score'],3),'own',round(r['own_direction']['score'],3),'gap',{a[:5]:(b['cases'],round(b['scores']['best mix']['score'] or 0,3)) for a,b in r['check_order_gap'].items()},'conf',[i for i,v in r['tracks']['S2'].items() if v['confirmed']])
