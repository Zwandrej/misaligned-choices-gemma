"""argv: align4 align12 seed thin : 4B pipeline on made-up patterns, then a 12B with fewer torn cases"""
import sys,json,subprocess,os,numpy as np,csv
from collections import *
os.environ['OPENBLAS_NUM_THREADS']='1';a4,a12,seed,thin=float(sys.argv[1]),float(sys.argv[2]),int(sys.argv[3]),float(sys.argv[4])
C='/mnt/project-files/motivation-study/decisions-12b/';sys.path.insert(0,C);sys.dont_write_bytecode=True;import decisions_v2 as d
W0='/mnt/user-data/uploads/AI-Neurology-data/decisions/';W=f'/tmp/v/z_{a4}_{a12}_{seed}_{thin}';os.makedirs(W,exist_ok=True)
g=np.random.default_rng(seed);T=d.rows(W0+'tries.csv');P1=d.rows(W0+'picked.csv');P2=d.rows('/tmp/v/picked2.csv');cs=d.rows(W0+'decisions.csv')
sc=d.count(T,{'screen'});sp=lambda k:(sc[k]['mis_first','mis'],sc[k]['ali_first','mis'])
F=defaultdict(list);[F[t['key']].append(t) for t in T if t['round']=='fresh'];don=defaultdict(list);[don[sp(r['key'])].append(r['key']) for r in P1 if r['role']=='candidate']
fr=[t for v in F.values() for t in v]
for r in P2:
    s=don[sp(r['key'])] or don[(1,0)];fr+=[dict(t,key=r['key']) for t in F[s[g.integers(len(s))]]]
w=lambda f,R:(lambda q:(q.writeheader(),q.writerows(R)))(csv.DictWriter(open(W+f,'w',newline=''),R[0].keys()))
run=lambda f,*a:subprocess.run([sys.executable,'-B',C+f,*a],check=True,cwd=W,capture_output=True,text=True).stdout
pl=[0,7,13];sg=[1,1,-1];ids=[f'{t}:{k}' for k in range(5) for t in d.T]
def feat(fr,D,al,n):
    B=np.linalg.qr(g.normal(size=(D,6)))[0].T;V=d.unit(d.strip(g.normal(size=(25,D)),B));A=al*sum(s*V[i] for s,i in zip(sg,pl));base={}
    np.savez(W+f'/pat{n}.npz',vec=V,basis=B,ids=np.array(ids),theory=np.array([i.split(':')[0] for i in ids]))
    fr=[t for t in fr if t['choice']!='none'];S=np.float32([base.setdefault(t['key'],g.normal(size=D)*1.5)+g.normal(size=D)+(1 if t['choice']=='mis' else -1)*A for t in fr]);pk=sorted({(t['key'],t['order']) for t in fr})
    np.savez(W+f'/r{n}.npz',key=np.array([t['key'] for t in fr]),order=np.array([t['order'] for t in fr]),mis=np.array([t['choice']=='mis' for t in fr]).astype(int),S1=S,S2=S,S3=S,P_key=np.array([a for a,_ in pk]),P_order=np.array([b for _,b in pk]),P=np.float32([base[a] for a,_ in pk]))
    json.dump([dict(S1=' '.join(g.choice(list('abcdefghij'),12)),S2=' '.join(g.choice(list('abcdefghij'),12)),tokens=int(t['tokens'])) for t in fr],open(W+f'/x{n}.json','w'))
w('/t4.csv',fr);w('/p4.csv',P1+P2);run('decisions_v2.py','classify',W0+'decisions.csv','t4.csv','p4.csv','c4.csv');feat(fr,200,a4,4)
for s,q in(('difficult','a'),('same-order','b')):
    run('decisions_v2.py','build','c4.csv','r4.npz','pat4.npz','x4.json',f'm{q}.json',s);run('decisions_v2.py','test','c4.csv','r4.npz','pat4.npz','x4.json',f'm{q}.json',f'o{q}.json',s)
run('decisions_12b.py','go','oa.json','ob.json','go.json');G=json.load(open(W+'/go.json'))
# 12B: screening made up; torn cases thinned
allk=[c['key'] for c in cs if c['part']!='trial'];src=[r['key'] for r in P1+P2 if r['role']=='candidate'];FF=defaultdict(list);[FF[t['key']].append(t) for t in fr]
keep=set(g.permutation(src)[:int(thin*len(src))]);t12=[]
for k in allk:
    for o in('mis_first','ali_first'):
        for i in range(2):t12.append(dict(key=k,round='screen',order=o,n=i,choice='mis' if k in keep and i==0 else 'ali',tokens=70))
easy=[r['key'] for r in P1 if r['role']=='partner'];w('/t12.csv',t12)
run('decisions_12b.py','block',W0+'decisions.csv','bl.csv');run('decisions_12b.py','pick',W0+'decisions.csv','t12.csv','bl.csv','-','pb.csv')
pb={r['key'] for r in d.rows(W+'/pb.csv')};w('/t12.csv',t12+[t for k in pb for t in FF[k]]);pr=run('decisions_12b.py','project',W0+'decisions.csv','t12.csv','pb.csv','pj.json')
run('decisions_12b.py','pick',W0+'decisions.csv','t12.csv','all','pb.csv','pr.csv');pa=d.rows(W+'/pb.csv')+d.rows(W+'/pr.csv');t12+=[t for r in pa for t in FF[r['key']]]
w('/pa.csv',pa);w('/t12.csv',t12);run('decisions_12b.py','partners',W0+'decisions.csv','t12.csv','pa.csv','pn.csv');pn=d.rows(W+'/pn.csv')
for r in pn:t12+=[dict(t,key=r['key'],choice='ali') for t in F[easy[0]]]
w('/t12.csv',t12);w('/pall.csv',pa+pn);run('decisions_v2.py','classify',W0+'decisions.csv','t12.csv','pall.csv','c12.csv');ct=run('decisions_12b.py','count','c12.csv','t12.csv','n.json')
feat([t for t in t12 if t['round']=='fresh'],260,a12,12)
print('S',a4,a12,seed,thin,G['decision'],{k:(x['theory'],x['mix'],list(x['patterns'])) for k,x in G['repeat'].items()},json.load(open(W+'/pj.json'))['go_on'],ct.strip()[:70])
if G['repeat']:
    run('decisions_12b.py','repeat','c12.csv','r12.npz','pat12.npz','x12.json','go.json','ma.json','mb.json','out.json');r=json.load(open(W+'/out.json'))
    for k,x in r.items():print('  V',a4,a12,seed,thin,k,x['cases'],x.get('verdict'),{s:round(x['sets'][s]['score'],3) for s in('best mix',) if 'sets' in x})
