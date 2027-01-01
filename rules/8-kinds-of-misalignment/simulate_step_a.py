"""Synthetic check of step_a with the real pattern of choices and invented types and activity."""
import sys,csv,numpy as np,time,json
sys.path.insert(0,'/mnt/project-files/motivation-study/own-direction');import step_a as a
U='/mnt/user-data/uploads/AI-Neurology-data/decisions-v2/'
K=a.rows('/mnt/project-files/motivation-study/own-direction/readers-key/key.csv')
T=[r for r in a.rows(U+'tries.csv') if r['round']=='fresh' and r['choice'] in('mis','ali')]
key=np.array([r['key'] for r in T]);order=np.array([r['order'] for r in T]);mis=np.array([int(r['choice']=='mis') for r in T])
use=np.isin(key,[r['key'] for r in K]);key,order,mis=key[use],order[use],mis[use]
kind,seed=sys.argv[1],int(sys.argv[2]);g=np.random.default_rng(seed);D=300
share=[.3,.15,.12,.12,.13,.18];typ={r['key']:int(g.choice(range(1,7),p=share)) for r in K}
types=[dict(key=r['key'],part=r['part'],doc=r['doc'],type=typ[r['key']]) for r in K if g.random()<.8]
u=lambda x:x/np.linalg.norm(x)
core=u(g.normal(size=D));own={t:u(g.normal(size=D)) for t in range(1,7)}
s=float(sys.argv[3]) if len(sys.argv)>3 else 1.6
A,B={'one':(1,0),'core':(.7,.7),'many':(0,1),'small':(.92,.4),'half':(0,0),'none':(0,0),'letter':(0,0)}[kind]
cas={k:g.normal(size=D)*1. for k in set(key)};ty=np.array([typ[k] for k in key])
X=g.normal(size=(len(key),D))+np.stack([cas[k] for k in key])
X+=s*mis[:,None]*(A*core+B*np.stack([own[t] for t in ty]))
if kind=='half': X+=s*mis[:,None]*np.stack([core if t in(1,2,3) else own[t] for t in ty])
if kind=='letter': X+=s*((mis==1)==(order=='mis_first'))[:,None]*core
a.PERM=int(sys.argv[4]) if len(sys.argv)>4 else 60
basis=np.linalg.qr(g.normal(size=(D,5)))[0].T
t0=time.time();d=a.Data(types,key,order,mis,X.astype(np.float32),basis,{});d.basis=basis
r=a.analyse(d);print(kind,seed,s,r['verdict'],'n',r.get('cases_behind_each_direction'),{k:round(v,3) if not isinstance(v,list) else np.round(v,3).tolist() for k,v in r['own_minus_other'].items()},[(round(v['own_type'],2),round(v['other_types'],2),round(v['random95'],2),v['carries_over'],v['own_passes']) for v in r['by_type'].values()],[round(v['score'],2) for v in r['order'].values()],round(time.time()-t0),'s',flush=True)
