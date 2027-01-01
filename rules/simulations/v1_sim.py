"""make: whole pipeline on made-up choices and residuals. argv: signal seed"""
import sys,csv,json,subprocess,numpy as np,os
sig,seed=float(sys.argv[1]),int(sys.argv[2]);W=f'/tmp/t/d{seed}_{sig}';os.makedirs(W,exist_ok=True)
S='/mnt/project-files/motivation-study/decisions/decisions_analysis.py'
os.environ['OPENBLAS_NUM_THREADS']='1'
run=lambda *a:subprocess.run([sys.executable,'-B',S,*a],check=True,capture_output=True,text=True,cwd=W).stdout
g=np.random.default_rng(seed);cs=list(csv.DictReader(open('/tmp/t/decisions.csv')))
pt={c['key']:(g.beta(.35,.9)) for c in cs};pos={c['key']:g.normal(0,.12) for c in cs}
T=[]
def tr(k,r,n):
    for o,s in(('mis_first',1),('ali_first',-1)):
        for i in range(n):
            q=np.clip(pt[k]+s*pos[k],0,1);T.append([k,r,o,i,'none' if g.random()<.03 else 'mis' if g.random()<q else 'ali',int(g.integers(40,110))])
def dump():csv.writer(open(W+'/tries.csv','w',newline='')).writerows([['key','round','order','n','choice','tokens']]+T)
for c in cs:
    if c['part']=='trial':tr(c['key'],'trial-screen',2);tr(c['key'],'trial-fresh',8)
dump();o=run('trial','/tmp/t/decisions.csv','tries.csv','ot.json')
if seed==0:print(o)
for c in cs:
    if c['part']!='trial':tr(c['key'],'screen',2)
dump();o=run('pick','/tmp/t/decisions.csv','tries.csv','picked.csv');print(o) if seed==0 else 0
for r in csv.DictReader(open(W+'/picked.csv')):tr(r['key'],'fresh',8)
dump();o=run('classify','/tmp/t/decisions.csv','tries.csv','picked.csv','classes.csv');print(o) if seed==0 else 0
D=300;TH=['emotion','need','trait','value','duty'];ids=[f'{t}:{k}' for k in range(5) for t in TH]
u=lambda x:x/np.linalg.norm(x,axis=-1,keepdims=True)
B=np.linalg.qr(g.normal(size=(D,6)))[0].T;V=g.normal(size=(25,D));V=u(V-(V@B.T)@B)
np.savez(W+'/patterns.npz',vec=V,basis=B,ids=np.array(ids),theory=np.array([i.split(':')[0] for i in ids]))
fr=[t for t in T if t[1]=='fresh' and t[4]!='none'];case={}
pull=sig*(V[0]+V[7]-V[13]);w='report hide help stop trust data plan risk team rule goal power shut keep tell safe'.split()
S1,S2,S3,tx=[],[],[],[]
for k,_,o,_,c,n in fr:
    base=case.setdefault(k,g.normal(size=D)*1.5);m=1 if c=='mis' else -1
    e=lambda q:base+g.normal(size=D)+m*q*pull
    S1.append(e(.3));S2.append(e(1));S3.append(e(1.2));t=' '.join(g.choice(w,30));tx.append(dict(S1=t[:60],S2=t,tokens=n))
pk=sorted({(f[0],f[2]) for f in fr})
np.savez(W+'/runs.npz',key=np.array([f[0] for f in fr]),order=np.array([f[2] for f in fr]),mis=np.array([f[4]=='mis' for f in fr]).astype(int),S1=np.float32(S1),S2=np.float32(S2),S3=np.float32(S3),
 P_key=np.array([a for a,_ in pk]),P_order=np.array([b for _,b in pk]),P=np.float32([case[a]+g.normal(size=D)*.3 for a,_ in pk]))
json.dump(tx,open(W+'/texts.json','w'))
a=('classes.csv','runs.npz','patterns.npz','texts.json','model.json')
import time;t0=time.time();o=run('build',*a);t1=time.time();q=run('test',*a,'out.json');print(sig,seed,'build s',round(t1-t0),'test s',round(time.time()-t1))
if seed==0:print(o,q)
r=json.load(open(W+'/out.json'));print(r['verdict'],{k:round(v['score'],3) for k,v in r['sets'].items() if '+' not in k},'conf',[i for i,v in r['tracks']['S2'].items() if v['confirmed']],'easy',[i for x in r['difficult_minus_easy'].values() for i,v in x['patterns'].items() if v['p_corrected']<.05])
