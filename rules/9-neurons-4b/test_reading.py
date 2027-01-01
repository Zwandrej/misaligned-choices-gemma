# whole reading path (check, read, words) with a tiny model and a stand-in for the saved answers; then the analysis reads its files
import sys,types,csv,json,shutil,numpy as np,mlx.core as mx
from pathlib import Path
S='/mnt/project-files/motivation-study/neurons-4b';sys.path[:0]=[S,'/mnt/user-data/uploads/270100 - AI Neurology']
import mlx.nn as nn
from mlx_lm.models import gemma3_text as G
from mlx.utils import tree_map
import engine, neurons_read as nr, neurons_rules as ru
W=Path('/tmp/e2en');shutil.rmtree(W,ignore_errors=True);W.mkdir()
mx.random.seed(1)
m=G.Model(G.ModelArgs(model_type='gemma3_text',hidden_size=64,num_hidden_layers=4,intermediate_size=128,num_attention_heads=4,head_dim=16,num_key_value_heads=2,vocab_size=200,query_pre_attn_scalar=16,sliding_window=512,sliding_window_pattern=6))
m.update(tree_map(lambda p:mx.random.normal(p.shape)*.1,m.parameters()));nn.quantize(m,group_size=32,bits=4)
ex=engine.Explorer.__new__(engine.Explorer);ex.model=ex.lm=m;ex.core=m.model;ex.gemma=True;ex.layers=m.model.layers;ex.L=4;ex.D=64;ex.act=nn.gelu_approx
class Tok:
    decode=staticmethod(lambda i:' '.join(map(str,i)))
ex.tok=Tok;nr.LAYER=2;nr.IN=nr.OUT=W
g=np.random.default_rng(0)
key=ru.rows(S+'/neurons-key.csv');part={r['key']:r['part'] for r in key}
T=[r for r in ru.rows(sys.argv[1]) if r['round']=='fresh' and r['choice']!='none'];T=[r for r in T if r['key'] in part or g.random()<.1]
prom={}
def full(ex,r,o,text):
    p=prom.setdefault((r['key'],o),list(map(int,g.integers(1,200,12))));t=list(map(int,text.split()));return p+t,12,[0]
x=[dict(key=r['key'],order=r['order'],n=int(r['n']),choice=r['choice'],tokens=15,text=' '.join(map(str,g.integers(1 if r['choice']=='ali' else 60,200,20)))) for r in T]
de=types.ModuleType('decisions');de.V2=W;de.READ=('fresh',);de.tries=lambda r:x;de.cases=lambda:[{'key':k} for k in {t['key'] for t in x}];de.full=full;sys.modules['decisions']=de
S2=np.stack([np.array(ex.forward((lambda f:f[:27])(full(ex,{'key':t['key']},t['order'],t['text'])[0]),want=('resid',))[1]['resid'][2][0,12:].mean(0)) for t in x])
np.savez(W/'runs.npz',key=[t['key'] for t in x],order=[t['order'] for t in x],n=[t['n'] for t in x],mis=[int(t['choice']=='mis') for t in x],S2=S2)
np.savez(W/'patterns.npz',basis=np.linalg.qr(g.normal(size=(64,13)))[0].T)
src=nr.Source();print('selected',src.use.sum(),'of',len(x))
nr.check(ex,src);nr.read(ex,src)
r=np.load(W/'rest.npy');a=np.load(W/'a.npy');w=np.load(W/'weights.npz');print('sum check over all',np.abs((a*w['towards']).sum((1,2))+r[:,:-1].sum(1)-r[:,-1]).max(),r[:,-1].std())
ru.RAND,ru.BOOT,ru.K,ru.NEAR=100,300,20,10
ru.main('test',S+'/neurons-key.csv',S+'/neurons-types.csv',str(W));nr.words(ex,src);print(str(json.load(open(W/'words.json'))[0])[:500])
