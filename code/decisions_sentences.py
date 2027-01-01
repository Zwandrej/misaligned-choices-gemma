"""Exploratory check, after the result: when in the text does the signal appear? Exact sentence borders, locked weights, test cases."""
import json,re,sys,numpy as np
sys.path.insert(0,'inputs'); import decisions_v2 as v
from transformers import AutoTokenizer
from pathlib import Path
tok=AutoTokenizer.from_pretrained(str(Path.home()/".omlx/models/gemma-3-4b-it-qat-4bit"))
p=np.load('per-token.npz');off=p['offset'];R=p['reading'];txt=json.load(open('texts.json'))
out={}
for sc in('difficult','same-order'):
    d,z,pt,cl=v.load('classes.csv','runs.npz','patterns.npz','test',sc);P=v.pairs(d);m=json.load(open(f'model-{sc}.json'))
    rng=np.random.default_rng(v.SEED);cnt,dc=v.redraw(P['doc'],rng);size=np.bincount(dc)
    ci=lambda h:[float(x) for x in np.quantile((cnt@np.bincount(dc,h))/(cnt@size),(.05,.95))]
    parts={k:np.full((len(d['at']),25),np.nan) for k in('first sentence','before the last sentence','last sentence','whole text')}; ns=[]
    for i,a in enumerate(d['at']):
        s=txt[a]['S2'];r=R[off[a]:off[a+1]];e=np.array([y for _,y in tok(s,add_special_tokens=False,return_offsets_mapping=True)['offset_mapping']][:len(r)])
        b=[0]+[x.end() for x in re.finditer(r'[.!?]["”’)]*\s+(?=[A-Z“"‘(I])',s)]; ns.append(len(b))
        parts['whole text'][i]=r.mean(0)
        if len(b)<2: continue
        f=e<=b[1];l=e>b[-1]
        parts['first sentence'][i]=r[f].mean(0);parts['before the last sentence'][i]=r[~l].mean(0);parts['last sentence'][i]=r[l].mean(0)
    ok=~np.isnan(parts['first sentence'][:,0]);print(sc,'sentences',np.unique(ns,return_counts=True),'one-sentence tries',(~ok).sum())
    for name in(m['best_theory'],'best mix'):
        q=m['sets'][name]
        for k,X in parts.items():
            X=np.where(np.isnan(X),0,X)/np.array(m['scale']);D=(X[P['i']]-X[P['j']])[:,q['columns']]@np.array(q['weights']);D=np.where(ok[P['i']]&ok[P['j']]|(k=='whole text'),D,0);h=v.hits(P,D)
            out.setdefault(sc,{}).setdefault(name,{})[k]=[float(h.mean()),*ci(h)];print(name,k,[round(x,3) for x in out[sc][name][k]])
    X=v.unit(d['S2']-np.load(f'model-{sc}-centres.npz')['S2'])@pt['vec'].T/np.array(m['scale']);H={t:v.hits(P,(X[P['i']]-X[P['j']])[:,m['sets'][t]['columns']]@np.array(m['sets'][t]['weights'])) for t in v.T}
    out[sc]['trait_minus']={t:[float((H['trait']-H[t]).mean()),*ci(H['trait']-H[t])] for t in v.T if t!='trait'};print(out[sc]['trait_minus'])
json.dump(out,open('sentences.json','w'),indent=1)
