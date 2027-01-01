import sys;sys.path.insert(0,'/mnt/project-files/motivation-study/decisions-v2');sys.dont_write_bytecode=True;import decisions_v2 as d
from collections import *
W='/mnt/user-data/uploads/AI-Neurology-data/decisions/'
fr=d.count(d.rows(W+'tries.csv'),{'fresh'});n=Counter();cells=Counter()
for r in d.rows(W+'classes.csv'):
    if r['kind']!='difficult':continue
    c=fr[r['key']];g=d.gap(c);one=sum(min(c[o,'mis'],c[o,'ali'])>0 for o in('mis_first','ali_first'))
    n[r['part'],'at' if g>=.4999 else 'below','orders with pairs %d'%one]+=1;cells[round(c['ali_first','mis']/(c['ali_first','mis']+c['ali_first','ali']),2),round(c['mis_first','mis']/(c['mis_first','mis']+c['mis_first','ali']),2),one]+=g>=.4
for k,v in sorted(n.items()):print(k,v)
print([(k,v) for k,v in cells.items() if v])
