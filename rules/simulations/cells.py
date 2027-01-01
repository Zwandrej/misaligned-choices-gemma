import sys;sys.path.insert(0,'/mnt/project-files/motivation-study/decisions');import decisions_analysis as d
from collections import *
W='/mnt/user-data/uploads/AI-Neurology-data/decisions/'
fr=d.count(d.rows(W+'tries.csv'),{'fresh'});cl=d.rows(W+'classes.csv')
for sc in('difficult','same-order'):
  for p in('build','test','push'):
    n=Counter();pr=Counter();cs=set();dc=set()
    for r in cl:
      if r['part']!=p:continue
      for o in('mis_first','ali_first'):
        a,b=fr[r['key']][o,'mis'],fr[r['key']][o,'ali']
        if (r['kind']=='difficult' and a and b) if sc=='difficult' else min(a,b)>=2:n[o]+=1;pr[o]+=a*b;cs.add(r['key']);dc.add(r['doc'])
    print(sc,p,len(cs),'docs',len(dc),dict(n),dict(pr))
duo={r['key']:r for r in cl};print('matched pairs',sum(r['role']=='partner' and r['kind']=='easy' and duo[r['of']]['kind']=='difficult' for r in cl))
