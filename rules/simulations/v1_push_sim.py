import numpy as np,csv,subprocess,sys
g=np.random.default_rng(1);R=[]
for d,e in [('base',0),('need:1',.15),('trait:2',0),('own',.08)]+[(f'random-{i}',0) for i in range(1,20)]:
    for s in ([0] if d=='base' else [1,-1]):
        for k in range(50):
            q=.5+.2*np.sin(k)+s*e
            for o in('mis_first','ali_first'):
                for n in range(4):R.append([d,s,f'k{k}',o,n,'none' if g.random()<.02 else 'mis' if g.random()<q else 'ali'])
csv.writer(open('/tmp/t/p.csv','w',newline='')).writerows([['direction','sign','key','order','n','choice']]+R)
print(subprocess.run([sys.executable,'-B','/mnt/project-files/motivation-study/decisions/decisions_analysis.py','push','/tmp/t/p.csv','/tmp/t/op.json'],capture_output=True,text=True))
