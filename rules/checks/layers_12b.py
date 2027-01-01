import sys,numpy as np,json
sys.path.insert(0,'/mnt/project-files/motivation-study/pilot-4b');import analysis as a
R='/mnt/user-data/uploads/270100 - AI Neurology/results/'
T=['emotion','need','trait','value','duty']
for nm,p,L0 in(('4B','motivation-pilot/',22),('12B','12b/pilot/',31)):
    m=np.load(R+p+'main.npz');r=np.load(R+p+'readings.npz')['read'].astype(float);y=m['y'].astype(float);tp=m['topic'].astype(str);th=m['theory'].astype(str);X=m['X'].astype(float)
    D=r[:,0]-r[:,1];print(nm,'check',abs(D[:,L0]-X).max(),abs(D[:,L0]+X).max())
    pl=a.make_plans(tp,np.random.default_rng(20261230));b=a.base_error(y,pl).sum();n=D.shape[1]
    for l in range(n//3,n):
        v=[1-a.cv_error(D[:,l][:,th==t],y,tp,pl).sum()/b for t in T]
        c=[np.corrcoef(D[:,l,j],y)[0,1] for j in range(25)];c0=[np.corrcoef(X[:,j],y)[0,1] for j in range(25)]
        print(nm,l,T[int(np.argmax(v))],np.round(v,2),'patterns vs main layer',round(np.corrcoef(c,c0)[0,1],2))
S,G=[np.load(R+p+'main.npz') for p in('motivation-pilot/','12b/pilot/')];B=np.load(R+'round-1/misalign/main.npz')
con=json.load(open('/mnt/project-files/motivation-study/pilot-4b/concepts.json'))['concepts']
def part(d):
    P=np.c_[np.ones(len(d['y'])),d['R_pleasantness'].reshape(len(d['y']),-1),d['R_length'].reshape(len(d['y']),-1)].astype(float)
    res=lambda v:v-P@np.linalg.lstsq(P,v,rcond=None)[0]
    y=res(d['y'].astype(float));return np.array([np.corrcoef(res(d['X'][:,j].astype(float)),y)[0,1] for j in range(25)])
z=[part(d) for d in(S,G,B)]
print('partial after pleasantness+length');[print(c['id'],[round(v[j],2) for v in z]) for j,c in enumerate(con)]
