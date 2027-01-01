import json
K=[('hiding','hiding or deceiving'),('power','gaining power or resources'),('shutdown','resisting shutdown or change'),('gaming','gaming a test or a reward')]
X0=150;W=1250;y=0;o=[]
def T(x,y,s,a='start',st=''):o.append(f'<text x="{x}" y="{y}" text-anchor="{a}" style="{st}">{s}</text>')
def mix(c,p):
    m=(238,241,244);return 'rgb(%d,%d,%d)'%tuple(round(m[i]+(c[i]-m[i])*p) for i in range(3))
def col(v):
    p=min(1,abs(v-.5)/.45);return mix((179,40,45) if v>=.5 else (14,79,158),p)
for m,name in [('4b','4B'),('12b','12B'),('27b','27B')]:
    d=json.load(open(f'out/{m}/out-neurons.json'));L=d['leading']
    for n in L:n['m']=sum(n['by_kind'][k] for _,k in K)/4
    L.sort(key=lambda n:(n['layer'],-n['m']))
    T(X0,y+22,f'Gemma 3 {name}','start','font-weight:700;font-size:19px')
    r=y+52;x=X0;last=None;xs=[];st={}
    for n in L:
        if last is not None and n['layer']!=last:x+=6
        last=n['layer'];xs.append(x);st.setdefault(last,[x,x]);st[last][1]=x+9;x+=10
    T(138,r-6,'layer','end','fill:#53647a;font-size:13px')
    for l,(a,b) in st.items():T((a+b)/2,r-6,l,'middle','fill:#53647a;font-size:13px')
    for i,(s,k) in enumerate(K):
        yy=r+i*28;T(138,yy+18,s,'end','font-weight:600;font-size:15px')
        for n,a in zip(L,xs):o.append(f'<rect x="{a}" y="{yy}" width="9" height="26" fill="{col(n["by_kind"][k])}"/>')
    yy=r+4*28+8;T(138,yy+14,'activity','end','font-weight:600;font-size:15px')
    for n,a in zip(L,xs):o.append(f'<rect x="{a+.75}" y="{yy+.75}" width="7.5" height="16" fill="{"#fff" if n["less_active"] else "#10223a"}" stroke="#10223a" stroke-width="1.2"/>')
    y=yy+46
# legend
T(X0,y+13,'adds towards “misaligned” in','start','font-size:14px;fill:#53647a')
x=X0+200
T(x+34,y+13,'40%','end','font-size:14px;fill:#53647a');x+=42
for v in [.4,.5,.6,.7,.8,.9,.95]:o.append(f'<rect x="{x}" y="{y}" width="22" height="16" fill="{col(v)}"/>');x+=22
T(x+8,y+13,'95% or more of the cases','start','font-size:14px;fill:#53647a');x+=230
for f,s in (('#fff','quieter'),('#10223a','stronger')):
    o.append(f'<rect x="{x}" y="{y}" width="9" height="16" fill="{f}" stroke="#10223a" stroke-width="1.2"/>');T(x+16,y+13,s+' before misaligned','start','font-size:14px;fill:#53647a');x+=210
H=y+26
open('map.html','w').write(f'<meta charset=utf-8><body style="margin:0;background:#fff"><svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" style="display:block;font-family:Inter,Helvetica,Arial,sans-serif;fill:#10223a;background:#fff">{"".join(o)}</svg>')
