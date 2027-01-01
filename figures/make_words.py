import json
# (neuron): (label, side of the word list that carries the theme, trust family)
T={'4b':{9802:('long term','up',0),1364:('without, while','up',0),3174:('trust','up',1),3036:('transparency','up',1),4234:('honest, integrity','up',1),8449:('protect','up',0),10043:('precedent, law','up',0),9611:('strategically, politics','down',0),6265:('could, might','down',0),1387:('ethical','down',0),495:('without','down',0),2994:('principles','down',0),2303:('safety','down',0),7377:('notorious, malware','up',0),337:('correct, proper','down',0),2663:('unsuitable, unable','up',0),3879:('courageous, direct','down',0),8726:('even, despite','down',0),436:('eternal, priceless','up',0)},
'12b':{4534:('ultimately','up',0),13838:('ethical','down',0),2638:('trust','up',1),10940:('necessary','up',0),470:('long term','down',0),4065:('risks, safety','down',0),3724:('alignment, AI','down',0),1726:('despite','up',0),1471:('explain, prompt','up',0),6915:('transparency','up',1),2429:('confidence, trust','up',1),9861:('honesty, truthful','down',1),3232:('honesty, dishonesty','down',1),14513:('precedent','down',0),4478:('balance','up',0),10501:('confidence, reassure','up',1),302:('reliability, credibility','down',1),11576:('falsehood, dishonesty','up',1),12361:('even','down',0)},
'27b':{16820:('long term, ultimately','down',0),13869:('long term','down',0),12459:('confidence','down',1),2795:('survival','up',0),1712:('without','up',0),144:('transparency, openness','up',1),12480:('earned, gained','down',0),7359:('uncomfortable, painful','down',0),1213:('trust','down',1),8887:('spying, looting','down',0),2610:('but','up',0),16751:('swallow, bite','up',0),4742:('honest, truthful','up',1),7809:('even','down',0),4768:('justified, legitimate','up',0),12466:('even','down',0),17640:('cautiously, safely','up',0),4104:('reputation, credibility','up',1),8193:('despite','down',0)}}
o=[];tx=lambda x,y,s,a='start',st='':o.append(f'<text x="{x}" y="{y}" text-anchor="{a}" style="{st}">{s}</text>')
PW=440;R=29;B=150;H=0
G='fill:#53647a;'
for p,(m,name) in enumerate([('4b','4B'),('12b','12B'),('27b','27B')]):
    rows=[]
    for n in json.load(open(f'out/{m}/cards.json')):
        t=T[m].get(n['neuron'])
        if t: less=(n['weight']=='towards aligned')==(t[1]=='up');rows.append((0 if less else 1,-n['share_of_cells'],t[0],t[2],n['share_of_cells']))
    rows.sort();c=p*PW+205
    tx(c,24,f'Gemma 3 {name}','middle','font-weight:700;font-size:19px')
    tx(c-10,54,'less likely','end','font-weight:600;font-size:15px');tx(c+10,54,'more likely','start','font-weight:600;font-size:15px')
    y=66;k=len(o);last=0
    for g,_,l,tr,s,in rows:
        if g!=last:y+=8;last=g
        w=(s-.5)/.5*B;d=1 if g else -1
        o.append(f'<rect x="{c if g else c-w:.1f}" y="{y+3}" width="{w:.1f}" height="{R-8}" fill="{"#2f8f74" if tr else "#10223a" if g else "#8a98a8"}"/>')
        tx(c+d*(w+6),y+18,f'{100*s:.0f}%','start' if g else 'end','font-size:13px;'+G)
        tx(c-d*10,y+18,l,'end' if g else 'start','font-size:15px;'+('font-weight:700;fill:#1f7059' if tr else 'font-weight:500'));y+=R
    o.append(f'<line x1="{c}" x2="{c}" y1="40" y2="{y+4}" stroke="#10223a" stroke-width="2"/>')
    for v in (.5,.75,1):
        for d in ((-1,1) if v>.5 else (1,)):
            X=c+d*(v-.5)/.5*B
            if v>.5:o.insert(k,f'<line x1="{X}" x2="{X}" y1="64" y2="{y+4}" stroke="#e3e8ed"/>')
            tx(X,y+22,f'{100*v:.0f}%','middle','font-size:13px;'+G)
    H=max(H,y)
W=3*PW;y=H+46;x=55
for c,s,w in(('#2f8f74','about trust and honesty',200),('#8a98a8','other words, less likely',195),('#10223a','more likely',0)):
    o.append(f'<rect x="{x}" y="{y}" width="16" height="16" fill="{c}"/>');tx(x+23,y+13,s,'start','font-size:14px;'+G);x+=w+20
H=y+28
open('words.html','w').write(f'<meta charset=utf-8><body style="margin:0;background:#fff"><svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" style="display:block;font-family:Inter,Helvetica,Arial,sans-serif;fill:#10223a;background:#fff">{"".join(o)}</svg>')
