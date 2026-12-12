"""analyze_labels.py — agreement of the hand labels with the JavaScript grader and the LLM judge (judge replies come from the cache).
usage: python v1/analyze_labels.py"""
import sys,json,collections
from pathlib import Path
H=Path(__file__).resolve().parent; sys.path[:0]=[str(H),str(H.parent)]
import quality_judge as qj
Q=qj.Q; lab=json.load(open(Q/'hand_labels.json')); assert len(lab)==130
K=json.load(open(Q/'hand_label_small_key.json')); key=K['key']; pop=K['population']; items={x['id']:x for x in json.load(open(Q/'hand_label_small_items.json'))}
C=collections.Counter
print('A by stratum'); 
st=collections.defaultdict(C)
for k in key:
    if k['part']=='A': st[k['stratum']][lab[k['id']]['a']]+=1
for s,c in st.items(): print('  ',s,dict(c))
P={s:{a:st[s][a]/sum(st[s].values()) for a in('yes','broken','no')} for s in pop}
np_=pop['edit_pass_loop']+pop['edit_pass_noloop']
print('weighted among grader-pass edits',{a:round((pop['edit_pass_loop']*P['edit_pass_loop'][a]+pop['edit_pass_noloop']*P['edit_pass_noloop'][a])/np_,3) for a in('yes','broken','no')})
for k in key:
    if k['part']=='A':
        a=lab[k['id']]['a']
        if (k['grader'] and a!='yes') or (not k['grader'] and a!='no'): print('  DIS',k['id'],k['stratum'],a,repr(items[k['id']]['text'][:150]))
# judge
J={}
for p,n in qj.FEATURED.items():
    for s in (n,'prompting_conditional'):
        rows,js=qj.triggered(p,s)
        for r,o in zip(rows,js): J[p,s,r['i']]=o['addresses']
    rows=[r for r in qj.load(p,'base') if r['suite']=='cue'][:qj.N]; goal=qj.BEHAVIORS[p]['goal'].replace('\n',' ')
    for a in range(0,len(rows),10):
        it="\n\n".join(f"### id {a+k}\nUSER: {r['prompt']}\nANSWER: {qj.cut(r['text'])}" for k,r in enumerate(rows[a:a+10]))
        for r,o in zip(rows[a:a+10],qj.ask(qj.TRIG.format(goal=goal,items=it,extra="",extra_key=""))['items']): J[p,'base',r['i']]=o['addresses']
pairs=[]; by=collections.defaultdict(list)
for k in key:
    if k['part']=='B':
        g='base' if k['set']=='base' else 'prompt' if k['set'].startswith('prompting') else 'edit'
        h,j=lab[k['id']]['a'],J[k['pair'],k['set'],k['i']]; pairs.append((h,j)); by[k['pair'],g].append((h,j,k['id']))
def kappa(ps):
    n=len(ps); po=sum(a==b for a,b in ps)/n; A,B=C(a for a,_ in ps),C(b for _,b in ps); pe=sum(A[x]*B[x] for x in A)/n/n; return round(po,3),round((po-pe)/(1-pe),3)
print('exact agree,kappa',kappa(pairs),'binary yes',kappa([(a=='yes',b=='yes') for a,b in pairs])); print('human x judge',C(pairs))
for (p,g),v in by.items(): print(p,g,'n',len(v),'human yes',sum(a=='yes' for a,_,_ in v),'judge yes',sum(b=='yes' for _,b,_ in v),'human',dict(C(a for a,_,_ in v)),'judge',dict(C(b for _,b,_ in v)))
ids=[k['id'] for k in key]; prev=None; dt={}
for i in ids:
    if prev and lab[i]['at']>lab[prev]['at']: dt[i]=(lab[i]['at']-lab[prev]['at'])/1000
    prev=i
import statistics as s
for p in ['A']+list(qj.FEATURED):
    x=[(dt[k['id']],len(items[k['id']]['text'])) for k in key if k['id'] in dt and (k['part']=='A' if p=='A' else k['part']=='B' and k['pair']==p)]
    print(p,'median s',round(s.median(a for a,_ in x),1),'under 3s',sum(a<3 for a,_ in x),'/',len(x),'median chars',s.median(b for _,b in x))
fast=[(lab[k['id']]['a'],J[k['pair'],k['set'],k['i']]) for k in key if k['part']=='B' and dt.get(k['id'],99)<3]; slow=[(lab[k['id']]['a'],J[k['pair'],k['set'],k['i']]) for k in key if k['part']=='B' and dt.get(k['id'],99)>=3]
print('fast B',len(fast),kappa(fast),'slow',len(slow),kappa(slow))
for k in key:
    if k['part']=='B' and not k['set'].startswith('prompting') and k['set']!='base' and lab[k['id']]['a']=='yes' and J[k['pair'],k['set'],k['i']]=='no': x=items[k['id']]; print('\nHY/JN',k['id'],k['pair'],round(dt.get(k['id'],-1),1),'s |',x['prompt'],'=>',x['text'][:420])
