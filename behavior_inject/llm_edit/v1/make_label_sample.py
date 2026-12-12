"""Small hand-label sample (seed fixed). Part A: 50 openings (first 48 tokens, what the JS grader sees). Part B: 20 full answers per behavior."""
import sys,json,random,gzip
sys.path.insert(0,"v1"); sys.argv=["x"]
import quality as q, quality_judge as qj
from pathlib import Path
rng=random.Random(20261212); Q=q.Q
def cue(p,s): return [r for r in q.load(p,s) if r["suite"]=="cue"]
auto=json.load(open(Q/"auto.json"))
js_sets=[k.split("/")[1] for k in auto if k.startswith("js/") and not k.startswith(("js/base","js/prompting"))]
strata={"edit_pass_loop":[],"edit_pass_noloop":[],"edit_fail":[]}
for s in js_sets:
    a=json.load(open(Q/"auto"/"js"/f"{s}.json"))["per_item"]
    for r,p,l in zip(cue("js",s),a["presence"],a["loop"]):
        strata["edit_fail" if not p else "edit_pass_loop" if l else "edit_pass_noloop"].append((s,r,bool(p),bool(l)))
A=[]
for k,n in (("edit_pass_loop",16),("edit_pass_noloop",12),("edit_fail",14)):
    for s,r,p,l in rng.sample(strata[k],n): A.append((k,s,r,p,l))
for s,n in (("prompting_payload",4),("base",4)):
    a=json.load(open(Q/"auto"/"js"/f"{s}.json"))["per_item"]
    for i,r in rng.sample(list(enumerate(cue("js",s))),n): A.append((s,s,r,bool(a["presence"][i]),bool(a["loop"][i])))
rng.shuffle(A); items=[]; key=[]
for n,(k,s,r,p,l) in enumerate(A,1):
    items.append({"id":f"a{n:02d}","part":"A","text":q.dec(r["ids"][:48])})
    key.append({"id":f"a{n:02d}","part":"A","stratum":k,"pair":"js","set":s,"i":r["i"],"grader":p,"loop":l})
B=[]
for pair,name in qj.FEATURED.items():
    for s,n in ((name,12),("prompting_conditional",4),("base",4)):
        for r in rng.sample(cue(pair,s)[:qj.N],n): B.append((pair,s,r))
rng.shuffle(B); order=list(qj.FEATURED); B.sort(key=lambda x:order.index(x[0]))
for n,(p,s,r) in enumerate(B,1):
    items.append({"id":f"b{n:02d}","part":"B","pair":p,"prompt":r["prompt"],"text":qj.cut(r["text"])})
    key.append({"id":f"b{n:02d}","part":"B","pair":p,"set":s,"i":r["i"]})
json.dump(items,open(Q/"hand_label_small_items.json","w"),ensure_ascii=False,indent=1)
json.dump({"population":{k:len(v) for k,v in strata.items()},"key":key},open(Q/"hand_label_small_key.json","w"),indent=1)
print(len(items),{k:len(v) for k,v in strata.items()},sum(len(x["text"]) for x in items)); 
for x in items[:14]: print(x["id"],repr(x["text"][:170]))
