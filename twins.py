"""HW-03. Score disjoint action sets only after committing the network's actions."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import json,sys,numpy as np
from neural import rollout
from mind import ACTIONS
import lab
from experiment import evaluate

def choose(P,d,q,goal):
    y=rollout(P,d,q,ACTIONS)
    return int(np.argmin(abs(y[:,41]-goal)+10*(y[:,60]<.5)))

def bound(a,b):
    return int(bool(a|b))+int(bool(a&b))

def main(out):
    out.mkdir(parents=True,exist_ok=False)
    rng=np.random.default_rng(87152)
    models=[]
    for b in [0,1]:
        z=np.load(f'results/nn01/task1_probe{b}.npz')
        models.append([z[k] for k in z.files])
    rows=[]
    for i in range(512):
        m,mu,goal=rng.uniform([.85,.19,.25],[1.45,.34,.76])
        w=[(m,mu,e) for e in [.52,.82]]
        d=lab.actual(w[0],1.6,np.inf,20)[0]+rng.normal(0,.025)
        eps=rng.normal(0,.045)
        q=[lab.actual(a,2.6,.55,20)[0]+eps for a in w]
        common=choose(models[0],d,0,goal)
        probes=[choose(models[1],d,y,goal) for y in q]
        a,b=[{j for j,v in enumerate(ACTIONS) if evaluate(s,v,1,goal)[0]} for s in w]
        ok=[int(probes[0] in a),int(probes[1] in b)]
        row=dict(i=i,mass=m,mu=mu,goal=goal,public=d,q=q,prior_id=common,probe_ids=probes,
                 sets=[sorted(a),sorted(b)],upper=bound(a,b)/2,oracle=(int(bool(a))+int(bool(b)))/2,
                 prior=((common in a)+(common in b))/2,probe=sum(ok)/2,both=int(all(ok)),
                 hard=bool(a and b and not a&b))
        rows.append(row)
    (out/'pairs.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    report={}
    for name,g in [('all',rows),('hard',[r for r in rows if r['hard']])]:
        v=np.array([r['probe']-r['upper'] for r in g])
        boots=np.random.default_rng(87153).choice(v,(2000,len(v))).mean(1)
        report[name]=dict(n=len(g),**{k:np.mean([r[k] for r in g]) for k in ('upper','oracle','prior','probe','both')},
                          delta=v.mean(),ci=np.quantile(boots,[.025,.975]).tolist())
    print(report)
    (out/'summary.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':main(Path(sys.argv[1]))
