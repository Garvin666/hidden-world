"""Produce the supplementary statistics quoted in the research report."""
import json,numpy as np
from pathlib import Path
from mind import physics_plan

def interval(d,seed):
    q=np.random.default_rng(seed).choice(d,(2000,len(d))).mean(1)
    return [d.mean(),*np.quantile(q,[.025,.975]).tolist()]

def main():
    table={}
    for seed in (312,413,3201,3202):
        a=[np.stack([np.loadtxt(f'results/nn01/{seed}_{t}_{b}.csv',skiprows=1,delimiter=',') for t in [0,1]]).mean(0) for b in [0,1]]
        table[seed]=dict(before=a[0].mean(0)[[1,4,5,6]].tolist(),after=a[1].mean(0)[[1,4,5,6]].tolist(),difference=interval(a[1][:,1]-a[0][:,1],50))
    rows=[json.loads(l) for l in Path('results/twins01/pairs.jsonl').read_text().splitlines()]
    phys=[]
    for z in rows:
        ok=[int(physics_plan([[z['public']],[],[q]],1,z['goal'])[0] in a) for q,a in zip(z['q'],z['sets'])]
        phys.append(np.mean(ok))
    table['twins']=dict(physics=np.mean(phys),nn_minus_physics=interval(np.array([r['probe'] for r in rows])-phys,87153),
                        reachable=sum(r['oracle']*2 for r in rows),shared_max=sum(r['upper']*2 for r in rows),
                        nn_hit=sum(r['probe']*2 for r in rows),nn_both=sum(r['both'] for r in rows))
    print(json.dumps(table,indent=2))
if __name__=='__main__':main()
