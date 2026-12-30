from pathlib import Path
import json,re,hashlib
R=Path('tasks/HW08_01')
P=Path('交付/HW08研究预览_01')
A=Path('tasks/HW08_独立验收_01')
def rd(x):return x.read_text(encoding='utf8')
def j(x):return json.loads(rd(x))
import sys
sys.path.insert(0,str((A/'corrected'/R).resolve()))
import world as W
d={}
for line in rd(A/'corrected'/R/'results/evaluate/episodes.jsonl').splitlines():
 a=json.loads(line)
 if a['method'] in ('adaptive','no_alarm_forced'): d[a['seed'],a['episode'],a['method']]=a
mu=W.L0-W.E0**2*(W.J0**2/(2*W.G*W.MU0)-W.L0)
def close(y,f=mu):return bool(abs(y-f)<=1.96*W.SIGMA)
out=[]
for seed in W.SEEDS['eval']:
 ep=W.sample_split(seed,128,W.GROUPS)
 for i in range(ep['n']):
  a=d[seed,i,'adaptive'];b=d[seed,i,'no_alarm_forced']
  x=a['action']
  assert x==b['action']
  triggered=a['alarm'] and (close(ep['y1'][i])!=close(ep['y2'][i])) and close(ep['y3'][i]) and (x==-1 or close(ep['probe_z'][i,x],W.X_PROBES[x]))
  if triggered:assert not a['executed']
  f=b if triggered else a
  out.append(dict(seed=seed,g=a['group'],episode=i,was=a['hit'],trigger=int(triggered),gain=int(f['hit'])-a['hit'],more_actions=int(f['executed'])-a['executed'],extra_wrong=int(triggered and b['executed'] and not b['hit'])))
def counts(rs):return {k:sum(r[k] for r in rs) for k in ['was','trigger','gain','more_actions','extra_wrong']}
o={g:counts([r for r in out if r['g']==g]) for g in W.GROUPS}
o['total']=counts(out)
print(o)
o['by_seed']={s:counts([r for r in out if r['seed']==s]) for s in W.SEEDS['eval']}
o['affected']=[r for r in out if r['trigger']]
with (A/'diagnostic.json').open('x',encoding='utf8') as f:json.dump(o,f,indent=2)
