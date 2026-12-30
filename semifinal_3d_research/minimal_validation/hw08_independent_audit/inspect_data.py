from pathlib import Path
import json,re,hashlib
R=Path('tasks/HW08_01')
P=Path('交付/HW08研究预览_01')
A=Path('tasks/HW08_独立验收_01')
def rd(x):return x.read_text(encoding='utf8')
def j(x):return json.loads(rd(x))
import numpy as np,sys
from collections import Counter,defaultdict
sys.path.insert(0,str(R.resolve()))
import world as W
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def save(v):
 with (A/'independent.json').open('w',encoding='utf8') as f: json.dump(v,f,ensure_ascii=False,indent=2)
def load(root):
 od=root/'results/evaluate'
 d=defaultdict(dict)
 for s in rd(od/'episodes.jsonl').splitlines():
  a=json.loads(s)
  k=(a['seed'],a['episode'])
  assert k not in d[a['method']] and a['action'] in range(-1,5) and a['probe_used']==(a['action']!=-1)
  d[a['method']][k]=a
 assert len(d)==20 and all(len(m)==2688 for m in d.values())
 return d
def count(rows):
 return dict(n=len(rows),hit=sum(a['hit'] for a in rows),paused=sum(a['paused'] for a in rows),alarm=sum(a['alarm'] for a in rows),pre_alarm=sum(a['a0']>a['threshold'] for a in rows if a['threshold'] is not None),revision=sum(a['revision'] for a in rows),used=sum(a['probe_used'] for a in rows),hc_raw_exec=sum(a['executed'] and a['conf_max']>=.8 for a in rows),hc_actual_exec=sum(a['executed'] and a['conf_exec']>=.8 for a in rows),bad_exec=sum(a['executed'] and not a['hit'] for a in rows))
E=R/'results/evaluate'
hashes={}
for f in ['episodes.jsonl','adaptive_selections.jsonl']:
 hashes[f]=sha(E/f)
 assert hashes[f]==sha(A/'original'/E/f)
for row in rd(P/'SHA256SUMS.txt').splitlines():
 h,f=row.split('  ')
 hashes[f]=sha(P/f)
 assert h==hashes[f]
sel={(a['seed'],a['episode']):a for a in map(json.loads,rd(E/'adaptive_selections.jsonl').splitlines())}
out=dict(hashes=hashes)
old=load(R)
fix=load(A/'corrected'/R)
for tag,d in [('old',old),('fix',fix)]:
 ada=d['adaptive']
 assert all(ada[k]['action']==v['xstar'] for k,v in sel.items())
 info=out[tag]=dict(methods={m:count(list(sub.values())) for m,sub in d.items()})
 gr=info['groups']={}
 for g in W.GROUPS:
  ks=[k for k in ada if ada[k]['group']==g]
  assert len(ks)==384
  gr[g]={m:count([d[m][k] for k in ks]) for m in ['adaptive','pure_d','no_alarm_forced','extended_bma','skip','fixed_2']}
  gr[g]['adaptive']['would_hit_no_alarm']=sum(ada[k]['paused'] and d['no_alarm_forced'][k]['hit'] for k in ks)
  gr[g]['motive']=dict(Counter(sel[k]['motivation'] for k in ks))
  gr[g]['pre_decided_Q']=sum(sel[k]['motivation']=='质疑' and ada[k]['a0']>ada[k]['threshold'] for k in ks)
 def paired(ks,m='pure_d'):
  return dict(n=len(ks),win=sum(ada[k]['hit'] and not d[m][k]['hit'] for k in ks),loss=sum(not ada[k]['hit'] and d[m][k]['hit'] for k in ks),different_probe=sum(ada[k]['action']!=d[m][k]['action'] for k in ks),different_action=sum(ada[k]['J']!=d[m][k]['J'] for k in ks),locked=sum(ada[k]['a0']>ada[k]['threshold'] for k in ks),alarms=sum(ada[k]['alarm'] for k in ks))
 info['motives']={m:paired([k for k in sel if sel[k]['motivation']==m]) for m in sorted(set(s['motivation'] for s in sel.values()))}
 info['total']=paired(list(sel))
 info['contested']=paired([k for k in sel if sel[k]['contested']])
 info['changes']={f:sum(old['adaptive'][k][f]!=ada[k][f] for k in ada) for f in ('J','action','hit','map_exec','conf_exec','alarm')}
 ctl=['pure_d','fixed_w_0','strong_action','shuffled_w']
 dif=np.array([[int(ada[k]['hit'])-int(d[c][k]['hit']) for c in ctl] for k in sorted(ada)]).reshape(21,128,4)
 rng=np.random.default_rng(1081001)
 bs=np.zeros((5000,4))
 for row in dif:bs+=row[rng.integers(128,size=(5000,128))].sum(axis=1)
 info['comparisons']={c:dict(pp=float(dif[:,:,i].mean()*100),ci=np.quantile(bs[:,i]/26.88,[.00625,.99375]).tolist(),published=j((R if tag=='old' else A/'corrected'/R)/'results/evaluate/paired.json')['adaptive_vs'][c]) for i,c in enumerate(ctl)}
 info['scenes']={}
 for scene in j(R/'view/scenes.json')['scenes'][:7]:
  k=tuple(map(int,scene['id'][1:].split('-')))
  row=ada[k]
  check={z:row[z] for z in ['group','J','alarm','executed','hit','action','map_exec','conf_exec']}
  if tag=='old':
   b=scene['future']['branches'][str(row['action'])]
   assert all(b[z]==v for z,v in check.items() if z!='group')
  info['scenes'][scene['id']]=check
 print(tag,info['methods']['adaptive'],info['total'],info['motives']['质疑'],info['changes'])
 print({g:[v['adaptive'][f] for f in ['hit','alarm','pre_alarm','would_hit_no_alarm','hc_raw_exec','hc_actual_exec']]+[v['pure_d']['hc_raw_exec'],v['pre_decided_Q']] for g,v in gr.items()})
 print({m:v['hit'] for m,v in info['methods'].items()})
print('scenes changes',[(k,v['hit'],out['fix']['scenes'][k]['hit'],v['J'],out['fix']['scenes'][k]['J']) for k,v in out['old']['scenes'].items()])
save(out)
