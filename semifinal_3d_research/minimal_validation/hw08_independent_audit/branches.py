from pathlib import Path
import json,re,hashlib
R=Path('tasks/HW08_01')
P=Path('交付/HW08研究预览_01')
A=Path('tasks/HW08_独立验收_01')
def rd(x):return x.read_text(encoding='utf8')
def j(x):return json.loads(rd(x))
import sys, numpy as np
tag=sys.argv[1]
here=A/tag/R
sys.path.insert(0,str(here.resolve()))
import world as W,policy as pol,run as run
od=here/'results/evaluate'
sel={(a['seed'],a['episode']):a for a in map(json.loads,rd(od/'adaptive_selections.jsonl').splitlines())}
cal=j(here/'results/calibration.json')
thr,gate=run.get_thresholds(cal,'adaptive')
scenes={s['id']:s for s in j(R/'view/scenes.json')['scenes'] if s['kind']=='episode'}
rows=[];branches=[]; maxerr=0.; perr=0.;prob_diff=[];checks=0
for seed in W.SEEDS['eval']:
 ep=W.sample_split(seed,128,W.GROUPS)
 fits=run.compute_fits(ep,need_ext=False)
 model=fits['m']
 ok={'library':pol.build_ok_table(model,ep)}
 n=ep['n']
 hits=[]; acts=[]; alarms=[]; conf=[]
 for x in range(-1,5):
  ix=np.full(n,x,dtype=int)
  res=run.execute_method(ep,fits,'adaptive',ix,thr,a0_gate=gate,ok_tables=ok)
  t=res['traj']
  lp=t['logp1']-.5*((ep['y3'][:,None]-model['f_reg'][None,:])/W.SIGMA)**2
  pp=pol.softmax_rows(lp)
  maxerr=max(maxerr,float(abs(pp-t['p2']).max()))
  cp=pol.class_posteriors(model,res['dec']['p_exec']).max(axis=1)
  hits.append(res['hit']);acts.append(np.where(res['executed'],res['best'],-1));alarms.append(res['dec']['alarm']);conf.append(cp)
  for i in range(n):
   name=f'E{seed}-{i}'
   if name in scenes:
    b=scenes[name]['future']['branches'][str(x)]
    pred=dict(hit=bool(res['hit'][i]),executed=bool(res['executed'][i]),alarm=bool(res['dec']['alarm'][i]),J=round(float(res['J'][i]),6) if res['executed'][i] else None,conf_exec=round(float(cp[i]),6))
    delta=[k for k in pred if pred[k]!=b[k]]
    if tag=='original':assert not delta,(name,x,delta)
    branches.append(dict(id=name,x=x,changed=delta,**pred))
 hits,acts,alarms,conf=[np.stack(z,axis=1) for z in [hits,acts,alarms,conf]]
 for i in range(n):
  a=sel[seed,i]
  p=a['xstar']+1
  q=a['xQ']+1;d=a['xD']+1
  assert a['hit']==hits[i,p]
  if a['a0']>thr:assert all(alarms[i])
  rows.append(dict(key=f'{seed}-{i}',group=a['group'],mot=a['motivation'],hit=bool(hits[i,p]),couldhit=bool(any(hits[i])),different_hit=bool(hits[i].min()!=hits[i].max()),different_act=bool(acts[i].min()!=acts[i].max()),locked=a['a0']>thr,paid_locked=a['a0']>thr and p>0,qwin=bool(hits[i,q]>hits[i,d]),qloss=bool(hits[i,d]>hits[i,q]),alarm_change=bool(alarms[i,d]!=alarms[i,q]),q_alarm=bool(alarms[i,q]),d_alarm=bool(alarms[i,d]), qact=bool(acts[i,d]!=acts[i,q]),d_action_win=bool(hits[i,p]>hits[i,d]),d_action_loss=bool(hits[i,p]<hits[i,d])))
def stats(rs):
 return dict(n=len(rs),**{k:sum(v[k] for v in rs) for k in rows[0] if type(rows[0][k])==bool})
report={'tag':tag,'threshold':thr,'max_abs_parameter_posterior_error':maxerr,'total':stats(rows),'motives':{m:stats([r for r in rows if r['mot']==m]) for m in sorted(set(r['mot'] for r in rows))},'groups':{g:stats([r for r in rows if r['group']==g]) for g in W.GROUPS},'web_branches':branches}
print(tag,maxerr,len(branches),report['total'],report['motives']['质疑'])
print('Q vs D',[r['key'] for r in rows if r['mot']=='质疑' and r['qwin']][:4],[r['key'] for r in rows if r['mot']=='质疑' and r['qloss']][:4])
(A/(tag+'-branches.json')).write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
