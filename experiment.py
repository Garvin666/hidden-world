"""Reproducible prototype. Run python -B experiment.py results/v1"""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'): os.environ[key]='1'
import sys, time, json, hashlib, platform, itertools
from pathlib import Path
import numpy as np
import lab, mind as M

def trials(seed,n,stress=False):
    rng=np.random.default_rng(seed)
    for i,w in enumerate(lab.worlds(rng,n,stress)):
        obs=lab.instruments(w,rng)
        targets=rng.uniform([.42,.25],[.88,.76])
        random_seq=rng.integers(1,3,2)
        yield i,w,obs,targets,random_seq.tolist()

def prior(y,C,R):
    lp=-.5*((R[0]-y)/M.SIG[0])**2
    ids=np.argpartition(-lp,127)[:128]
    return C[ids],R[:,ids],lp[ids]

def update(lp,R,kind,y):
    return lp-.5*((R[kind]-y)/M.SIG[kind])**2

def decision(R,lp,channels,score,mode,b,obs,seq):
    readings=[[float(obs[0][0])],[],[]]
    probes=[];values=[]
    for i in range(b):
        if mode in ('task','info'):
            a,val=M.choose(mode,M.posterior(lp),channels,score)
            values.append(val)
        else:
            a=int(seq[i])
        y=obs[a][len(readings[a])]
        readings[a].append(float(y));probes.append(a)
        lp=update(lp,R,a,y)
    p=M.posterior(lp)
    return M.act(score,p),p,probes,readings,values

def evaluate(w,j,task,target):
    x,h=lab.actual(w,j,.9 if task else np.inf,M.TIMES[task])
    return int(abs(x-target)<=M.TOL[task] and (not task or h)),x

def tune(C,R):
    counts={}
    for _,w,obs,targets,_ in trials(212,192):
        c,r,lp=prior(obs[0][0],C,R)
        for t,tg in enumerate(targets):
            score=(abs(M.shot(c,t)-tg)<=M.TOL[t]).astype(float)
            for b in (1,2):
                for seq in itertools.combinations_with_replacement([1,2],b):
                    a=decision(r,lp,None,score,'fixed',b,obs,seq)[0]
                    key=(t,b,seq)
                    counts[key]=counts.get(key,0)+evaluate(w,M.ACTIONS[a],t,tg)[0]
    best={(t,b):max(itertools.combinations_with_replacement([1,2],b),
                     key=lambda s:counts[t,b,s]) for t in (0,1) for b in (1,2)}
    return best,counts

def run(C,R,policy,n,seed,stress,fh):
    rows=[]; examples={}
    for i,w,obs,targets,randseq in trials(seed,n,stress):
        c,r,lp=prior(obs[0][0],C,R)
        channels=[M.bins(r[k],M.SIG[k]) for k in (1,2)]
        for t,tg in enumerate(targets):
            scores=(abs(M.shot(c,t)-tg)<=M.TOL[t]).astype(float)
            cmds=[('prior',0),('oracle',0)]+[(mode,b) for b in (1,2) for mode in ('fixed','random','info','task','physics')]
            truth_ref=lab.trace(w,2.4,t)
            snapshot={}
            for mode,b in cmds:
                start=time.perf_counter()
                if mode=='oracle':
                    options=[lab.actual(w,j,.9 if t else np.inf,M.TIMES[t]) for j in M.ACTIONS]
                    a=int(np.argmin([abs(x-tg) if h or not t else np.inf for x,h in options]))
                    probes=[];read=[];vals=[]
                    pred=lab.trace(w,M.ACTIONS[a],t);ref=truth_ref
                else:
                    seq=randseq if mode=='random' else policy.get((t,b),())
                    a,p,probes,read,vals=decision(r,lp,channels,scores,mode,b,obs,seq)
                    if mode=='physics':
                        a,point=M.physics_plan(read,t,tg)
                        pred=M.trajectory(point,M.ACTIONS[a],t)[0]
                        ref=M.trajectory(point,2.4,t)[0]
                    else:
                        pred=p@M.trajectory(c,M.ACTIONS[a],t)
                        ref=p@M.trajectory(c,2.4,t)
                ms=(time.perf_counter()-start)*1000
                j=M.ACTIONS[a]
                success,x=evaluate(w,j,t,tg)
                path=lab.trace(w,j,t)
                row=dict(id=i,task=t,mode=mode,b=b,goal=tg,j=j,hit=success,x=x,
                         error=abs(x-tg),ms=ms,probes=probes,obs=read,values=vals,
                         mae=abs(pred-path)[[10,30,60]].tolist(),
                         common=abs(ref-truth_ref)[[10,30,60]].tolist())
                rows.append(row)
                fh.write(json.dumps(row,separators=(',',':'))+'\n')
                if mode=='task' and b==1 or mode in ('prior','fixed') and b<=1:
                    snapshot[mode]=dict(**row,plan=pred.tolist(),real=path.tolist())
            kind='win' if snapshot['task']['hit'] and not snapshot['prior']['hit'] else 'miss' if not snapshot['task']['hit'] else 'other'
            key=str(t)+'_'+kind
            if key not in examples:
                examples[key]={'world':w.tolist(),'cases':snapshot}
    return rows,examples

def summarize(rows,n):
    metrics={};paired={}
    for mode,b in sorted(set((q['mode'],q['b']) for q in rows)):
        z=[q for q in rows if (q['mode'],q['b'])==(mode,b)]
        assert len(z)==2*n
        tag=mode+str(b)
        mat=np.array([q['hit'] for q in z]).reshape(n,2)
        metrics[tag]=dict(success=mat.mean(),by_task=mat.mean(0).tolist(),err=float(np.mean([q['error'] for q in z])),
                          mae=np.mean([q['mae'] for q in z],0).tolist(),
                          common=np.mean([q['common'] for q in z],0).tolist(),
                          p95_ms=float(np.percentile([q['ms'] for q in z],95)),
                          T_first=[float(np.mean([q['probes'][0]==1 for q in z if q['task']==t])) for t in (0,1)] if b else [])
        paired[tag]=mat.mean(1)
    sample=np.random.default_rng(119).integers(0,n,(2000,n))
    differences={}
    for b in ('1','2'):
        for control in ('prior0','random'+b,'fixed'+b,'info'+b,'physics'+b,'oracle0'):
            key='task'+b
            v=paired[key]-paired[control]
            differences[key+'-'+control]=[v.mean(),*np.quantile(v[sample].mean(1),[.025,.975]).tolist()]
    return dict(n=n,metrics=metrics,delta=differences)

def main(out):
    out.mkdir(parents=True,exist_ok=False)
    t0=time.perf_counter()
    C=M.fit(lab.snippets(np.random.default_rng(101),3072))
    R=M.responses(C)
    np.save(out/'trained.npy',C)
    policy,counts=tune(C,R)
    report=dict(environment=[platform.python_version(),np.__version__],tuning={str(k):v for k,v in counts.items()},
                fixed={str(k):list(v) for k,v in policy.items()},
                sha256={k:hashlib.sha256(Path(k).read_bytes()).hexdigest() for k in
                        ('protocol.md','mind.py','lab.py','experiment.py')})
    for name,seed,n in [('heldout',312,512),('stress',413,192)]:
        with (out/(name+'.jsonl')).open('x',encoding='utf8') as f:
            rows,examples=run(C,R,policy,n,seed,name=='stress',f)
        report[name]=summarize(rows,n)
        (out/(name+'_cases.json')).write_text(json.dumps(examples,indent=2))
        print(name,report[name]['delta'],flush=True)
    report['seconds']=time.perf_counter()-t0
    (out/'metrics.json').write_text(json.dumps(report,indent=2),encoding='utf8')

if __name__=='__main__': main(Path(sys.argv[1]))
