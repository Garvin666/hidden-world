"""Exploratory HW-02. Direct action-conditioned neural forecasting, no analytic rollout at inference."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
from pathlib import Path
import time,json,sys
from experiment import trials,evaluate
import lab
from mind import ACTIONS

def data(r,n,t):
    w=lab.worlds(r,n)
    j=r.uniform(.5,5.5,n)
    train=[]; y=[]
    for z,q in zip(w,j):
        o=lab.instruments(z,r)
        train.append([o[0][0],o[t+1][0],q])
        xy=lab.trace(z,q,t)[1:]
        hit=lab.actual(z,q,.9 if t else np.inf,1.4)[1]
        y.append([*xy,float(hit)])
    return np.array(train),np.array(y)

def forward(x,P):
    a=np.tanh(x@P[0]+P[1])
    h=np.tanh(a@P[2]+P[3])
    return a,h,h@P[4]+P[5]

def train(X,Y,r,extra):
    # Y comprises the next 60 sample positions and a wall-contact indicator.
    x=X.copy()
    if not extra:x[:,1]=0
    mu=x.mean(0);sd=x.std(0).clip(.001)
    x=((x-mu)/sd).astype('f')
    scale=np.maximum(Y.std(0),.05)
    scale[[11,41]]*=.30
    scale[60]=.08
    y=((Y-Y.mean(0))/scale).astype('f')
    P=[]
    for a,b in [(3,64),(64,64),(64,61)]:
        P.extend([r.normal(0,1/np.sqrt(a),(a,b)).astype('f'),np.zeros(b,'f')])
    m=[np.zeros_like(p) for p in P];v=[u.copy() for u in m]
    k=0
    for epoch in range(48):
        lr=.003*(1-epoch/53)
        ids=r.permutation(len(x))
        for i in range(0,len(x),256):
            k+=1
            ii=ids[i:i+256]
            a,h,yhat=forward(x[ii],P)
            d=(yhat-y[ii])/len(ii)
            e=(d@P[4].T)*(1-h*h)
            f=(e@P[2].T)*(1-a*a)
            for l,g in enumerate([x[ii].T@f,f.sum(0),a.T@e,e.sum(0),h.T@d,d.sum(0)]):
                m[l]=.9*m[l]+.1*g
                v[l]=.999*v[l]+.001*g*g
                P[l]-=lr*(m[l]/(1-.9**k))/(np.sqrt(v[l]/(1-.999**k))+1e-8)
    return [mu,sd,Y.mean(0),scale,*P]

def rollout(weights,public,probe,js):
    mu,sd,center,scale,*P=weights
    x=np.column_stack([np.full(len(js),public),np.full(len(js),probe),js])
    return forward((x-mu)/sd,P)[2]*scale+center

def bench(out):
    out.mkdir(parents=True,exist_ok=False)
    report={};t0=time.perf_counter()
    for t in [0,1]:
        X,Y=data(np.random.default_rng(720+t),24576,t)
        for b in [0,1]:
            weights=train(X,Y,np.random.default_rng(740+t),b)
            np.savez(out/f'task{t}_probe{b}.npz',*weights)
            print('fit',t,b,round(time.perf_counter()-t0,2),flush=True)
            for stress,seed,n in [(False,312,512),(True,413,192),(False,3201,512),(True,3202,192)]:
                tag=f'{seed}_{t}_{b}'
                stats=[]
                for i,w,obs,targets,_ in trials(seed,n,stress):
                    q=rollout(weights,obs[0][0],obs[t+1][0] if b else 0.,np.r_[ACTIONS,2.4])
                    err=abs(q[:-1,[11,41][t]]-targets[t])
                    if t:err+=10*(q[:-1,-1]<.5)
                    a=int(err.argmin())
                    suc,x=evaluate(w,ACTIONS[a],t,targets[t])
                    common=abs(q[-1,[9,29,59]]-lab.trace(w,2.4,t)[[10,30,60]])
                    stats.append([i,suc,ACTIONS[a],abs(x-targets[t]),*common])
                np.savetxt(out/(tag+'.csv'),stats,delimiter=',',header='world,success,impulse,absolute_error,mae10,mae30,mae60',comments='')
                report[tag]=np.mean(stats,0).tolist()[1:]
    report['seconds']=time.perf_counter()-t0
    (out/'summary.json').write_text(json.dumps(report,indent=2))

if __name__=='__main__':bench(Path(sys.argv[1]))
