"""Observable-only inference, event-based rollout, value of a measurement."""
import numpy as np
ACTIONS=np.linspace(.5,5.5,151)
SIG=np.array([.025,.018,.045])
TIMES=[.4,1.4]
TOL=[.055,.085]

def fit(samples):
    J,v,dt,v2,inc,out=samples
    def slope(x,y): return (x*y).sum(1)/(x*x).sum(1)
    return np.column_stack([slope(J,v),slope(dt,v-v2),slope(inc,out)])

def predict(C,j,wall,t):
    # hybrid inductive bias: constant braking and one instantaneous reflection.
    k,g,r=C.T[:,:,None]
    v=k*j
    if np.isfinite(wall):
        u=np.sqrt(np.maximum(0,v*v-2*g*wall))
        contact=2*wall/(v+u)
        hit=(u>0)&(contact<=t)
        h=np.clip(t-contact,0,r*u/g)
        after=wall-r*u*h+.5*g*h*h
    else:
        hit=False
        after=0.
    dt=np.minimum(t,v/g)
    return np.where(hit,after,v*dt-.5*g*dt**2),hit

def responses(C):
    return np.array([predict(C,j,l,t)[0][:,0] for j,l,t in
                     [(1.6,np.inf,20),(2.,np.inf,.3),(2.6,.55,20)]])

def shot(C,task):
    x,h=predict(C,ACTIONS,.9 if task else np.inf,TIMES[task])
    return np.where(h,x,np.inf) if task else x

def trajectory(C,j,task):
    return predict(C,j,.9 if task else np.inf,np.arange(61)/30)[0]

def posterior(logp):
    p=np.exp(logp-logp.max())
    return p/p.sum()

def bins(y,s):
    # approximate the Gaussian observation channel by 15 noisy output bins
    lo,hi=y.min()-3*s,y.max()+3*s
    z=np.linspace(lo,hi,15)[:,None]
    mid=(z[1:]+z[:-1])/2
    # exact Gaussian bin mass up to an erfc polynomial approximation
    x=(mid-y)/(s*np.sqrt(2))
    a=np.abs(x)
    t=1/(1+.3275911*a)
    erf=1-(((((1.061405429*t-1.453152027)*t)+1.421413741)*t-.284496736)*t+.254829592)*t*np.exp(-a*a)
    return np.diff(np.vstack([np.zeros(y.size),.5+.5*np.sign(x)*erf,np.ones(y.size)]),axis=0).clip(0,1)

def choose(mode,p,channels,scores):
    values=[]
    for K in channels:
        joint=K*p
        den=joint.sum(1,keepdims=True)
        if mode=='info':
            val=(joint*np.log((K+1e-30)/(den+1e-30))).sum()
        else:
            val=(joint@scores).max(1).sum()
        values.append(float(val))
    return int(values[1]>values[0])+1,values

def act(score,p):
    u=p@score
    best=np.flatnonzero(u>=u.max()-1e-11)
    return int(best[len(best)//2])

def physics_plan(readings,task,target):
    # Continuous physics baseline, fit unknown braking and impulse response
    # on the measured stopping-distance constraint, then fit restitution.
    d=max(.01,readings[0][0])
    k=np.linspace(.56,1.56,181)
    g=(1.6*k)**2/(2*d)
    e=np.linspace(.26,.995,181)
    error=((k-1/1.15)/.25)**2+((g-2.6)/.7)**2
    if readings[1]:
        dt=np.minimum(.30,2*k/g)
        error+=len(readings[1])*((2*k*dt-.5*g*dt**2-np.mean(readings[1]))/SIG[1])**2
    err=((e-.69)/.18)**2
    if readings[2]:
        far=d*(2.6/1.6)**2
        resp=np.where(far>.55,.55-e*e*(far-.55),far)
        err+=len(readings[2])*((resp-np.mean(readings[2]))/SIG[2])**2
    q=error.argmin()
    C=np.array([[k[q],g[q],e[err.argmin()]]])
    a=int(np.argmin(abs(shot(C,task)[0]-target)))
    return a,C
