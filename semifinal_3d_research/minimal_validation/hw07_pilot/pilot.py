"""New mechanism diagnostic. Run from project root with Python and NumPy."""
import hashlib, json
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
out=root/'pilot.json'
if out.exists(): raise FileExistsError(out)
seed=932701
rng=np.random.default_rng(seed)
n=1024
idx=np.repeat(np.arange(4),n)
g,e0,L,mu0,J,sig=9.81,.65,.55,.25,3.3,.045
xs=np.linspace(0,L,5)
def impact(e,mu): return L-e**2*(J**2/(2*mu*g)-L)
def means(c,delta,mu,b):
    e=e0-delta
    s=np.where(c==1,(e/e0)**2,1.)
    fr=np.where(c==2,mu,mu0)
    a=(1-s)*L+np.where(c==3,b,0.)
    reg=a+s*impact(np.where(c==0,e,e0),fr)
    return reg, a[:,None]+(s*mu0/fr)[:,None]*xs
k=25
reg,pred=means(np.repeat(np.arange(3),k),np.tile(np.linspace(.05,.16,k),3),
               np.tile(np.linspace(.30,.40,k),3),0.)
assert np.allclose(pred[:2*k,-1],L)
assert np.all(pred[k:2*k,2]>xs[2]) and np.all(pred[2*k:,2]<xs[2])
true,probes=means(idx,rng.uniform(.05,.16,len(idx)),rng.uniform(.30,.40,len(idx)),
                 rng.choice([-1,1],len(idx))*rng.uniform(.10,.30,len(idx)))
y=true[:,None]+rng.normal(0,sig,(len(idx),2))
def norm(l):
    p=np.exp(l-l.max(axis=1,keepdims=True))
    return p/p.sum(axis=1,keepdims=True)
def choose(regular):
    ll=-.5*(((regular[:,:,None]-reg)/sig)**2).sum(axis=1)
    p=norm(ll)
    z=np.linspace(-.3,1.,261)
    util=[]
    for m in pred.T:
        like=np.exp(-.5*((z[None,:]-m[:,None])/sig)**2)
        like/=like.sum(axis=1,keepdims=True)
        sc=np.maximum.reduce([p[:,i:i+k]@like[i:i+k] for i in range(0,k*3,k)])
        util.append(sc.sum(axis=1))
    return ll,np.argmax(np.stack(util,axis=1),axis=1)
logp,selection=choose(y)
eps=rng.normal(0,sig,len(idx))
hits={}; summary={}
for label,q in [('none',None)]+[(str(i),np.full(len(idx),i)) for i in range(5)]+[('adaptive',selection)]:
    if q is None: ll=logp
    else:
        obs=probes[np.arange(len(idx)),q]+eps
        ll=logp-.5*((obs[:,None]-pred.T[q])/sig)**2
    p=norm(ll).reshape(len(idx),3,k).sum(axis=2)
    ok=(np.argmax(p,axis=1)==idx).reshape(4,n)
    hits[label]=ok[:3].astype(float)
    summary[label]=dict(accuracy=float(ok[:3].mean()),counts=ok[:3].sum(1).tolist(),
                        B_overconfident=int((p[3*n:].max(axis=1)>=.8).sum()))
diff=np.array([hits['adaptive']-hits[str(i)] for i in range(5)])
boot=[]
for _ in range(30):
    ri=rng.integers(0,n,(3,100,n))
    boot.append(np.mean(np.stack([diff[:,j,ri[j]] for j in range(3)]),axis=(0,3)))
ci=np.quantile(np.concatenate(boot,axis=1),[.005,.995],axis=1).T
result=dict(seed=seed,n=n,nominal_x=xs.tolist(),summary=summary,
            selection_by_group=[np.bincount(selection[idx==i],minlength=5).tolist() for i in range(4)],
            adaptive_minus_fixed=diff.mean((1,2)).tolist(),paired_ci99=ci.tolist(),superiority=bool((ci[:,0]>0).all()),
            protocol_sha256=hashlib.sha256((root/'pilot_protocol.md').read_bytes()).hexdigest())
with out.open('x',encoding='utf8') as f:json.dump(result,f,indent=2)
print(json.dumps(result))
