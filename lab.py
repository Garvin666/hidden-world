"""Ground truth and instruments. No planner dependencies."""
import math
import numpy as np

def worlds(rng,n,outside=False):
    w=rng.uniform([.85,.19,.48],[1.45,.34,.90],(n,3))
    if outside:
        for i,row in enumerate(w):
            row[i%3]=rng.uniform(*(([(.67,.8),(.13,.17),(.32,.45)],
                                   [(1.5,1.65),(.36,.41),(.92,.98)])[i//3%2][i%3]))
    return w

def snippets(rng,n):
    """Group recordings by context, export no physical labels."""
    m,mu,e=worlds(rng,n).T[:,:,None]
    J=rng.uniform(.7,3,(n,12))
    v=J/m
    dt=rng.uniform(.02,.11,(n,12))
    incoming=rng.uniform(.4,3,(n,12))
    def sensor(y): return y+rng.normal(0,.004,y.shape)
    return J,sensor(v),dt,sensor(v-9.81*mu*dt),incoming,sensor(e*incoming)

def actual(w,j,wall,t):
    # Energy up to impact, then deceleration on the return leg.
    m,mu,e=w
    v=j/m
    g=9.81*mu
    d=v*v/(2*g)
    if d>wall:
        u=math.sqrt(2*g*(d-wall))
        hit=2*wall/(v+u)
        if t>=hit:
            remaining=max(0.,u*e-g*(t-hit))
            return wall-((u*e)**2-remaining**2)/(2*g),True
    return d-max(0.,v-g*t)**2/(2*g),False

def instruments(w,rng):
    settings=[(1.6,math.inf,20,.025),(2.,math.inf,.3,.018),(2.6,.55,20,.045)]
    return [actual(w,j,l,t)[0]+rng.normal(0,s,2) for j,l,t,s in settings]

def trace(w,j,task):
    return np.array([actual(w,j,.9 if task else math.inf,k/30)[0] for k in range(61)])
