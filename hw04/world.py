"""Ground truth, only for instrument simulation and retrospective scoring."""
import hashlib
import json
import math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT/'hw04/protocol.json').read_text('utf8'))
J = np.array(CFG['impulses'])
A = np.linspace(.5, 5.5, 151)
KNOWN = tuple((c, w, 'linear', .65, .45) for c, w in CFG['curve'])


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def output(name):
    path = ROOT/'results'/name
    if (Path.cwd().resolve() != ROOT or not name.startswith('hw04_') or
            Path(name).name != name or path.resolve().parent != ROOT/'results'):
        raise ValueError('project output required')
    path.mkdir(exist_ok=False)
    return path


def dump(path, obj):
    with path.open('x', encoding='utf8') as f:
        json.dump(obj, f, indent=2, allow_nan=False, ensure_ascii=False, default=lambda x: x.tolist())


def restitution(u, law):
    c, w, family, hi, lo = law
    if w <= 0 or not 0 <= lo <= hi <= 1:
        raise ValueError('law')
    if family == 'linear':
        fraction = np.clip(.5+(u-c)/w, 0, 1)
    elif family == 'smooth':
        fraction = 1/(1+np.exp(-np.clip(4*(u-c)/w, -700, 700)))
    elif family == 'constant':
        return np.full_like(u, hi)
    else:
        raise ValueError('family')
    return hi - (hi-lo)*fraction


def motion(m, mu, law, impulse, wall, t):
    js = np.atleast_1d(np.asarray(impulse, dtype=float))
    if (min(m, mu, wall) <= 0 or t < 0 or not np.isfinite([m, mu, t]).all()
            or np.isnan(wall) or not np.isfinite(js).all() or (js <= 0).any()):
        raise ValueError('physical parameters')
    v, g = js/m, 9.81*mu
    d = v**2/(2*g)
    u = np.sqrt(np.maximum(0, 2*g*(d-wall)))
    contact = np.where(d > wall, 2*wall/(v+u), np.inf)
    hit = contact <= t
    x = d - np.maximum(0, v-g*t)**2/(2*g)
    if hit.any():
        r = u[hit]*restitution(u[hit], law)
        residual = np.maximum(0, r-g*(t-contact[hit]))
        x[hit] = wall-(r**2-residual**2)/(2*g)
    return x, hit, u, contact


def read(x, noise, extent=None):
    y = x + noise
    return y if extent is None or extent[0] <= y <= extent[1] else None


def sample(rng, group='known'):
    m, mu, goal = [rng.uniform(*CFG[k]) for k in ('m','mu','goal')]
    wall = float(rng.choice(CFG['walls']))
    laws = KNOWN
    if group in ('unknown','smooth','wide'):
        centers = ((2.8, 5.3), (1.1, 3.1)) if group=='wide' else ((3.2, 4.7), (1.6, 2.9))
        hi, lo = (rng.uniform(.58,.74), rng.uniform(.35,.5)) if group=='wide' else (.65,.45)
        laws = [(rng.uniform(*c), rng.uniform(.15,.65), 'smooth' if group=='smooth'
                 else 'linear', hi, lo) for c in centers]
    elif group == 'constant':
        laws = [(0, 1, 'constant', r, r) for r in (.65,.45)]
    elif group not in ('known', 'independent'):
        raise ValueError(group)
    d = (1.6/m)**2/(2*9.81*mu)
    public = d + rng.normal(0, CFG['sigma'][0])
    noise = rng.normal(0, CFG['sigma'][1], (2 if group=='independent' else 1, 3))
    return m, mu, goal, wall, laws, public, noise


def truth(m, mu, goal, wall, laws):
    measurements = [motion(m,mu,k,J,wall,20) for k in laws]
    final = [motion(m,mu,k,A,CFG['wall'],CFG['time']) for k in laws]
    x = np.stack([r[0] for r in final])
    ok = (abs(x-goal) <= CFG['tol']) & np.stack([r[1] for r in final])
    means, contacts = (np.stack([r[col] for r in measurements]) for col in (0,1))
    possible = ok.any(1).sum()/2
    shared = bool(ok.all(0).any())
    conflict = possible == 1 and not shared
    u0 = .5*(int(ok.any())+int(shared))
    u1 = np.full(3, u0)
    if conflict:
        for i,gap in enumerate(abs(means[0]-means[1])):
            u1[i] = .5+.5*math.erf(gap/(2*math.sqrt(2)*CFG['sigma'][1]))
    return dict(x=x, ok=ok, means=means, contacts=contacts, u0=u0, u1=u1,
                conflict=bool(conflict), shared=shared, possible=possible)
