"""HW-05 online streams: schedules, latent states and regular readings (truth side).

Each sequence is 80 steps. Steps 0..11 are warm-up calibration. Steps 12..79 publish one
regular standard-impact terminal reading (wall L0, impulse J0). Four groups are equally
represented: stable, glitch (3 isolated bad readings), change (one persistent change),
recover (one persistent change followed by recovery, counted as two change events).
"""
import numpy as np
import hw04.world as _hw04
from . import world as W

CFG = W.CFG
STEPS = CFG['online']['steps']
WARMUP = CFG['online']['warmup']
DELTA_GRID = np.linspace(CFG['controlled']['delta'][0], CFG['controlled']['delta'][1],
                         CFG['online']['delta_grid'])
PROBES = CFG['design']['probe_spec']
PROBE_NAMES = list(PROBES.keys())


def _rng(seed, idx, stream, sidx=0):
    if sidx == 0:
        key = (int(idx), int(stream))
    else:
        key = (1000 + int(sidx), int(idx), int(stream))
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=key))


class TruthWorld:
    """Hidden environment of one sequence or triple."""

    def __init__(self, m, mu, e0, e1, L0, kind='constant', cam_bias=0.0, smooth=None):
        self.m, self.mu, self.e0, self.e1, self.L0 = m, mu, e0, e1, L0
        self.kind = kind
        self.cam_bias = cam_bias
        self.smooth = smooth

    def law_for(self, state):
        c, w, hi0, hi1, lo = self.smooth
        hi = hi1 if state == 'W' else hi0
        return (c, w, 'linear', hi, lo)

    def cam_for(self, state):
        if state == 'S':
            if self.kind == 'camera_bias':
                return self.cam_bias, 1.0
            s = (self.e1 / self.e0) ** 2
            return self.L0 * (1.0 - s), s
        return 0.0, 1.0

    def e_for(self, state):
        return self.e1 if state == 'W' else self.e0

    def stop_true(self, state, wall, impulse, m=None, mu=None):
        m = self.m if m is None else m
        mu = self.mu if mu is None else mu
        if self.kind == 'smooth':
            x, hit, _, _ = _hw04.motion(m, mu, self.law_for(state), impulse, wall, W.READ_TIME)
            x = float(np.ravel(x)[0])
            return x, bool(np.ravel(hit)[0])
        return W.stop_one(m, mu, self.e_for(state), impulse, wall)

    def terminal_true(self, state, impulses, goal, m_task, mu_task):
        if self.kind == 'smooth':
            x, hit, _, _ = _hw04.motion(m_task, mu_task, self.law_for(state), impulses,
                                        W.TERM_WALL, W.TERM_TIME)
        else:
            x, hit, _, _ = W.motion(m_task, mu_task, self.e_for(state), impulses,
                                    W.TERM_WALL, W.TERM_TIME)
        return x, hit, hit & (np.abs(x - goal) <= W.TOL)

    def mean_reading(self, state, wall, impulse):
        x, hit = self.stop_true(state, wall, impulse)
        if not hit:
            raise ValueError('regular/probe impact does not reach wall')
        a, s = self.cam_for(state)
        return a + s * x

    def mean_probe(self, state, probe):
        spec = PROBES[probe]
        if spec['type'] == 'none':
            return None
        if spec['type'] == 'static':
            a, _ = self.cam_for(state)
            return a
        wall = self.L0 if spec['wall'] == 'L0' else spec['wall']
        return self.mean_reading(state, wall, spec['J'])


def _glitch_steps(rng):
    lo, hi = CFG['online']['glitch_steps']
    n = CFG['online']['n_glitch']
    gap = CFG['online']['glitch_min_gap']
    for _ in range(10000):
        steps = sorted(int(v) for v in rng.choice(np.arange(lo, hi + 1), size=n, replace=False))
        if all(steps[i + 1] - steps[i] >= gap for i in range(n - 1)):
            return steps
    raise RuntimeError('glitch schedule')


def make_sequence(seed, idx, group, stress=None):
    """Build one independent sequence. Stream 0 = schedule/env, 1 = readings, 2 = policy, 3 = tasks.

    Stress groups use separate substreams (spawn key prefix 1000 + group index) so the four
    stress groups do not share trajectories, world ids or error draws.
    """
    sidx = 0 if stress is None else (CFG['stress']['groups'].index(stress) + 1)
    rng = _rng(seed, idx, 0, sidx)
    m, mu, e0, L0 = W.M0, W.MU0, W.E0, W.L0
    delta = float(rng.uniform(*CFG['controlled']['delta']))
    e1 = e0 - delta
    kind = 'constant'
    cam_bias = 0.0
    smooth = None
    causes = ['W', 'S']
    if stress == 'camera_bias':
        kind = 'camera_bias'
        sign = 1.0 if rng.random() < 0.5 else -1.0
        cam_bias = float(sign * rng.uniform(*CFG['stress']['camera_bias']['bias']))
    elif stress == 'unknown_friction':
        mu = float(rng.uniform(*CFG['stress']['unknown_friction']['mu']))
    elif stress == 'smooth_wall':
        kind = 'smooth'
        c, w = CFG['stress']['smooth_wall']['c'], CFG['stress']['smooth_wall']['w']
        hi0, hi1 = CFG['stress']['smooth_wall']['hi']
        smooth = (c, w, hi0, hi1, CFG['stress']['smooth_wall']['lo'])
        causes = ['W']
    world = TruthWorld(m, mu, e0, e1, L0, kind=kind, cam_bias=cam_bias, smooth=smooth)

    states = ['N'] * STEPS
    glitch = [False] * STEPS
    events = []
    if group == 'glitch':
        for t in _glitch_steps(rng):
            glitch[t] = True
            events.append({'step': t, 'type': 'glitch'})
    elif group in ('change', 'recover'):
        tau = int(rng.integers(CFG['online']['change_start'][0], CFG['online']['change_start'][1] + 1))
        cause = causes[int(rng.integers(0, len(causes)))]
        if group == 'change':
            states[tau:] = [cause] * (STEPS - tau)
            events.append({'step': tau, 'type': 'onset'})
        else:
            dur = int(rng.integers(CFG['online']['recover_duration'][0],
                                   CFG['online']['recover_duration'][1] + 1))
            states[tau:tau + dur] = [cause] * dur
            events.append({'step': tau, 'type': 'onset'})
            events.append({'step': tau + dur, 'type': 'recovery'})
    elif group != 'stable':
        raise ValueError(group)

    rng_read = _rng(seed, idx, 1, sidx)
    noise = rng_read.normal(0.0, W.SIGMA, STEPS)
    means = np.array([world.mean_reading(st, L0, W.J0) for st in states])
    # matched O offset equals the W/S first-reading mean minus the stable mean
    matched_offset = float(world.mean_reading('W', L0, W.J0) - world.mean_reading('N', L0, W.J0))
    offsets = np.zeros(STEPS)
    for t in range(STEPS):
        if glitch[t]:
            if stress == 'natural_glitch':
                lo, hi = CFG['stress']['natural_glitch']['offset']
                sign = 1.0 if rng_read.random() < 0.5 else -1.0
                offsets[t] = sign * float(rng_read.uniform(lo, hi))
            else:
                offsets[t] = matched_offset
    readings = means + noise + offsets
    probe_noise = rng_read.normal(0.0, W.SIGMA, size=(STEPS, len(PROBE_NAMES)))
    probe_means = {st: {p: world.mean_probe(st, p) for p in PROBE_NAMES} for st in ('N', 'W', 'S')}

    # hold-out task stream (stream 3): one new control task and verification draws per step
    rng_task = _rng(seed, idx, 3, sidx)
    goals = rng_task.uniform(*CFG['evaluate']['verify']['goals'], STEPS)
    task_m = rng_task.uniform(*CFG['evaluate']['verify']['slider_m'], STEPS)
    task_mu = rng_task.uniform(*CFG['evaluate']['verify']['slider_mu'], STEPS)
    ruler_x = rng_task.uniform(*CFG['evaluate']['verify']['ruler'], STEPS)
    ruler_eps = rng_task.normal(0.0, W.SIGMA, STEPS)
    stop_wall = rng_task.uniform(*CFG['evaluate']['verify']['stop_wall'], STEPS)
    stop_J = rng_task.uniform(*CFG['evaluate']['verify']['stop_impulse'], STEPS)

    return {
        'idx': int(idx), 'seed': int(seed), 'group': group, 'stress': stress or 'main',
        'delta': delta, 'e1': e1, 'mu': mu, 'm': m, 'e0': e0, 'L0': L0,
        'kind': kind, 'cam_bias': cam_bias, 'smooth': smooth,
        'states': states, 'glitch': glitch, 'events': events,
        'means': means, 'noise': noise, 'offsets': offsets, 'readings': readings,
        'probe_noise': probe_noise, 'probe_means': probe_means,
        'matched_offset': matched_offset,
        'goals': goals, 'task_m': task_m, 'task_mu': task_mu,
        'ruler_x': ruler_x, 'ruler_eps': ruler_eps, 'stop_wall': stop_wall, 'stop_J': stop_J,
        'world': world,
    }


def make_split(seed, n, stress=None, groups=None):
    groups = groups or CFG['online']['groups']
    per = n // len(groups)
    seqs = []
    for g_i, g in enumerate(groups):
        for k in range(per):
            seqs.append(make_sequence(seed, g_i * per + k, g, stress=stress))
    return seqs
