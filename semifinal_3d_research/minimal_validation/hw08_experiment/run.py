#!/usr/bin/env python
"""HW-08 driver: dev -> calibrate -> select -> freeze -> evaluate.

Run from the project root (D:\\...\\HIDDEN-WORLD):
  python -B -X utf8 tasks/HW08_01/run.py --stage dev
  ... --stage calibrate | select | freeze | evaluate
Each stage validates cwd, paths and (after freeze) digests, and writes ONLY new files
under tasks/HW08_01/ with exclusive create.  Re-running evaluate is refused.
"""
import argparse
import hashlib
import json
import math
import platform
import sys
import time
from datetime import datetime
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parent
if str(R) not in sys.path:
    sys.path.insert(0, str(R))
import world as W          # noqa: E402
import policy as P         # noqa: E402
import baselines as B      # noqa: E402

ROOT = W.ROOT
RESULTS = R / 'results'
RC1_REL = '交付/初赛候选_01/代码/LATENT-HIDDEN-WORLD-v0.2.1-RC1.zip'
RC1_SHA = '2d39e129153b0f86b814b6d94a7abd02091bd89fc5e889c7788d1430a44a6509'
PROTECTED = [
    'hw04/world.py', 'hw04/protocol.json', 'hw05/kinematics.py', 'hw05/config.py',
    'hw06/physics.py', 'hw06/tasks.py', 'hw06/policy.py', 'hw06/protocol.json',
    'hw06/common.py',
    'tasks/五人冲刺_01/B/pilot.py', 'tasks/五人冲刺_01/B/pilot.json',
    'tasks/五人冲刺_01/C/twin_scene.py', 'tasks/五人冲刺_01/D/验收摘要.json',
    RC1_REL,
    '交付/初赛候选_01/代码/index.html', '交付/初赛候选_01/项目说明.md',
    '交付/初赛候选_01/提交清单.md',
    '项目记忆.md', 'AGENTS.md', 'CLAUDE.md', 'README.md', 'requirements.txt',
]
CODE_FILES = ['world.py', 'policy.py', 'baselines.py', 'run.py', 'audit.py', 'protocol.json']
STRONG_M = 16
STRONG_NWP = 8
BOOT_SEED = 1081001
BOOT_N = 5000


# ------------------------------------------------------------------ helpers
def now():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError('not serializable: %r' % type(o))


def dump_json(path, obj):
    path = Path(path)
    with path.open('x', encoding='utf8', newline='\n') as f:
        json.dump(obj, f, indent=2, allow_nan=False, ensure_ascii=False, default=_default)
        f.write('\n')


def dump_jsonl(path, rows):
    path = Path(path)
    with path.open('x', encoding='utf8', newline='\n') as f:
        for row in rows:
            f.write(json.dumps(row, allow_nan=False, ensure_ascii=False, default=_default) + '\n')


def read_json(path):
    return json.loads(Path(path).read_text('utf8'))


def read_jsonl(path):
    return [json.loads(s) for s in Path(path).read_text('utf8').splitlines() if s.strip()]


def require_root():
    if Path.cwd().resolve() != ROOT.resolve():
        raise SystemExit('project root required as working directory: ' + str(ROOT))


def refuse_if_exists(path, what):
    if Path(path).exists():
        raise SystemExit('refuse to overwrite existing %s: %s' % (what, path))


def r6(x):
    return float(round(float(x), 6))


def protected_digests():
    return {rel: (sha_file(ROOT / rel) if (ROOT / rel).is_file() else None) for rel in PROTECTED}


def code_digests():
    out = {}
    for name in CODE_FILES:
        p = R / name
        out[name] = sha_file(p) if p.is_file() else None
    tests = {}
    for p in sorted((R / 'tests').glob('test_*.py')):
        tests[p.name] = sha_file(p)
    out['tests'] = tests
    return out


def env_info():
    return {'python': sys.version.split()[0], 'numpy': np.__version__,
            'os': platform.system(), 'release': platform.release(),
            'machine': platform.machine()}


def wilson(k, n, z=W.T95_Z):
    if n == 0:
        return {'n': 0, 'k': 0, 'rate': None, 'lo': None, 'hi': None}
    p = k / n
    den = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / den
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / den
    return {'n': int(n), 'k': int(k), 'rate': float(p),
            'lo': float(max(0.0, centre - half)), 'hi': float(min(1.0, centre + half))}


# ------------------------------------------------------------------ fits / selection / execution
def compute_fits(split, need_ext=False):
    m = W.build_model('library')
    d0, logp0, p0, a0 = P.base_state(m, split['y1'], split['y2'])
    D, Dinfo = P.relative_value(p0, m, return_info=True)
    q = P.absolute_value(d0, m, 2)
    out = dict(m=m, d0=d0, logp0=logp0, p0=p0, a0=a0, D=D, Dinfo=Dinfo,
               Q=q['Q'], Qsens=q['Qsens'], severe=q['severe'], surv_count=q['surv_count'])
    if need_ext:
        me = W.build_model('extended')
        d0e, lp0e, p0e, a0e = P.base_state(me, split['y1'], split['y2'])
        De = P.relative_value(p0e, me)
        qe = P.absolute_value(d0e, me, 2)
        out.update(me=me, d0e=d0e, p0e=p0e, a0e=a0e, De=De, Qe=qe['Q'],
                   severe_e=qe['severe'])
    return out


def select_method_action(method, split, fits, seed, w_shuf):
    if method == 'strong_action':
        act, _ = B.strong_select(split, fits['m'], fits['p0'], seed, M=STRONG_M)
        return act
    if method == 'extended_bma':
        return B.select_actions('extended_bma', fits['De'], fits['Qe'], fits['a0e'], fits['severe_e'])
    if method == 'shuffled_w':
        return B.select_actions('shuffled_w', fits['D'], fits['Q'], fits['a0'], fits['severe'], w_shuffled=w_shuf)
    if method == 'd_history_alarm':
        return B.select_actions('pure_d', fits['D'], fits['Q'], fits['a0'], fits['severe'])
    return B.select_actions(method, fits['D'], fits['Q'], fits['a0'], fits['severe'])


def method_model(fits, method):
    return fits['me'] if method == 'extended_bma' else fits['m']


def decision_mode(method):
    if method == 'all_pause':
        return 'all_pause'
    if method == 'no_alarm_forced':
        return 'no_alarm'
    if method == 'd_history_alarm':
        return 'd_history_alarm'
    return 'standard'


def execute_method(split, fits, method, action, threshold, a0_gate=None, ok_tables=None, plan=True):
    """Trajectory + decision + optional planning/scoring for one method on one split."""
    model = method_model(fits, method)
    mode = decision_mode(method)
    traj = P.trajectory(model, split, action)
    if a0_gate is None:
        a0_gate = float('inf')
    dec = P.decide(model, traj, threshold if threshold is not None else float('inf'),
                   a0_gate=a0_gate, mode=mode)
    E = split['n']
    if mode == 'all_pause':
        best = np.full(E, -1, dtype=int)
        bscore = np.zeros(E)
        feasible = np.zeros(E, dtype=bool)
        executed = np.zeros(E, dtype=bool)
    else:
        if plan:
            kind = 'extended' if method == 'extended_bma' else 'library'
            best, bscore, feasible = P.plan_scores(ok_tables[kind], dec['p_exec'])
        else:
            best = np.full(E, -1, dtype=int)
            bscore = np.zeros(E)
            feasible = np.ones(E, dtype=bool)
        executed = (~dec['paused_pre']) & feasible
    paused = ~executed
    J = np.where(executed, W.ACTIONS[np.clip(best, 0, None)], np.nan)
    hit = np.zeros(E, dtype=bool)
    if plan and executed.any():
        _, _, okh = W.terminal_point(split['task_m'][executed], split['task_mu'][executed],
                                     split['terminal_e'][executed], J[executed],
                                     split['goal_phys'][executed])
        hit[executed] = okh
    reason = np.full(E, '', dtype=object)
    if mode == 'all_pause':
        reason[:] = 'all_pause'
    else:
        reason[dec['alarm']] = 'alarm'
        reason[dec['revision_failed']] = 'revision_empty'
        reason[(~dec['paused_pre']) & (~feasible)] = 'no_feasible'
    return dict(model=model, mode=mode, traj=traj, dec=dec, best=best, bscore=bscore,
                feasible=feasible, executed=executed, paused=paused, J=J, hit=hit,
                reason=reason)


def method_rows(split, method, action, res, threshold, seeds_col):
    model = res['model']
    traj = res['traj']
    dec = res['dec']
    cp2 = P.class_posteriors(model, traj['p2'])
    conf = cp2.max(axis=1)
    map_pre = cp2.argmax(axis=1)
    cpe = P.class_posteriors(model, dec['p_exec'])
    map_exec = cpe.argmax(axis=1)
    conf_exec = cpe.max(axis=1)
    names = model['cls_names']
    rows = []
    E = split['n']
    for e in range(E):
        executed = bool(res['executed'][e])
        has = bool(action[e] >= 0)
        rows.append(dict(
            method=method, seed=int(seeds_col), episode=int(e),
            split_idx=int(split['split_idx'][e]), group=str(split['group'][e]),
            action=int(action[e]), probe_used=has,
            a0=r6(traj['a0'][e]), a1=r6(traj['a1'][e]), a2=r6(traj['a2'][e]),
            T=r6(traj['T'][e]),
            threshold=(None if threshold is None else float(threshold)),
            alarm=bool(dec['alarm'][e]), paused=bool(not executed),
            pause_reason=str(res['reason'][e]), executed=executed,
            revision=bool(dec['revision'][e]), revision_failed=bool(dec['revision_failed'][e]),
            interval_miss=bool(traj['interval_miss'][e]),
            seal_mean=r6(traj['seal_mean'][e]), seal_sd=r6(traj['seal_sd'][e]),
            seal_lo=r6(traj['seal_lo'][e]), seal_hi=r6(traj['seal_hi'][e]),
            y3=r6(split['y3'][e]),
            map_pre=names[int(map_pre[e])], conf_max=r6(conf[e]),
            map_exec=names[int(map_exec[e])], conf_exec=r6(conf_exec[e]),
            J=(r6(res['J'][e]) if executed else None),
            hit=bool(res['hit'][e]),
            no_feasible=bool(res['reason'][e] == 'no_feasible'),
        ))
    return rows


def adaptive_detail_rows(split, seed, action, res, thresh, threshold, motivation):
    E = split['n']
    names = res['model']['cls_names']
    cp2 = P.class_posteriors(res['model'], res['traj']['p2'])
    rows = []
    for e in range(E):
        rows.append(dict(
            seed=int(seed), episode=int(e), split_idx=int(split['split_idx'][e]),
            group=str(split['group'][e]), a0=r6(res['traj']['a0'][e]),
            w=r6(motivation['w'][e]), severe=bool(thresh['severe'][e]),
            D=[r6(v) for v in thresh['D'][e]], Q=[r6(v) for v in thresh['Q'][e]],
            U=[r6(v) for v in motivation['U'][e]],
            Qsens30=[r6(v) for v in thresh['Qsens'][0.30][e]],
            Qsens50=[r6(v) for v in thresh['Qsens'][0.50][e]],
            xD=int(motivation['xD'][e]), xQ=int(motivation['xQ'][e]),
            xstar=int(action[e]), maxU=r6(motivation['maxU'][e]),
            gap=r6(motivation['gap'][e]), contested=bool(motivation['contested'][e]),
            motivation=str(motivation['motivation'][e]),
            seal_lo=r6(res['traj']['seal_lo'][e]), seal_hi=r6(res['traj']['seal_hi'][e]),
            y3=r6(split['y3'][e]), interval_miss=bool(res['traj']['interval_miss'][e]),
            T=r6(res['traj']['T'][e]), alarm=bool(res['dec']['alarm'][e]),
            paused=bool(not res['executed'][e]), executed=bool(res['executed'][e]),
            revision=bool(res['dec']['revision'][e]),
            map_pre=names[int(cp2.argmax(axis=1)[e])], conf_max=r6(cp2.max(axis=1)[e]),
            J=(r6(res['J'][e]) if res['executed'][e] else None),
            hit=bool(res['hit'][e]),
        ))
    return rows


# ------------------------------------------------------------------ summaries
TRUE_LIB = {'N': 'N', 'W': 'W', 'S': 'S', 'F': 'F', 'G': None}


def summarize(rows, methods, groups, seeds):
    """Recompute all reported tables from per-episode rows (audit does the same)."""
    def mrows(rows, m):
        return [r for r in rows if r['method'] == m]

    out = {'methods': {}, 'definitions': {
        'hit': 'executed and |terminal_x - goal_phys| <= 0.085 m with wall contact by 1.40 s; pause counts 0',
        'alarm_rate': 'fraction with T > threshold (all_pause: 1; no_alarm_forced: 0)',
        'coverage': 'fraction executed (not paused, feasible impulse exists)',
        'accepted_wrong': 'executed and final MAP class != true class (N/W/S/F rows only)',
        'false_revision': 'interval miss triggered local revision and executed final MAP class still != true library class',
        'high_conf80': 'max class posterior after y3 (before alarm/revision) >= 0.8; for B/U every library class is wrong',
        'high_conf80_accepted_executed': 'high_conf80 and executed',
        'post_exec_fail': 'fraction of executed episodes without hit',
    }}
    for m in methods:
        rs = mrows(rows, m)
        E = len(rs)
        d = {'n': E, 'overall': {}, 'by_group': {}, 'by_seed': {}, 'by_seed_group': {},
             'high_conf_bu': {}}
        hit = np.array([r['hit'] for r in rs], dtype=bool)
        alarm = np.array([r['alarm'] for r in rs], dtype=bool)
        exc = np.array([r['executed'] for r in rs], dtype=bool)
        probe = np.array([r['probe_used'] for r in rs], dtype=bool)
        rev = np.array([r['revision'] for r in rs], dtype=bool)
        grp = np.array([r['group'] for r in rs])
        sd = np.array([r['seed'] for r in rs])
        conf80 = np.array([r['conf_max'] >= 0.8 for r in rs], dtype=bool)
        wrong = np.array([r['map_exec'] != TRUE_LIB.get(r['group'], None)
                          if TRUE_LIB.get(r['group'], None) else False for r in rs], dtype=bool)
        libmask = np.array([r['group'] in ('N', 'W', 'S', 'F') for r in rs], dtype=bool)
        d['overall'] = {
            'n': E, 'hits': int(hit.sum()), 'hit_rate_7': float(hit.mean()),
            'hit_rate_lib4': float(hit[libmask].mean()),
            'alarm_n': int(alarm.sum()), 'alarm_rate': float(alarm.mean()),
            'paused_n': int((~exc).sum()), 'pause_rate': float((~exc).mean()),
            'executed_n': int(exc.sum()), 'coverage': float(exc.mean()),
            'post_exec_fail_n': int((exc & ~hit).sum()),
            'post_exec_fail_rate': float((exc & ~hit).sum() / max(1, exc.sum())),
            'probe_n': int(probe.sum()), 'mean_probes': float(probe.mean()),
            'revision_n': int(rev.sum()), 'revision_rate': float(rev.mean()),
            'false_revision_n': int((rev & exc & wrong).sum()),
            'accepted_wrong_n': int((exc & wrong).sum()),
        }
        for g in groups:
            mk = grp == g
            n = int(mk.sum())
            rec = {'n': n, 'hits': int(hit[mk].sum()), 'hit_rate': float(hit[mk].mean()),
                   'alarm_n': int(alarm[mk].sum()), 'alarm': wilson(alarm[mk].sum(), n),
                   'paused_n': int((~exc[mk]).sum()), 'pause_rate': float((~exc[mk]).mean()),
                   'executed_n': int(exc[mk].sum()),
                   'post_exec_fail_n': int((exc[mk] & ~hit[mk]).sum()),
                   'probe_n': int(probe[mk].sum()), 'mean_probes': float(probe[mk].mean()),
                   'revision_n': int(rev[mk].sum()),
                   'no_feasible_n': int(sum(1 for r, k in zip(rs, mk) if k and r['no_feasible'])),
                   }
            if g in ('N', 'W', 'S', 'F'):
                rec['accepted_wrong_n'] = int((exc[mk] & wrong[mk]).sum())
                rec['false_revision_n'] = int((rev[mk] & exc[mk] & wrong[mk]).sum())
            if g in ('B', 'U'):
                k80 = int(conf80[mk].sum())
                k80e = int((conf80[mk] & exc[mk]).sum())
                rec['high_conf80_forced_error'] = wilson(k80, n)
                rec['high_conf80_accepted_executed'] = wilson(k80e, n)
            d['by_group'][g] = rec
        for s in seeds:
            mk = sd == s
            d['by_seed'][str(int(s))] = {'n': int(mk.sum()), 'hits': int(hit[mk].sum()),
                                    'hit_rate_7': float(hit[mk].mean()),
                                    'hit_rate_lib4': float(hit[mk & libmask].mean()),
                                    'alarm_n': int(alarm[mk].sum())}
            d['by_seed_group'][str(int(s))] = {}
            for g in groups:
                m2 = mk & (grp == g)
                d['by_seed_group'][str(int(s))][g] = {
                    'n': int(m2.sum()), 'hits': int(hit[m2].sum()),
                    'hit_rate': float(hit[m2].mean()),
                    'alarm_n': int(alarm[m2].sum()), 'alarm_rate': float(alarm[m2].mean()),
                }
        for g in ('B', 'U'):
            mk = grp == g
            n = int(mk.sum())
            k80 = int(conf80[mk].sum())
            k80e = int((conf80[mk] & exc[mk]).sum())
            d['high_conf_bu'][g] = {'forced_error': wilson(k80, n),
                                    'accepted_executed': wilson(k80e, n)}
        out['methods'][m] = d
    return out


def hit_matrix(rows, methods, groups, seeds):
    """method -> {(seed, group): np.bool_ array ordered by episode}."""
    data = {}
    for m in methods:
        rs = sorted([r for r in rows if r['method'] == m], key=lambda r: (r['seed'], r['episode']))
        d = {}
        for s in seeds:
            for g in groups:
                d[(int(s), g)] = np.array([r['hit'] for r in rs
                                           if r['seed'] == s and r['group'] == g], dtype=bool)
        data[m] = d
    return data


def bootstrap_paired(data, adaptive, controls, groups, seeds, seed=BOOT_SEED, n_boot=BOOT_N):
    rng = np.random.default_rng(seed)
    strata = [(int(s), g) for s in seeds for g in groups]
    acc = {c: np.zeros(n_boot) for c in controls}
    w = 1.0 / len(strata)
    for key in strata:
        n = len(data[adaptive][key])
        idx = rng.integers(0, n, size=(n_boot, n), dtype=np.int16)
        a = data[adaptive][key].astype(np.float64)[idx].mean(axis=1)
        for c in controls:
            b = data[c][key].astype(np.float64)[idx].mean(axis=1)
            acc[c] += w * (a - b)
    out = {}
    for c in controls:
        d = acc[c] * 100.0
        rec = {'diff_pp': float(d.mean()),
               'ci_low_pp': float(np.quantile(d, 0.00625)),
               'ci_high_pp': float(np.quantile(d, 0.99375)),
               'ci_level': 0.9875, 'bonferroni_k': 4}
        rec['ci_low_gt_zero'] = bool(rec['ci_low_pp'] > 0.0)
        per_seed = {}
        for s in seeds:
            vals = []
            for g in groups:
                k = (int(s), g)
                vals.append(data[adaptive][k].mean() - data[c][k].mean())
            per_seed[str(int(s))] = float(np.mean(vals) * 100.0)
        rec['per_seed_diff_pp'] = per_seed
        rec['direction_all_positive'] = bool(all(v > 0 for v in per_seed.values()))
        out[c] = rec
    return out


def bootstrap_lib4(data, adaptive, control, groups, seeds, seed=BOOT_SEED + 1, n_boot=BOOT_N):
    rng = np.random.default_rng(seed)
    strata = [(int(s), g) for s in seeds for g in groups]
    acc = np.zeros(n_boot)
    w = 1.0 / len(strata)
    for key in strata:
        n = len(data[adaptive][key])
        idx = rng.integers(0, n, size=(n_boot, n), dtype=np.int16)
        a = data[adaptive][key].astype(np.float64)[idx].mean(axis=1)
        b = data[control][key].astype(np.float64)[idx].mean(axis=1)
        acc += w * (a - b)
    d = acc * 100.0
    return {'diff_pp': float(d.mean()),
            'one_sided_95_lower_pp': float(np.quantile(d, 0.05)),
            'two_sided_95': [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))],
            'threshold_pp': -1.0,
            'passed': bool(np.quantile(d, 0.05) >= -1.0)}


# ------------------------------------------------------------------ stage: dev
def stage_dev():
    require_root()
    scores_p = R / 'scores.jsonl'
    for p, what in [(R / 'fixtures.json', 'fixtures'), (R / 'split_manifest.json', 'split manifest'),
                    (scores_p, 'scores'), (RESULTS / 'dev', 'dev results')]:
        refuse_if_exists(p, what)
    t0 = time.time()

    # ---- fixtures (must hold before any comparison) ----
    fb = W.fixture_fb_pair()
    fc = W.fixture_four_causes(0.08)
    fb_ok = (abs(fb['free_reading_F'] - fb['free_reading_B']) < 1e-12
             and abs(fb['free_reading_F'] - 0.3928571428571429) < 1e-9
             and abs(round(fb['regular_reading_F'], 6) - 0.112355) < 1e-6
             and abs(round(fb['regular_reading_B'], 6) + 0.312795) < 1e-6)
    if not fb_ok or not fc['params_in_range']:
        raise SystemExit('fixture failed: physics assumptions broken')

    # four-cause same-history selector check (identical arrays -> identical selection)
    E4 = 4
    y1 = np.full(E4, fc['r_star']); y2 = np.full(E4, fc['r_star'])
    m = W.build_model('library')
    d0_f, lp0_f, p0_f, a0_f = P.base_state(m, y1, y2)
    D_f = P.relative_value(p0_f, m)
    q_f = P.absolute_value(d0_f, m, 2)
    mot_f = B.selection_useful_U(D_f, q_f['Q'], a0_f, q_f['severe'])
    same_choice = bool(len(set(D_f[:, 0].tolist())) == 1 and len(set(q_f['Q'][:, 0].tolist())) == 1
                       and len(set(mot_f['xstar'].tolist())) == 1)
    # predicted probe means of the four causes at the chosen probe (if any) or each x
    causes = {'W': fc['W'], 'S': fc['S'], 'B': fc['B'], 'F': fc['F']}
    pred = {name: [float(W.probe_mean(c['e'], c['mu'], c['a'], c['s'], x)) for x in W.X_PROBES]
            for name, c in causes.items()}
    # likelihood separation in the library model with clean probe reading at x=0.275 (index 2)
    x_sel = int(mot_f['xstar'][0]) if mot_f['xstar'][0] >= 0 else 2
    separ = {}
    for name, c in causes.items():
        zc = float(W.probe_mean(c['e'], c['mu'], c['a'], c['s'], W.X_PROBES[x_sel]))
        d1c = d0_f[0][None, :] + ((zc - m['f_probe'][:, x_sel][None, :]) / W.SIGMA) ** 2
        best = int(np.argmin(d1c[0]))
        separ[name] = {'probe_reading': r6(zc), 'best_h_class': m['cls_names'][int(m['cls'][best])],
                       'd_min': r6(float(d1c.min())),
                       'normalized_a': r6(float(np.sqrt(d1c.min() / 3.0)))}
    fixtures = {
        'created': now(), 'fixture_FB': fb, 'fixture_FB_ok': fb_ok,
        'fixture_four_causes': fc,
        'four_causes_same_history': {
            'xstar': int(mot_f['xstar'][0]), 'same_choice_all_four': same_choice,
            'D_row': [r6(v) for v in D_f[0]], 'Q_row': [r6(v) for v in q_f['Q'][0]],
            'a0': r6(a0_f[0]), 'probe_predictions': pred,
            'clean_probe_separation': separ,
            'note': 'identical two readings r* and identical noise arrays; the four truths are hidden from the selector',
        },
        'expected_FB': {'free': 0.3928571428571429, 'reg_F': 0.112355, 'reg_B': -0.312795},
    }
    dump_json(R / 'fixtures.json', fixtures)

    # ---- dev split ----
    seed = W.SEEDS['dev']
    split = W.sample_split(seed, W.COUNTS['dev'], W.LIB_GROUPS)
    digest = W.split_digest(split)
    dump_json(R / 'split_manifest.json', {
        'created': now(), 'split': 'dev', 'seed': seed, 'per_group': W.COUNTS['dev'],
        'groups': list(W.LIB_GROUPS), 'n': int(split['n']), 'split_digest': digest,
        'planned': {
            'calibrate': {'seed': W.SEEDS['calibrate'], 'per_group': W.COUNTS['calibrate'], 'groups': list(W.LIB_GROUPS), 'digest': None},
            'select': {'seed': W.SEEDS['select'], 'per_group': W.COUNTS['select'], 'groups': list(W.LIB_GROUPS), 'digest': None},
            'eval': {'seeds': list(W.SEEDS['eval']), 'per_group': W.COUNTS['eval'], 'groups': list(W.GROUPS), 'digest': None},
        },
        'streams': 'stream0 latent(world params); stream1 regular(3)+probe(5) noise; stream3 workpiece(task_m, task_mu, goal_phys)',
        'env': env_info(), 'code_sha256': code_digests(),
    })

    fits = compute_fits(split, need_ext=True)
    # step-halving check for D integration
    D_half, info_half = P.relative_value(fits['p0'], fits['m'], step_sigma=0.025, return_info=True)
    step_err = float(np.abs(D_half - fits['D']).max())
    if step_err >= 0.001:
        raise SystemExit('D integration step-halving error >= 0.001: %r' % step_err)
    ok = {'library': P.build_ok_table(fits['m'], split),
          'extended': P.build_ok_table(fits['me'], split)}
    w_shuf = B.shuffled_weights(fits['a0'], seed, W.SHUFFLE_SEED_BASE)

    rows = []
    det_rows = []
    actions = {}
    for method in W.METHODS:
        action = select_method_action(method, split, fits, seed, w_shuf)
        actions[method] = action
        res = execute_method(split, fits, method, action, None, ok_tables=ok, plan=True)
        rows.extend(method_rows(split, method, action, res, None, seed))
        if method == 'adaptive':
            mot = B.selection_useful_U(fits['D'], fits['Q'], fits['a0'], fits['severe'])
            det_rows = adaptive_detail_rows(split, seed, action, res, fits, None, mot)
    dump_jsonl(scores_p, rows)
    (RESULTS / 'dev').mkdir(parents=True, exist_ok=True)
    dump_jsonl(RESULTS / 'dev' / 'adaptive_selections.jsonl', det_rows)

    mot = B.selection_useful_U(fits['D'], fits['Q'], fits['a0'], fits['severe'])
    from collections import Counter
    counts = dict(Counter(mot['motivation'].tolist()))
    switch_xd = float(np.mean(mot['xstar'] != mot['xD']))
    per_group = {}
    for g in W.LIB_GROUPS:
        mk = split['group'] == g
        per_group[g] = {
            'n': int(mk.sum()),
            'a0_median': r6(np.median(fits['a0'][mk])),
            'w_mean': r6(mot['w'][mk].mean()),
            'xstar_counts': {str(k): int(v) for k, v in zip(*np.unique(mot['xstar'][mk], return_counts=True))},
            'motivation': dict(Counter(mot['motivation'][mk].tolist())),
            'D_mean': [r6(v) for v in fits['D'][mk].mean(axis=0)],
            'Q_mean': [r6(v) for v in fits['Q'][mk].mean(axis=0)],
        }
    qsens = {}
    for wv in W.Q_WINDOWS:
        arr = fits['Qsens'][wv]
        qsens[str(wv)] = {'mean': r6(float(arr.mean())),
                          'argmax_changed_vs_040': int((arr.argmax(axis=1) != fits['Q'].argmax(axis=1)).sum())}
    summary = {
        'stage': 'dev', 'created': now(), 'seed': seed, 'per_group': W.COUNTS['dev'],
        'split_digest': digest, 'n_episodes': int(split['n']),
        'step_halving_max_abs_diff_D': step_err,
        'D_integration': fits['Dinfo'],
        'note': 'dev stage has no calibrated alarm threshold: threshold is disabled (inf), pause only for revision_empty or no_feasible',
        'motivation_counts': counts,
        'contested_n': int(mot['contested'].sum()),
        'switch_rate_xstar_ne_xD': switch_xd,
        'switch_rate_0_lt_w_lt_1': float(np.mean((mot['w'] > 0) & (mot['w'] < 1))),
        'per_group': per_group,
        'Qsens': qsens,
        'strong_library_seed': W.STRONG_LIB_SEED,
        'strong_approx': {'M': STRONG_M, 'n_wp': STRONG_NWP},
        'method_hit_rates_dev_provisional': {
            m: float(np.mean([r['hit'] for r in rows if r['method'] == m])) for m in W.METHODS},
        'elapsed_s': r6(time.time() - t0), 'env': env_info(),
    }
    dump_json(RESULTS / 'dev' / 'summary.json', summary)
    print('dev done: n=%d step_err=%.2e contested=%d mot=%s elapsed=%.1fs' % (
        split['n'], step_err, mot['contested'].sum(), counts, time.time() - t0))


# ------------------------------------------------------------------ stage: calibrate
def load_frozen_dev_prereq():
    for p in [R / 'fixtures.json', R / 'split_manifest.json', R / 'scores.jsonl',
              RESULTS / 'dev' / 'summary.json']:
        if not p.is_file():
            raise SystemExit('missing prerequisite (run dev first): ' + str(p))


def stage_calibrate():
    require_root()
    load_frozen_dev_prereq()
    out_p = RESULTS / 'calibration.json'
    refuse_if_exists(out_p, 'calibration')
    t0 = time.time()
    seed = W.SEEDS['calibrate']
    split = W.sample_split(seed, W.COUNTS['calibrate'], W.LIB_GROUPS)
    fits = compute_fits(split, need_ext=True)
    w_shuf = B.shuffled_weights(fits['a0'], seed, W.SHUFFLE_SEED_BASE)

    calib = {'created': now(), 'seed': seed, 'per_group': W.COUNTS['calibrate'],
             'groups': list(W.LIB_GROUPS), 'split_digest': W.split_digest(split),
             'quantile': W.ALARM_Q, 'rank_rule': 'ceil((n+1)*0.95) 1-based order statistic, max over N/W/S/F',
             'shuffle': {'seed_base': W.SHUFFLE_SEED_BASE, 'seed': seed},
             'methods': {}}
    for method in W.METHODS:
        action = select_method_action(method, split, fits, seed, w_shuf)
        res = execute_method(split, fits, method, action, None, ok_tables=None, plan=False)
        T = res['traj']['T']
        rec = {'action_counts': {str(k): int(v) for k, v in zip(*np.unique(action, return_counts=True))},
               'T_summary': {'median': r6(np.median(T)), 'q95': r6(np.quantile(T, 0.95)),
                             'max': r6(T.max())}}
        if method == 'all_pause':
            rec['threshold'] = None
            rec['note'] = 'all_pause ignores threshold'
        elif method == 'no_alarm_forced':
            rec['threshold'] = None
            rec['note'] = 'no alarm gate (forced classification)'
        else:
            tau, pg = B.order_stat_threshold(T, split['group'])
            rec['threshold'] = tau
            rec['per_group'] = pg
            exceed = {g: int((T[split['group'] == g] > tau).sum()) for g in W.LIB_GROUPS}
            rec['calib_exceed_n'] = exceed
            rec['calib_exceed_rate_max'] = max(v / W.COUNTS['calibrate'] for v in exceed.values())
            if method == 'd_history_alarm':
                tau_a0, pga = B.order_stat_threshold(res['traj']['a0'], split['group'])
                rec['a0_gate'] = tau_a0
                rec['a0_per_group'] = pga
        calib['methods'][method] = rec
    calib['elapsed_s'] = r6(time.time() - t0)
    calib['env'] = env_info()
    dump_json(out_p, calib)
    print('calibrate done: %d methods in %.1fs' % (len(W.METHODS), time.time() - t0))
    for m in W.METHODS:
        t = calib['methods'][m].get('threshold')
        print('  %-18s threshold=%s' % (m, 'None' if t is None else ('%.4f' % t)))


# ------------------------------------------------------------------ stage: select
def get_thresholds(calib, method):
    rec = calib['methods'][method]
    thr = rec.get('threshold')
    gate = rec.get('a0_gate')
    return thr, gate


def stage_select():
    require_root()
    cal_p = RESULTS / 'calibration.json'
    if not cal_p.is_file():
        raise SystemExit('missing calibration.json (run calibrate first)')
    out_p = RESULTS / 'select.json'
    refuse_if_exists(out_p, 'select')
    t0 = time.time()
    calib = read_json(cal_p)
    seed = W.SEEDS['select']
    split = W.sample_split(seed, W.COUNTS['select'], W.LIB_GROUPS)
    fits = compute_fits(split, need_ext=False)
    ok = {'library': P.build_ok_table(fits['m'], split)}
    rows = []
    cand = {}
    for method, wv in W.CONST_W_CANDIDATES:
        action = select_method_action(method, split, fits, seed, None)
        thr, _ = get_thresholds(calib, method)
        res = execute_method(split, fits, method, action, thr, ok_tables=ok, plan=True)
        rows.extend(method_rows(split, method, action, res, thr, seed))
        hit = res['hit']
        alarm = res['dec']['alarm']
        probe = action >= 0
        cand[method] = {
            'w': wv, 'in_lib_hits': int(hit.sum()), 'in_lib_n': int(split['n']),
            'in_lib_hit_rate': float(hit.mean()),
            'alarm_rate': float(alarm.mean()),
            'probe_rate': float(probe.mean()),
            'hit_by_group': {g: float(hit[split['group'] == g].mean()) for g in W.LIB_GROUPS},
        }
    order = sorted(cand.items(), key=lambda kv: (-kv[1]['in_lib_hit_rate'], kv[1]['alarm_rate'],
                                                  kv[1]['probe_rate'], kv[0]))
    best = order[0][0]
    res = {'created': now(), 'seed': seed, 'per_group': W.COUNTS['select'],
           'groups': list(W.LIB_GROUPS), 'split_digest': W.split_digest(split),
           'rule': 'highest in-library all-task hit on validation split; ties -> lower alarm rate -> lower probe rate -> method name',
           'candidates': cand, 'ranking': [k for k, _ in order],
           'chosen': best, 'chosen_w': cand[best]['w'],
           'elapsed_s': r6(time.time() - t0)}
    dump_json(out_p, res)
    print('select done: chosen=%s w=%s hits=%d/%d' % (best, cand[best]['w'],
                                                         cand[best]['in_lib_hits'], cand[best]['in_lib_n']))


# ------------------------------------------------------------------ stage: freeze
def stage_freeze():
    require_root()
    for p in [R / 'fixtures.json', R / 'split_manifest.json', R / 'scores.jsonl',
              RESULTS / 'dev' / 'summary.json', RESULTS / 'calibration.json',
              RESULTS / 'select.json']:
        if not p.is_file():
            raise SystemExit('missing prerequisite for freeze: ' + str(p))
    out_p = R / 'freeze.json'
    refuse_if_exists(out_p, 'freeze')
    if (RESULTS / 'evaluate').exists():
        raise SystemExit('evaluation directory already exists before freeze')
    calib = read_json(RESULTS / 'calibration.json')
    sel = read_json(RESULTS / 'select.json')
    methods = list(W.METHODS)
    freeze = {
        'created': now(),
        'stage_rule': 'formal evaluation seeds may be opened only after this file exists',
        'protocol': {
            'seeds': {k: (list(v) if isinstance(v, tuple) else v) for k, v in W.SEEDS.items()},
            'counts': W.COUNTS, 'groups': list(W.GROUPS), 'lib_groups': list(W.LIB_GROUPS),
            'x_probes': W.X_PROBES.tolist(), 'probe_cost': W.PROBE_COST,
            'sigma': W.SIGMA, 'k_tol': W.K_TOL, 'q_window': W.Q_WINDOW,
            'q_windows_sensitivity': list(W.Q_WINDOWS),
            'w_formula': 'w = clip((a(H)-0.75)/1.5, 0, 1)',
            'U_formula': 'U(x) = (1-w) D(x) + w Q(x) - 0.015; skip if max U <= 0 or severe mismatch',
            'grid': {'delta': [W.DELTA_LO, W.DELTA_HI, W.GRID_N], 'mu': [W.MU_LO, W.MU_HI, W.GRID_N]},
            'shifts': {'range': [W.SHIFT_LO, W.SHIFT_HI], 'per_sign': W.N_SHIFT_PER_SIGN, 'signs': 2},
            'terminal': {'wall': W.TERM_WALL, 'time': W.TERM_TIME, 'tol': W.TOL,
                         'actions': [W.J_MIN, W.J_MAX, W.N_ACTIONS]},
            'strong_action': {'M': STRONG_M, 'n_wp': STRONG_NWP, 'lib_seed': W.STRONG_LIB_SEED},
            'bootstrap': {'n': BOOT_N, 'seed': BOOT_SEED, 'bonferroni_k': 4,
                          'ci_tail': 0.00625, 'lib4_one_sided_tail': 0.05},
        },
        'methods': methods,
        'comparison_list': {'primary_metric': 'equal-weight 7-group all-task hit rate over 3 eval seeds',
                            'controls': ['pure_d', sel['chosen'], 'strong_action', 'shuffled_w'],
                            'in_library_threshold_pp': -1.0},
        'best_const_w_method': sel['chosen'],
        'best_const_w': sel['chosen_w'],
        'thresholds': {m: {'threshold': calib['methods'][m].get('threshold'),
                           'a0_gate': calib['methods'][m].get('a0_gate')} for m in methods},
        'digests': {
            'code': code_digests(),
            'fixtures': sha_file(R / 'fixtures.json'),
            'split_manifest': sha_file(R / 'split_manifest.json'),
            'dev_scores': sha_file(R / 'scores.jsonl'),
            'dev_summary': sha_file(RESULTS / 'dev' / 'summary.json'),
            'calibration': sha_file(RESULTS / 'calibration.json'),
            'select': sha_file(RESULTS / 'select.json'),
            'protected': protected_digests(),
            'rc1_sha256_expected': RC1_SHA,
        },
        'env': env_info(),
        'note': 'Thresholds, policy, baselines, scoring, comparison list and script digests are frozen here before any formal evaluation episode is generated.',
    }
    dump_json(out_p, freeze)
    print('freeze done: %d methods, best_const=%s' % (len(methods), sel['chosen']))


def verify_freeze(require_eval_absent=True):
    """Check freeze digests; returns freeze dict. Raises SystemExit on any mismatch."""
    fz_p = R / 'freeze.json'
    if not fz_p.is_file():
        raise SystemExit('freeze.json missing: run --stage freeze first')
    fz = read_json(fz_p)
    cur = {'code': code_digests(), 'fixtures': sha_file(R / 'fixtures.json'),
           'split_manifest': sha_file(R / 'split_manifest.json'),
           'dev_scores': sha_file(R / 'scores.jsonl'),
           'dev_summary': sha_file(RESULTS / 'dev' / 'summary.json'),
           'calibration': sha_file(RESULTS / 'calibration.json'),
           'select': sha_file(RESULTS / 'select.json'),
           'protected': protected_digests()}
    diffs = []
    for k, v in cur.items():
        if fz['digests'].get(k) != v:
            diffs.append(k)
    if diffs:
        raise SystemExit('freeze digest mismatch: ' + ', '.join(diffs))
    if fz['digests']['protected'].get(RC1_REL) != RC1_SHA:
        raise SystemExit('RC1 digest differs from expected')
    if require_eval_absent and (RESULTS / 'evaluate').exists():
        raise SystemExit('refuse overwrite: evaluation directory already exists')
    return fz


# ------------------------------------------------------------------ stage: evaluate
def stage_evaluate():
    require_root()
    t0 = time.time()
    fz = verify_freeze(require_eval_absent=True)
    calib = read_json(RESULTS / 'calibration.json')
    sel = read_json(RESULTS / 'select.json')
    out_dir = RESULTS / 'evaluate'
    out_dir.mkdir(parents=False, exist_ok=False)
    seeds = list(W.SEEDS['eval'])
    all_rows = []
    all_det = []
    split_man = {}
    for seed in seeds:
        split = W.sample_split(seed, W.COUNTS['eval'], W.GROUPS)
        split_man[str(seed)] = {'seed': seed, 'per_group': W.COUNTS['eval'], 'groups': list(W.GROUPS),
                                'n': int(split['n']), 'split_digest': W.split_digest(split)}
        fits = compute_fits(split, need_ext=True)
        ok = {'library': P.build_ok_table(fits['m'], split),
              'extended': P.build_ok_table(fits['me'], split)}
        w_shuf = B.shuffled_weights(fits['a0'], seed, W.SHUFFLE_EVAL_BASE)
        # adaptive demo details (also used for mechanism counts and UI export)
        act_ad = select_method_action('adaptive', split, fits, seed, w_shuf)
        mot = B.selection_useful_U(fits['D'], fits['Q'], fits['a0'], fits['severe'])
        for method in W.METHODS:
            action = act_ad if method == 'adaptive' else select_method_action(method, split, fits, seed, w_shuf)
            thr, gate = get_thresholds(calib, method)
            res = execute_method(split, fits, method, action, thr, a0_gate=gate, ok_tables=ok, plan=True)
            all_rows.extend(method_rows(split, method, action, res, thr, seed))
            if method == 'adaptive':
                all_det.extend(adaptive_detail_rows(split, seed, action, res, fits, thr, mot))
        print('  eval seed %d done (%.1fs)' % (seed, time.time() - t0))

    dump_jsonl(out_dir / 'episodes.jsonl', all_rows)
    dump_jsonl(out_dir / 'adaptive_selections.jsonl', all_det)

    summary = summarize(all_rows, list(W.METHODS), list(W.GROUPS), seeds)
    summary['created'] = now()
    summary['stage'] = 'evaluate'
    summary['seeds'] = seeds
    summary['groups'] = list(W.GROUPS)
    summary['n_per_method'] = len(seeds) * len(W.GROUPS) * W.COUNTS['eval']
    summary['best_const_w'] = sel['chosen']

    data = hit_matrix(all_rows, list(W.METHODS), list(W.GROUPS), seeds)
    controls = ['pure_d', sel['chosen'], 'strong_action', 'shuffled_w']
    paired = {'created': now(), 'n_boot': BOOT_N, 'boot_seed': BOOT_SEED,
              'strata': 'within (seed, group) pairs; 21 strata x 128 worlds; same resampled worlds for all methods',
              'ci_level': 0.9875, 'bonferroni_k': 4,
              'adaptive_vs': bootstrap_paired(data, 'adaptive', controls, list(W.GROUPS), seeds),
              'in_library_adaptive_vs_best_const': bootstrap_lib4(
                  data, 'adaptive', sel['chosen'], list(W.LIB_GROUPS), seeds)}
    # all pairwise quick diffs (point estimates only) for full table
    pt = {}
    for m in W.METHODS:
        if m == 'adaptive':
            continue
        d = 0.0
        for s in seeds:
            for g in W.GROUPS:
                d += (data['adaptive'][(int(s), g)].mean() - data[m][(int(s), g)].mean()) / 21.0
        pt[m] = float(d * 100.0)
    paired['adaptive_minus_others_pp_point'] = pt
    dump_json(out_dir / 'paired.json', paired)

    # mechanism counts from adaptive selections
    from collections import Counter
    mech = {'per_seed': {}, 'motivation_total': dict(Counter(r['motivation'] for r in all_det)),
            'contested_total': int(sum(1 for r in all_det if r['contested'])),
            'switch_xstar_ne_xD_total': int(sum(1 for r in all_det if r['xstar'] != r['xD'])),
            'switch_xstar_ne_xQ_total': int(sum(1 for r in all_det if r['xstar'] != r['xQ']))}
    for s in seeds:
        rs = [r for r in all_det if r['seed'] == s]
        mech['per_seed'][str(s)] = {
            'n': len(rs), 'contested': int(sum(1 for r in rs if r['contested'])),
            'motivation': dict(Counter(r['motivation'] for r in rs)),
            'xstar_counts': dict(Counter(str(r['xstar']) for r in rs)),
            'switch_rate_xstar_ne_xD': float(np.mean([r['xstar'] != r['xD'] for r in rs])),
        }
    mech['gates'] = {
        'contested_identify_ge_20': mech['motivation_total'].get('辨识', 0) >= 20,
        'contested_question_ge_20': mech['motivation_total'].get('质疑', 0) >= 20,
        'identify_seeds_ge_2': sum(1 for s in seeds if mech['per_seed'][str(s)]['motivation'].get('辨识', 0) > 0) >= 2,
        'question_seeds_ge_2': sum(1 for s in seeds if mech['per_seed'][str(s)]['motivation'].get('质疑', 0) > 0) >= 2,
    }
    summary['mechanism'] = mech
    dump_json(out_dir / 'mechanism.json', mech)
    dump_json(out_dir / 'summary.json', summary)

    # failure examples (deterministic selection, not cherry-picked successes)
    rows_by = {}
    for r in all_rows:
        rows_by.setdefault(r['method'], []).append(r)
    def pick(method, cond, k=6):
        return [ {kk: r[kk] for kk in ('seed', 'episode', 'group', 'action', 'probe_used', 'T', 'threshold',
                                        'alarm', 'pause_reason', 'executed', 'revision', 'interval_miss',
                                        'map_exec', 'conf_max', 'J', 'hit')}
                 for r in rows_by[method] if cond(r)][:k]
    fails = {
        'created': now(),
        'adaptive_alarm_missed_then_wrong_on_BU': pick('adaptive', lambda r: r['group'] in ('B', 'U') and r['executed'] and not r['hit'], 8),
        'adaptive_false_alarm_on_N': pick('adaptive', lambda r: r['group'] == 'N' and r['alarm'], 8),
        'adaptive_interval_miss_revision': pick('adaptive', lambda r: r['revision'], 8),
        'adaptive_executed_miss_in_library': pick('adaptive', lambda r: r['group'] in ('N', 'W', 'S', 'F') and r['executed'] and not r['hit'], 8),
        'adaptive_glitch_G_pause': pick('adaptive', lambda r: r['group'] == 'G' and r['paused'], 8),
        'pure_d_high_conf_wrong_on_BU': pick('pure_d', lambda r: r['group'] in ('B', 'U') and r['executed'] and r['conf_max'] >= 0.8 and not r['hit'], 8),
    }
    dump_json(out_dir / 'failure_examples.json', fails)

    manifest = {'created': now(), 'seeds': split_man, 'n_per_method': len(all_rows) // len(W.METHODS),
                'rows_total': len(all_rows), 'methods': list(W.METHODS),
                'freeze_sha256': sha_file(R / 'freeze.json'),
                'elapsed_s': r6(time.time() - t0), 'env': env_info(),
                'note': 'formal evaluation ran once on seeds %s after freeze.json' % seeds}
    dump_json(out_dir / 'manifest.json', manifest)
    print('evaluate done: %d rows, %.1fs' % (len(all_rows), time.time() - t0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['dev', 'calibrate', 'select', 'freeze', 'evaluate'])
    args = ap.parse_args()
    {'dev': stage_dev, 'calibrate': stage_calibrate, 'select': stage_select,
     'freeze': stage_freeze, 'evaluate': stage_evaluate}[args.stage]()


if __name__ == '__main__':
    main()
