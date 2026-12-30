"""HW-05 / 05. Independent verification and adjudication.

Replays every raw action from R/actions.jsonl on the hidden environment (never trusting
summary hit fields), re-derives the primary paired bootstrap, re-checks the controlled
diagnosis table and detection metrics, runs the old regression and HW-05 tests, verifies
the frozen protocol/code/file digests and that pre-existing project files are unchanged,
then writes R/metrics.json, R/SHA256SUMS.txt, the Chinese verdict report and a read-only
synthetic replay page.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

from .config import (ROOT, CFG, SIGMA, E0, L0, M0, MU0, J0, IMPULSES, PROBES,
                     PROBE_NAMES, TERM_WALL, TERM_TIME, TOL)
from . import world as W
from . import stream as S
from . import detect as DT
from . import design as D
from . import evaluate as E
from . import repair as RP
from . import belief as B
from . import kinematics as K
from . import jsonio as IO

CAUSES = ('W', 'S', 'O')
Z95 = 1.959963984540054
MAIN_BUDGET = int(CFG['evaluate']['budget_main'])


# ------------------------------------------------------------------ helpers

def _sha(p):
    return W.sha(p)


def _write_x(path, text):
    path = Path(path)
    with path.open('x', encoding='utf8') as f:
        f.write(text)


def _fmt(v, n=4):
    if v is None:
        return '缺失'
    if isinstance(v, bool):
        return '是' if v else '否'
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        if not np.isfinite(v):
            return str(v)
        return f'{float(v):.{n}f}'
    return str(v)


def _pct(v, n=2):
    if v is None:
        return '缺失'
    return f'{100.0 * float(v):.{n}f}%'


def _close(a, b, tol=1e-9):
    return abs(float(a) - float(b)) <= tol


# ------------------------------------------------------------------ replay

def _replay_run(rows, seq_by_idx, budget):
    """Recompute per-sequence hit rates from raw actions and the hidden world."""
    by_seq = {}
    for r in rows:
        by_seq.setdefault(int(r['seq']), []).append(r)
    viol = []
    seq_res = {}
    for sid in sorted(by_seq):
        if sid not in seq_by_idx:
            viol.append(f'unknown seq {sid}')
            continue
        seq = seq_by_idx[sid]
        cache = E.seq_cache(seq)
        rr = by_seq[sid]
        steps = [int(r['step']) for r in rr]
        if len(steps) != len(set(steps)):
            viol.append(f'seq {sid}: duplicate step')
        hits, stable = [], []
        by_state = {st: [0, 0] for st in ('N', 'W', 'S')}
        cost, nprobe = 0.0, 0
        for r in rr:
            t, a = int(r['step']), int(r['action'])
            if not (S.WARMUP <= t < S.STEPS):
                viol.append(f'seq {sid} step {t} outside scored range')
            if not (0 <= a < len(IMPULSES)):
                viol.append(f'seq {sid} step {t} action {a} outside action set')
                continue
            hit = bool(cache['true_ok'][t][a])
            hits.append(hit)
            st = seq['states'][t]
            by_state[st][0] += int(hit)
            by_state[st][1] += 1
            if st == 'N' and not seq['glitch'][t]:
                stable.append(hit)
            p = r['probe']
            if p != 'skip':
                nprobe += 1
                if p not in PROBES:
                    viol.append(f'seq {sid}: unknown probe {p}')
                else:
                    cost += float(B.probe_cost(p, L0))
        if nprobe > budget:
            viol.append(f'seq {sid}: probes {nprobe} exceed budget {budget}')
        if len(hits) != S.STEPS - S.WARMUP:
            viol.append(f'seq {sid}: {len(hits)} scored rows != {S.STEPS - S.WARMUP}')
        seq_res[sid] = {
            'hit': float(np.mean(hits)) if hits else 0.0,
            'stable_hit': float(np.mean(stable)) if stable else None,
            'by_state': by_state, 'cost': cost, 'probes': nprobe,
            'group': seq['group'], 'n': len(hits),
        }
    if len(seq_res) != len(seq_by_idx):
        viol.append(f'missing sequences: {len(seq_by_idx) - len(seq_res)}')
    groups = {}
    for sid, r in seq_res.items():
        groups.setdefault(r['group'], []).append(r)
    n_st = {}
    for st in ('N', 'W', 'S'):
        n_st[st] = int(sum(r['by_state'][st][1] for r in seq_res.values()))
    agg = {
        'hit': float(np.mean([r['hit'] for r in seq_res.values()])) if seq_res else 0.0,
        'cost_mean': float(np.mean([r['cost'] for r in seq_res.values()])) if seq_res else 0.0,
        'probe_count_mean': float(np.mean([r['probes'] for r in seq_res.values()])) if seq_res else 0.0,
        'stable_hit': (float(np.mean([r['stable_hit'] for r in seq_res.values()
                                      if r['stable_hit'] is not None]))
                       if any(r['stable_hit'] is not None for r in seq_res.values()) else None),
        'by_state': {st: {
            'n_steps': n_st[st],
            'hit': (float(sum(r['by_state'][st][0] for r in seq_res.values()) / n_st[st])
                    if n_st[st] else None),
        } for st in ('N', 'W', 'S')},
        'by_group': {g: {
            'hit': float(np.mean([r['hit'] for r in rs])),
            'stable_hit': (float(np.mean([r['stable_hit'] for r in rs
                                          if r['stable_hit'] is not None]))
                           if any(r['stable_hit'] is not None for r in rs) else None),
        } for g, rs in groups.items()},
    }
    ids = sorted(seq_res)
    return {'agg': agg, 'seq_res': seq_res,
            'seq_hits': [seq_res[i]['hit'] for i in ids],
            'groups': [seq_res[i]['group'] for i in ids],
            'violations': viol}


def _expected_runs(tr, main_detector):
    online = tr['online']
    exp = {}
    for n, m in online['probe_methods'].items():
        exp[f'probe:{n}'] = (m, MAIN_BUDGET, f'probe_methods.{n}')
    for n, m in online['repair_methods'].items():
        if n == 'targeted':
            continue
        exp[f'repair:{n}'] = (m, MAIN_BUDGET, f'repair_methods.{n}')
    for n, m in online['detectors'].items():
        if n == main_detector:
            continue
        exp[f'det:{n}'] = (m, MAIN_BUDGET, f'detectors.{n}')
    for b, m in online['budgets'].items():
        if int(b) == MAIN_BUDGET:
            continue
        exp[f'budget:{b}'] = (m, int(b), f'budgets.{b}')
    exp['oracle:forced_timing'] = (online['oracle']['forced_timing'], MAIN_BUDGET,
                                   'oracle.forced_timing')
    for g, v in tr['stress'].items():
        exp[f'stress:{g}:proposed'] = (v['proposed'], MAIN_BUDGET, f'stress.{g}.proposed')
        exp[f'stress:{g}:baseline'] = (v['baseline'], MAIN_BUDGET, f'stress.{g}.baseline')
    return exp


def _verify_actions(R, tr, formal_seqs, main_detector):
    actions = IO.read_jsonl(R / 'actions.jsonl')
    by_run = {}
    for r in actions:
        by_run.setdefault(r['run'], []).append(r)
    formal_map = {int(s['idx']): s for s in formal_seqs}
    stress_maps = {g: {int(s['idx']): s for s in
                       S.make_split(CFG['seeds']['stress'], CFG['counts']['stress'], stress=g)}
                  for g in CFG['stress']['groups']}
    exp = _expected_runs(tr, main_detector)
    exp['probe:proposed'] = (tr['online']['probe_methods']['proposed'], MAIN_BUDGET,
                             'probe_methods.proposed')
    issues = []
    max_diff = {}
    replays = {}
    for run_id, rows in sorted(by_run.items()):
        if run_id not in exp:
            issues.append(f'unexpected run in actions.jsonl: {run_id}')
            continue
        if run_id.startswith('stress:'):
            g = run_id.split(':')[1]
            smap = stress_maps[g]
        else:
            smap = formal_map
        rep = _replay_run(rows, smap, exp[run_id][1])
        replays[run_id] = rep
        m = exp[run_id][0]
        issues.extend([f'{run_id}: {v}' for v in rep['violations']])
        checks = [('hit', rep['agg']['hit']), ('cost_mean', rep['agg']['cost_mean']),
                  ('probe_count_mean', rep['agg']['probe_count_mean'])]
        if m.get('stable_hit') is not None:
            checks.append(('stable_hit', rep['agg']['stable_hit']))
        for key, val in checks:
            if m.get(key) is None or val is None:
                continue
            d = abs(float(m[key]) - float(val))
            max_diff[key] = max(max_diff.get(key, 0.0), d)
            if d > 1e-9:
                issues.append(f'{run_id}: {key} summary {m[key]} replay {val}')
        for g, gm in (m.get('by_group') or {}).items():
            if gm.get('hit') is None or g not in rep['agg']['by_group']:
                continue
            d = abs(float(gm['hit']) - rep['agg']['by_group'][g]['hit'])
            max_diff['by_group.hit'] = max(max_diff.get('by_group.hit', 0.0), d)
            if d > 1e-9:
                issues.append(f'{run_id}: by_group[{g}].hit summary {gm["hit"]} '
                              f'replay {rep["agg"]["by_group"][g]["hit"]}')
            if gm.get('stable_hit') is not None and rep['agg']['by_group'][g]['stable_hit'] is not None:
                d2 = abs(float(gm['stable_hit']) - rep['agg']['by_group'][g]['stable_hit'])
                max_diff['by_group.stable_hit'] = max(max_diff.get('by_group.stable_hit', 0.0), d2)
                if d2 > 1e-9:
                    issues.append(f'{run_id}: by_group[{g}].stable_hit mismatch')
        for st, sm in (m.get('by_state') or {}).items():
            rs = rep['agg']['by_state'].get(st)
            if not rs or sm.get('hit') is None or rs['hit'] is None:
                continue
            d = abs(float(sm['hit']) - float(rs['hit']))
            max_diff['by_state.hit'] = max(max_diff.get('by_state.hit', 0.0), d)
            if d > 1e-9:
                issues.append(f'{run_id}: by_state[{st}].hit summary {sm["hit"]} replay {rs["hit"]}')
            if int(sm.get('n_steps', rs['n_steps'])) != int(rs['n_steps']):
                issues.append(f'{run_id}: by_state[{st}].n_steps mismatch')
    missing = sorted(set(exp) - set(by_run))
    if missing:
        issues.append(f'missing runs in actions.jsonl: {missing}')
    # summary consistency between identical proposed runs
    online = tr['online']
    main_m = online['probe_methods']['proposed']
    for label, m2 in (('repair_methods.targeted', online['repair_methods']['targeted']),
                      (f'detectors.{main_detector}', online['detectors'][main_detector]),
                      ('budgets.8', online['budgets'][str(MAIN_BUDGET)])):
        if not (_close(main_m['hit'], m2['hit'], 1e-12) and
                _close(main_m['cost_mean'], m2['cost_mean'], 1e-12) and
                _close(main_m['probe_count_mean'], m2['probe_count_mean'], 1e-12)):
            issues.append(f'proposed vs {label} metrics differ')
    return {'by_run': replays, 'issues': issues, 'max_diff': max_diff,
            'n_runs': len(by_run), 'n_rows': len(actions)}


# ------------------------------------------------------------------ holdout

def _verify_holdout(R, formal_seqs, tr):
    rows = IO.read_jsonl(R / 'holdout.jsonl')
    issues = []
    max_diff = {}
    seq_map = {int(s['idx']): s for s in formal_seqs}
    by_seq = {}
    for r in rows:
        by_seq.setdefault(int(r['seq']), []).append(r)
    if len(rows) != len(formal_seqs) * S.STEPS:
        issues.append(f'holdout rows {len(rows)} != {len(formal_seqs) * S.STEPS}')
    hits_new, hits_old, stable_new, stable_old = [], [], [], []
    rescued_s, harmed_s, probes_s, cost_s, ver_s, commits_s = [], [], [], [], [], []
    err2_new, err2_old, err3_new, err3_old = [], [], [], []
    imp2 = wor2 = imp3 = wor3 = 0
    high_n = high_hit = high_hit_old = high_resc = high_harm = 0
    by_state = {st: [0, 0, 0, 0] for st in ('N', 'W', 'S')}
    glitch_commits = 0
    n_glitches = 0
    stable_commits = 0
    stable_n = 0
    undecided = 0
    move_total = cal_total = probe_total = 0
    impulse_total = 0.0
    commits_total = 0
    for sid, rr in sorted(by_seq.items()):
        seq = seq_map[sid]
        cache = E.seq_cache(seq)
        rr = sorted(rr, key=lambda x: x['step'])
        if len(rr) != S.STEPS or [r['step'] for r in rr] != list(range(S.STEPS)):
            issues.append(f'holdout seq {sid}: steps incomplete')
        prev_model = RP.default_model()
        prev_model['version'] = 0
        h_new, h_old, s_new, s_old = [], [], [], []
        res, harm, probe_n, cost_sq, ver_n, commits_n = [], [], 0, 0.0, 0, 0
        rows_by_step = {}
        for r in rr:
            t = int(r['step'])
            rows_by_step[t] = r
            if bool(r['scored']) != (t >= S.WARMUP):
                issues.append(f'holdout seq {sid} step {t}: scored flag wrong')
            if (r['group'] != seq['group']) or (str(r['stress']) != str(seq['stress'])):
                issues.append(f'holdout seq {sid} step {t}: group/stress mismatch')
            new_a, old_a = int(r['new_action']), int(r['old_action'])
            if not (0 <= new_a < len(IMPULSES) and 0 <= old_a < len(IMPULSES)):
                issues.append(f'holdout seq {sid} step {t}: action out of range')
                continue
            hit_new = bool(cache['true_ok'][t][new_a])
            hit_old = bool(cache['true_ok'][t][old_a])
            for key, val in (('hit_new', hit_new), ('hit_old', hit_old),
                             ('rescued', (not hit_old) and hit_new),
                             ('harmed', hit_old and (not hit_new))):
                if bool(r[key]) != val:
                    issues.append(f'holdout seq {sid} step {t}: {key} mismatch')
            if t >= S.WARMUP:
                h_new.append(hit_new)
                h_old.append(hit_old)
                res.append((not hit_old) and hit_new)
                harm.append(hit_old and (not hit_new))
                if seq['states'][t] == 'N' and not seq['glitch'][t]:
                    s_new.append(hit_new)
                    s_old.append(hit_old)
            # model chain
            if r['shadow']['version'] != prev_model['version']:
                issues.append(f'holdout seq {sid} step {t}: shadow version break')
            for k in ('pW', 'eW', 'a', 's'):
                if not _close(r['shadow'][k], prev_model[k], 1e-12):
                    issues.append(f'holdout seq {sid} step {t}: shadow {k} break')
            if r['committed']:
                if int(r['version']) != int(r['shadow']['version']) + 1:
                    issues.append(f'holdout seq {sid} step {t}: version not incremented')
                if t < S.WARMUP:
                    issues.append(f'holdout seq {sid} step {t}: commit during warmup')
            else:
                if int(r['version']) != int(r['shadow']['version']):
                    issues.append(f'holdout seq {sid} step {t}: version changed without commit')
            prev_model = {'pW': r['model']['pW'], 'eW': r['model']['eW'],
                          'a': r['model']['a'], 's': r['model']['s'],
                          'version': int(r['version'])}
            # verification errors (recomputed from hidden world and stored model)
            rx = float(seq['ruler_x'][t])
            a_t, s_t = seq['world'].cam_for(seq['states'][t])
            actual_y = a_t + s_t * rx + float(seq['ruler_eps'][t])
            for tag, mod in (('old', r['shadow']), ('new', r['model'])):
                e2 = abs(float(mod['a']) + float(mod['s']) * rx - actual_y)
                key = 'err2_' + tag
                d = abs(float(r[key]) - e2)
                max_diff[key] = max(max_diff.get(key, 0.0), d)
                if d > 1e-9:
                    issues.append(f'holdout seq {sid} step {t}: {key} replay diff {d:.2e}')
            wall = float(seq['stop_wall'][t])
            jj = float(seq['stop_J'][t])
            x_true, _ = seq['world'].stop_true(seq['states'][t], wall, jj)
            x0s, _ = K.stop_x(M0, MU0, E0, jj, wall)
            x0s = float(x0s)
            for tag, mod in (('old', r['shadow']), ('new', r['model'])):
                pW = float(mod['pW'])
                if pW > 1e-12:
                    xWs, _ = K.stop_x(M0, MU0, float(mod['eW']), jj, wall)
                    pred = (1.0 - pW) * x0s + pW * float(xWs)
                else:
                    pred = x0s
                e3 = abs(pred - float(x_true))
                key = 'err3_' + tag
                d = abs(float(r[key]) - e3)
                max_diff[key] = max(max_diff.get(key, 0.0), d)
                if d > 1e-9:
                    issues.append(f'holdout seq {sid} step {t}: {key} replay diff {d:.2e}')
            # predicted reading under shadow model
            x0J, _ = K.stop_x(M0, MU0, E0, J0, L0)
            x0J = float(x0J)
            pW = float(r['shadow']['pW'])
            if pW > 1e-12:
                xWJ, _ = K.stop_x(M0, MU0, float(r['shadow']['eW']), J0, L0)
                xr = (1.0 - pW) * x0J + pW * float(xWJ)
            else:
                xr = x0J
            pred_reading = float(r['shadow']['a']) + float(r['shadow']['s']) * xr
            d = abs(float(r['pred_model']) - pred_reading)
            max_diff['pred_model'] = max(max_diff.get('pred_model', 0.0), d)
            if d > 1e-9:
                issues.append(f'holdout seq {sid} step {t}: pred_model diff {d:.2e}')
            if not (0.0 <= float(r['old_hit_prob']) <= 1.0 + 1e-12):
                issues.append(f'holdout seq {sid} step {t}: old_hit_prob out of range')
            if t >= S.WARMUP:
                err2_new.append(float(r['err2_new']))
                err2_old.append(float(r['err2_old']))
                err3_new.append(float(r['err3_new']))
                err3_old.append(float(r['err3_old']))
                imp2 += int(float(r['err2_new']) < float(r['err2_old']) - 1e-9)
                wor2 += int(float(r['err2_new']) > float(r['err2_old']) + 1e-9)
                imp3 += int(float(r['err3_new']) < float(r['err3_old']) - 1e-9)
                wor3 += int(float(r['err3_new']) > float(r['err3_old']) + 1e-9)
                st = seq['states'][t]
                by_state[st][0] += int(hit_new)
                by_state[st][1] += int(hit_old)
                by_state[st][2] += 1
                by_state[st][3] += int(r['undecided'])
                undecided += int(r['undecided'])
                if float(r['old_hit_prob']) >= 0.80:
                    high_n += 1
                    high_hit += int(hit_new)
                    high_hit_old += int(hit_old)
                    high_resc += int((not hit_old) and hit_new)
                    high_harm += int(hit_old and (not hit_new))
                if seq['states'][t] == 'N' and not seq['glitch'][t]:
                    stable_n += 1
                    if r['committed'] and r['rule'] != 'keep':
                        stable_commits += 1
                if r['committed']:
                    commits_total += 1
                    commits_n += 1
            if r['probe'] != 'skip':
                probe_n += 1
                cost_sq += float(r['cost'])
                spec = PROBES[r['probe']]
                probe_total += 1
                if spec['type'] == 'static':
                    cal_total += 1
                else:
                    impulse_total += float(spec['J'])
                    wall_p = L0 if spec['wall'] == 'L0' else float(spec['wall'])
                    if abs(wall_p - L0) > 0:
                        move_total += 1
            # probe cost recorded must match table
            exp_cost = float(B.probe_cost(r['probe'], L0)) if r['probe'] != 'skip' else 0.0
            if abs(float(r['cost']) - exp_cost) > 1e-12:
                issues.append(f'holdout seq {sid} step {t}: cost mismatch')
        if probe_n > MAIN_BUDGET:
            issues.append(f'holdout seq {sid}: probes {probe_n} > {MAIN_BUDGET}')
        hits_new.append(float(np.mean(h_new)) if h_new else 0.0)
        hits_old.append(float(np.mean(h_old)) if h_old else 0.0)
        rescued_s.append(float(np.mean(res)) if res else 0.0)
        harmed_s.append(float(np.mean(harm)) if harm else 0.0)
        stable_new.append(float(np.mean(s_new)) if s_new else 0.0)
        stable_old.append(float(np.mean(s_old)) if s_old else 0.0)
        probes_s.append(probe_n)
        cost_s.append(cost_sq)
        ver_s.append(commits_n)
        glitches = [e['step'] for e in seq['events'] if e['type'] == 'glitch']
        n_glitches += len(glitches)
        for tg in glitches:
            if any(rows_by_step[t]['committed'] and rows_by_step[t]['rule'] != 'keep'
                   for t in range(tg, min(tg + 3, S.STEPS)) if t in rows_by_step):
                glitch_commits += 1
    n_dec = len(err2_new)
    summ = {
        'hit': float(np.mean(hits_new)),
        'hit_old': float(np.mean(hits_old)),
        'rescued': float(np.mean(rescued_s)),
        'harmed': float(np.mean(harmed_s)),
        'stable_hit': float(np.mean(stable_new)),
        'stable_hit_old': float(np.mean(stable_old)),
        'stable_commits': int(stable_commits),
        'stable_n': int(stable_n),
        'glitch_wrong_write_rate': (glitch_commits / n_glitches) if n_glitches else None,
        'n_glitches': int(n_glitches),
        'undecided_rate': undecided / max(n_dec, 1),
        'commits_total': int(commits_total),
        'commits_per_seq': commits_total / max(len(by_seq), 1),
        'err2_mae': float(np.mean(err2_new)), 'err2_mae_old': float(np.mean(err2_old)),
        'err3_mae': float(np.mean(err3_new)), 'err3_mae_old': float(np.mean(err3_old)),
        'err2_improved_rate': imp2 / max(n_dec, 1),
        'err2_worsened_rate': wor2 / max(n_dec, 1),
        'err3_improved_rate': imp3 / max(n_dec, 1),
        'err3_worsened_rate': wor3 / max(n_dec, 1),
        'high_n': int(high_n),
        'high_hit': (high_hit / high_n) if high_n else None,
        'high_hit_old': (high_hit_old / high_n) if high_n else None,
        'high_rescued': int(high_resc),
        'high_harmed': int(high_harm),
        'probe_count_mean': float(np.mean(probes_s)),
        'cost_mean': float(np.mean(cost_s)),
        'version_count_mean': float(np.mean(ver_s)),
        'move_count_mean': move_total / max(len(by_seq), 1),
        'cal_count_mean': cal_total / max(len(by_seq), 1),
        'mean_impulse': impulse_total / max(probe_total, 1),
        'by_state': {st: {'n_steps': by_state[st][2],
                          'hit': (by_state[st][0] / by_state[st][2]) if by_state[st][2] else None,
                          'hit_old': (by_state[st][1] / by_state[st][2]) if by_state[st][2] else None}
                     for st in ('N', 'W', 'S')},
    }
    m = tr['online']['probe_methods']['proposed']
    for k, v in summ.items():
        if k == 'by_state':
            for st, sv in v.items():
                for kk in ('hit', 'hit_old'):
                    if sv[kk] is None or m['by_state'][st].get(kk) is None:
                        continue
                    d = abs(float(sv[kk]) - float(m['by_state'][st][kk]))
                    max_diff[f'by_state.{st}.{kk}'] = max(max_diff.get(f'by_state.{st}.{kk}', 0.0), d)
                    if d > 1e-9:
                        issues.append(f'holdout summary by_state[{st}].{kk} mismatch')
            continue
        if k not in m or m[k] is None or v is None:
            continue
        if isinstance(v, (int, np.integer)) and isinstance(m[k], (int, np.integer)):
            if int(v) != int(m[k]):
                issues.append(f'holdout summary {k}: replay {v} != summary {m[k]}')
            continue
        d = abs(float(v) - float(m[k]))
        max_diff['summary.' + k] = max(max_diff.get('summary.' + k, 0.0), d)
        if d > 1e-9:
            issues.append(f'holdout summary {k}: replay {v} != summary {m[k]}')
    return {'rows': rows, 'summary': summ, 'issues': issues, 'max_diff': max_diff}


# ------------------------------------------------------------------ controlled / detection / audit

def _verify_controlled(R, tr):
    issues = []
    probes = IO.read_jsonl(R / 'probes_formal.jsonl')
    scoring = IO.read_jsonl(R / 'scoring_formal.jsonl')
    n_triples = int(CFG['counts']['controlled']['formal'])
    if len(probes) != n_triples:
        issues.append(f'probes_formal rows {len(probes)} != {n_triples}')
    if len(scoring) != 3 * n_triples:
        issues.append(f'scoring_formal rows {len(scoring)} != {3 * n_triples}')
    lam_star = float(tr['lam_star'])
    if lam_star not in D.LAMS:
        issues.append(f'lam_star {lam_star} not in LAMS')
        li = 0
    else:
        li = D.LAMS.index(lam_star)
    conf = np.zeros((3, 3), dtype=int)
    undec = np.zeros(3, dtype=int)
    nll, brier, hit1, old_hit, err2, err3, err2_old, err3_old = [], [], [], [], [], [], [], []
    resc, harm, e2i, e2w, e3i, e3w = [], [], [], [], [], []
    ew = np.zeros(3, dtype=int)
    rules = np.zeros((3, 4), dtype=int)
    per_triple = {}
    for row in scoring:
        tc = row['true_cause']
        ci = CAUSES.index(tc)
        o = row['outcome']
        p = np.asarray(o['p'], dtype=float)
        pred = int(np.argmax(p))
        if pred != int(o['pred']):
            issues.append(f'scoring triple {row["triple"]} {tc}: pred != argmax p')
        if bool(o['undecided']) != bool(float(p.max()) < float(CFG['design']['undecided'])):
            issues.append(f'scoring triple {row["triple"]} {tc}: undecided mismatch')
        onehot = np.zeros(3)
        onehot[ci] = 1.0
        nll.append(float(-np.log(max(p[ci], 1e-300))))
        brier.append(float(((p - onehot) ** 2).sum()))
        if o['undecided']:
            undec[ci] += 1
        else:
            conf[ci, pred] += 1
        rname = o['rule']
        ri = D.RULES.index(rname)
        rules[ci, ri] += 1
        hit1.append(bool(o['hit1']))
        old_hit.append(bool(o['old_hit1']))
        err2.append(float(o['err2']))
        err3.append(float(o['err3']))
        err2_old.append(float(o['err2_old']))
        err3_old.append(float(o['err3_old']))
        resc.append(bool(o['rescued']))
        harm.append(bool(o['harmed']))
        e2i.append(float(o['err2']) < float(o['err2_old']) - 1e-9)
        e2w.append(float(o['err2']) > float(o['err2_old']) + 1e-9)
        e3i.append(float(o['err3']) < float(o['err3_old']) - 1e-9)
        e3w.append(float(o['err3']) > float(o['err3_old']) + 1e-9)
        wrong_write = ((rname == 'physics' and tc != 'W') or
                       (rname == 'camera' and tc != 'S'))
        if wrong_write:
            ew[ci] += 1
        if bool(o['wrong_write']) != wrong_write:
            issues.append(f'scoring triple {row["triple"]} {tc}: wrong_write mismatch')
        # cross-check chosen rule outcome against all_probe_outcomes
        pr = probes[int(row['triple'])]
        ap = row['all_probe_outcomes'][pr['chosen_probe']]
        if str(lam_star) in ap['rule_by_lam'] and ap['rule_by_lam'][str(lam_star)] != rname:
            issues.append(f'scoring triple {row["triple"]} {tc}: rule != rule_by_lam[lam]')
        v = ap['verif'][rname]
        for kk, val in (('hit1', o['hit1']), ('err2', o['err2']), ('err3', o['err3'])):
            if not _close(v[kk], val, 1e-12):
                issues.append(f'scoring triple {row["triple"]} {tc}: verif {kk} inconsistent')
        per_triple.setdefault(int(row['triple']), []).append(row)
    # probes: chosen must maximise value_ctrl at lam_star; cost bookkeeping
    cost_sum = 0.0
    probe_n = 0
    move_n = cal_n = 0
    move_dist = 0.0
    for pr in probes:
        st = pr['score_table']
        vals = [float(st[q]['value_ctrl'][li]) for q in PROBE_NAMES]
        best_val = max(vals)
        chosen = pr['chosen_probe']
        if abs(float(st[chosen]['value_ctrl'][li]) - best_val) > 1e-12:
            issues.append(f'probe triple {pr["triple"]}: chosen {chosen} is not argmax value_ctrl')
        c = float(st[chosen]['cost'])
        cost_sum += c
        if chosen != 'skip':
            probe_n += 1
            spec = PROBES[chosen]
            if spec['type'] == 'static':
                cal_n += 1
            else:
                wall = pr['L0'] if spec['wall'] == 'L0' else float(spec['wall'])
                mv = abs(wall - pr['L0'])
                if mv > 0:
                    move_n += 1
                move_dist += mv
        # predicted_cause matches the W-cause outcome in scoring
        rows_t = per_triple.get(int(pr['triple']), [])
        wrow = next((x for x in rows_t if x['true_cause'] == 'W'), None)
        if wrow is not None and int(wrow['outcome']['pred']) != int(pr['predicted_cause']):
            issues.append(f'probe triple {pr["triple"]}: predicted_cause != W outcome pred')
    tp = np.diag(conf).astype(float)
    n_c = conf.sum(axis=1) + undec
    prec = np.where((tp + conf.sum(axis=0) - tp) > 0,
                    tp / np.maximum(tp + conf.sum(axis=0) - tp, 1e-12), 0.0)
    rec = tp / np.maximum(n_c, 1e-12)
    f1 = np.where((prec + rec) > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0.0)
    n_tasks = 3 * n_triples
    summ = {
        'n_triples': n_triples, 'n_tasks': n_tasks,
        'confusion_rows_true_cols_pred': conf.tolist(),
        'undecided_by_cause': undec.tolist(),
        'undecided_rate': float(undec.sum() / n_tasks),
        'precision': prec.tolist(), 'recall': rec.tolist(), 'f1': f1.tolist(),
        'macro_f1': float(f1.mean()),
        'accuracy_decided': float(tp.sum() / max(conf.sum(), 1)),
        'accuracy_all': float(tp.sum() / n_tasks),
        'nll': float(np.mean(nll)), 'brier': float(np.mean(brier)),
        'final_hit': float(np.mean(hit1)), 'old_hit': float(np.mean(old_hit)),
        'rescued_rate': float(np.mean(resc)), 'harmed_rate': float(np.mean(harm)),
        'ruler_mae': float(np.mean(err2)), 'stop_mae': float(np.mean(err3)),
        'ruler_mae_old': float(np.mean(err2_old)), 'stop_mae_old': float(np.mean(err3_old)),
        'ruler_improved_rate': float(np.mean(e2i)), 'ruler_worsened_rate': float(np.mean(e2w)),
        'stop_improved_rate': float(np.mean(e3i)), 'stop_worsened_rate': float(np.mean(e3w)),
        'error_write_count': int(ew.sum()), 'error_write_rate': float(ew.sum() / n_tasks),
        'error_write_by_cause': ew.tolist(),
        'probe_rate': float(probe_n / n_triples),
        'mean_impulse': float(sum(PROBES[pr['chosen_probe']]['J'] for pr in probes
                                  if pr['chosen_probe'] != 'skip'
                                  and PROBES[pr['chosen_probe']]['type'] == 'impact') / n_triples),
        'move_count': int(move_n), 'calibration_count': int(cal_n),
        'mean_move_distance': float(move_dist / n_triples),
        'mean_cost': float(cost_sum / n_triples),
        'rule_by_cause': rules.tolist(),
    }
    m = tr['controlled']['methods']['proposed']
    max_diff = {}
    for k, v in summ.items():
        if k not in m or m[k] is None:
            continue
        if isinstance(v, list) or isinstance(v, (int, np.integer)):
            if isinstance(v, list):
                if not np.allclose(np.asarray(v, float), np.asarray(m[k], float), atol=1e-12):
                    issues.append(f'controlled {k} mismatch')
            elif int(v) != int(m[k]):
                issues.append(f'controlled {k}: replay {v} != summary {m[k]}')
            continue
        d = abs(float(v) - float(m[k]))
        max_diff[k] = max(max_diff.get(k, 0.0), d)
        if d > 1e-9:
            issues.append(f'controlled {k}: replay {v} != summary {m[k]}')
    return {'summary': summ, 'issues': issues, 'max_diff': max_diff,
            'n_probes': len(probes), 'n_scoring': len(scoring)}


def _verify_detection(R, frozen, tr):
    issues = []
    main = frozen['detect']['main_detector']
    params = frozen['detect']['params']
    keys = ('far_per100', 'recall3', 'hits', 'misses', 'glitch_wrong_write_rate',
            'repeated_alarms', 'coverage_overall', 'stable_commit_per_seq',
            'suspicion_stable_per100', 'stable_commit_steps')
    seqs = S.make_split(CFG['seeds']['online']['formal'], CFG['counts']['online']['formal'])
    out = DT.run_detector(main, params[main], np.array([s['readings'] for s in seqs]))
    rec = DT.evaluate(seqs, {main: out}, [main])[main]
    max_diff = {}
    for k in keys:
        d = abs(float(rec[k]) - float(tr['detection'][main][k]))
        max_diff['formal.' + k] = d
        if d > 1e-12:
            issues.append(f'detection formal {k}: replay {rec[k]} != summary {tr["detection"][main][k]}')
    # stress groups
    stress_rec = {}
    for g in CFG['stress']['groups']:
        sg = S.make_split(CFG['seeds']['stress'], CFG['counts']['stress'], stress=g)
        og = DT.run_detector(main, params[main], np.array([s['readings'] for s in sg]))
        mg = DT.evaluate(sg, {main: og}, [main])[main]
        stress_rec[g] = {k: float(mg[k]) for k in keys}
        tg = tr['stress'][g].get('detection_by_group', {}).get(main)
        if tg is None:
            issues.append(f'stress {g}: missing detection_by_group[{main}]')
            continue
        for k in keys:
            d = abs(float(mg[k]) - float(tg[k]))
            max_diff[f'stress.{g}.{k}'] = d
            if d > 1e-12:
                issues.append(f'detection stress {g} {k}: replay {mg[k]} != summary {tg[k]}')
    # frozen files consistency
    df = IO.read_json(R / 'detection_formal.json')
    if df.get('params') != params:
        issues.append('detection_formal params != frozen params')
    for k in keys:
        if abs(float(df['metrics'][main][k]) - float(tr['detection'][main][k])) > 1e-12:
            issues.append(f'detection_formal.json {k} differs from transfer')
    dtj = IO.read_json(R / 'detection_tune.json')
    if dtj.get('params') != params:
        issues.append('detection_tune params != frozen params')
    for name, mm in frozen['detect']['tune_metrics'].items():
        for k in ('far_per100', 'recall3', 'glitch_wrong_write_rate'):
            if abs(float(dtj['metrics'][name][k]) - float(mm[k])) > 1e-12:
                issues.append(f'detection_tune {name}.{k} differs from frozen tune_metrics')
    return {'formal': {k: (float(rec[k]) if isinstance(rec[k], (int, float, np.floating)) else rec[k])
                       for k in keys},
            'formal_all': {name: {k: tr['detection'][name][k] for k in
                                  ('far_per100', 'recall3', 'glitch_wrong_write_rate')}
                           for name in tr['detection']},
            'stress': stress_rec, 'issues': issues, 'max_diff': max_diff}


def _verify_audit(R):
    audit = IO.read_json(R / 'audit.json')
    issues = []
    f = audit['formula']
    m, mu, e0, e1, L0v, J0v, g = M0, MU0, E0, W.E1, L0, J0, W.G
    Dv = float(J0v ** 2 / (2 * m * m * mu * g))
    x0, _ = W.stop_one(m, mu, e0, J0v, L0v)
    x1, _ = W.stop_one(m, mu, e1, J0v, L0v)
    for k, v in (('D', Dv), ('x_old', x0), ('x_weak', x1)):
        if abs(float(f[k]) - v) > 1e-12:
            issues.append(f'audit formula {k} mismatch')
    if abs(float(f['first_residual_weak_minus_old']) - (x1 - x0)) > 1e-12:
        issues.append('audit residual mismatch')
    eq = audit['equivalence']
    if eq['max_abs_yS_minus_yW_hitting'] >= 1e-9:
        issues.append('audit same-wall equivalence failed')
    for name, mv in eq['moved'].items():
        if mv['max_abs_error_vs_formula'] >= 1e-6:
            issues.append(f'audit moved wall {name} error too large')
    a345 = audit['action_set']['old_target_0.345']
    _, _, ok0 = W.terminal(m, mu, e0, IMPULSES, 0.345)
    _, _, ok1 = W.terminal(m, mu, e1, IMPULSES, 0.345)
    ids0 = [int(i) for i in np.flatnonzero(ok0)]
    ids1 = [int(i) for i in np.flatnonzero(ok1)]
    if a345['old_e0']['ids'] != ids0 or a345['weak_e1']['ids'] != ids1:
        issues.append('audit action set ids do not replay')
    if a345['intersection'] != [] or np.any(ok0 & ok1):
        issues.append('audit action sets intersect')
    if not audit['paired']['shared_noise_bitwise_equal']:
        issues.append('audit paired shared-noise test not bitwise equal')
    if audit['bounds']['first_read_only_blind_3class'] != 1.0 / 3.0:
        issues.append('audit blind bound mismatch')
    if audit['bounds']['same_wall_retest_3class_upper'] != 2.0 / 3.0:
        issues.append('audit retest bound mismatch')
    return {'issues': issues, 'formula': f, 'equivalence': eq,
            'action_set': {'old_target_0.345': a345},
            'bounds': audit['bounds'], 'paired': audit['paired'],
            'implementations': audit['implementations']}


def _verify_frozen(R, frozen, tr):
    issues = []
    # protocol digest
    proto_now = _sha(ROOT / 'hw05/protocol.json')
    if proto_now != frozen['protocol_sha256']:
        issues.append('protocol.json changed after freeze')
    # code digest
    cur_code = E._code_digests()
    if cur_code != frozen['code_sha256']:
        a = set(cur_code) | set(frozen['code_sha256'])
        diff = sorted(k for k in a if cur_code.get(k) != frozen['code_sha256'].get(k))
        issues.append(f'code changed after freeze: {diff}')
    # frozen data files
    for name, dig in frozen.get('file_digests', {}).items():
        p = Path(R) / name
        if not p.is_file() or _sha(p) != dig:
            issues.append(f'frozen file digest mismatch: {name}')
    # frozen.json digest recorded in formal transfer
    if tr.get('frozen_digest') != _sha(Path(R) / 'frozen.json'):
        issues.append('transfer frozen_digest mismatch')
    # re-derive choices from tune metrics
    base = E._select_baseline(frozen['online']['tune_metrics']['probe_methods'])
    if base != frozen['online']['baseline']:
        issues.append(f'baseline selection not reproducible: {base} vs {frozen["online"]["baseline"]}')
    main_det = E.select_main_detector(frozen['detect']['chosen'])
    if main_det != frozen['detect']['main_detector']:
        issues.append('main detector selection not reproducible')
    tt = IO.read_json(Path(R) / 'transfer_tune.json')
    lam_rows = tt['controlled'].get('lam_tuning', [])
    if lam_rows:
        best_lam = max(lam_rows, key=lambda r: (r['macro_f1'], r['final_hit'], -r['mean_cost']))['lam']
        if abs(float(best_lam) - float(frozen['design']['lam_star'])) > 1e-12:
            issues.append('lam_star not reproducible from lam_tuning')
    sh_rows = tt['controlled'].get('shallow_tuning', [])
    if sh_rows:
        best_sh = max(sh_rows, key=lambda r: (r['macro_f1'], r['final_hit'], -r['mean_cost']))['shallow']
        if best_sh != frozen['design']['shallow']:
            issues.append('shallow rule not reproducible from shallow_tuning')
    lc_rows = tt.get('lowconf_tuning', [])
    if lc_rows:
        best_lc = max(lc_rows, key=lambda r: (r['hit'], -r['cost_mean']))['threshold']
        if abs(float(best_lc) - float(frozen['online']['lowconf_threshold'])) > 1e-12:
            issues.append('lowconf threshold not reproducible')
    # pre-existing files unchanged since run creation
    env = IO.read_json(Path(R) / 'env.json')
    cur_old = W.old_files()
    old_same = (env.get('old_files') == cur_old)
    old_diff = []
    if not old_same:
        keys = set(env.get('old_files', {})) | set(cur_old)
        old_diff = sorted(k for k in keys
                          if env.get('old_files', {}).get(k) != cur_old.get(k))
        issues.append(f'pre-existing project files changed: {old_diff[:10]}')
    # protocol counts/seeds frozen
    if frozen.get('seeds') != CFG['seeds'] or frozen.get('counts') != CFG['counts']:
        issues.append('frozen seeds/counts differ from protocol')
    # formal sizes
    if int(tr['n_sequences']) != int(CFG['counts']['online']['formal']):
        issues.append('formal online count mismatch')
    if int(tr['n_triples']) != int(CFG['counts']['controlled']['formal']):
        issues.append('formal controlled count mismatch')
    return {'issues': issues, 'protocol_sha256': proto_now,
            'protocol_ok': proto_now == frozen['protocol_sha256'],
            'code_ok': cur_code == frozen['code_sha256'],
            'files_ok': not any('frozen file digest' in x for x in issues),
            'old_files_unchanged': old_same, 'old_files_checked': len(cur_old),
            'old_files_diff': old_diff[:20],
            'baseline': base, 'main_detector': main_det,
            'code_files': sorted(cur_code)}


# ------------------------------------------------------------------ tests

def _run_tests():
    cmds = [
        ('old_regression', [sys.executable, '-B', '-X', 'utf8', '-m', 'unittest', '-v',
                            'test_lab', 'hw04.test_hw04', 'hw04.test_decision']),
        ('hw04_verify', [sys.executable, '-B', '-X', 'utf8', '-m', 'hw04.verify']),
        ('hw05_tests', [sys.executable, '-B', '-X', 'utf8', '-m', 'unittest', 'discover',
                        '-s', 'hw05', '-p', 'test_*.py', '-v']),
    ]
    res = {}
    for name, cmd in cmds:
        t0 = time.time()
        try:
            p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True,
                               encoding='utf8', errors='replace', timeout=900)
            rc = int(p.returncode)
            out = (p.stdout or '') + (p.stderr or '')
        except subprocess.TimeoutExpired:
            rc = -9
            out = 'timeout'
        res[name] = {'cmd': ' '.join(cmd[1:]), 'returncode': rc,
                     'seconds': round(time.time() - t0, 2),
                     'tail': out.strip().splitlines()[-12:]}
    return res


# ------------------------------------------------------------------ cases / replay data

def _case_pack(seq, rows, pick, kind, desc):
    rows_by_step = {int(r['step']): r for r in rows}
    steps = []
    for t in range(S.STEPS):
        r = rows_by_step[t]
        st = seq['states'][t]
        cf = []
        for p in PROBE_NAMES:
            if p == 'skip':
                continue
            mean = seq['probe_means'][st][p]
            if mean is None:
                continue
            noise = float(seq['probe_noise'][t, PROBE_NAMES.index(p)])
            cf.append({'probe': p, 'mean_true': float(mean), 'noise': noise,
                       'reading_if_taken': float(mean + noise),
                       'cost': float(B.probe_cost(p, L0)),
                       'chosen': bool(p == r['probe'])})
        steps.append({
            'step': t, 'y': r['y'], 'pred': r['pred'], 'pred_model': r['pred_model'],
            'z': r['z'], 'p_change': r['p_change'], 'p_out': r['p_out'],
            'alarm': bool(r['alarm']), 'suspicion': bool(r['suspicion']),
            'probe': r['probe'], 'probe_reading': r['probe_reading'],
            'posterior': r['posterior'], 'conf': r['conf'], 'undecided': bool(r['undecided']),
            'shadow': r['shadow'], 'rule': r['rule'], 'committed': bool(r['committed']),
            'version': int(r['version']), 'model': r['model'],
            'old_action': int(r['old_action']), 'new_action': int(r['new_action']),
            'hit_old': bool(r['hit_old']), 'hit_new': bool(r['hit_new']),
            'rescued': bool(r['rescued']), 'harmed': bool(r['harmed']),
            'old_hit_prob': r['old_hit_prob'],
            'err2_old': r['err2_old'], 'err2_new': r['err2_new'],
            'err3_old': r['err3_old'], 'err3_new': r['err3_new'],
            'cost': r['cost'], 'goal': float(seq['goals'][t]),
            'task_m': float(seq['task_m'][t]), 'task_mu': float(seq['task_mu'][t]),
            'state_true': st, 'glitch': bool(seq['glitch'][t]),
            'counterfactual': cf,
        })
    return {
        'kind': kind, 'desc': desc, 'seq': int(seq['idx']), 'step': int(pick['step']),
        'group': seq['group'], 'delta': float(seq['delta']), 'e1': float(seq['e1']),
        'events': seq['events'], 'focus': int(pick['step']),
        'rows': steps,
    }


def _select_cases(holdout, formal_seqs):
    seq_map = {int(s['idx']): s for s in formal_seqs}
    by_seq = {}
    for r in holdout:
        by_seq.setdefault(int(r['seq']), []).append(r)
    cases = []
    # 1 success: committed non-keep rule that rescued a previously failing action
    cand = [r for r in holdout if r['committed'] and r['rule'] != 'keep' and r['rescued']]
    if cand:
        p = max(cand, key=lambda r: (float(r['old_hit_prob']), -int(r['step'])))
        cases.append(_case_pack(seq_map[int(p['seq'])], by_seq[int(p['seq'])], p, 'success',
                                '定向修正后，旧动作会失败的新任务被救回'))
    else:
        cases.append({'kind': 'success', 'missing': True, 'desc': '正式运行中未找到救回案例'})
    # 2 wrong write / harm
    harm = [r for r in holdout if r['harmed']]
    wrong = [r for r in holdout if r['committed'] and r['rule'] != 'keep' and
             ((r['rule'] == 'physics' and r['state'] in ('S', 'O')) or
              (r['rule'] == 'camera' and r['state'] in ('W', 'O')))]
    stable_w = [r for r in holdout if r['committed'] and r['rule'] != 'keep' and
                r['state'] == 'N' and not r['glitch']]
    if harm:
        p = max(harm, key=lambda r: (float(r['old_hit_prob']), -int(r['step'])))
        cases.append(_case_pack(seq_map[int(p['seq'])], by_seq[int(p['seq'])], p, 'wrong',
                                '修正造成损害：旧动作本可命中，新动作失败'))
    elif wrong:
        p = max(wrong, key=lambda r: (float(r['old_hit_prob']), -int(r['step'])))
        cases.append(_case_pack(seq_map[int(p['seq'])], by_seq[int(p['seq'])], p, 'wrong',
                                '错误写入：在非对应原因下改写了物理/相机参数（未造成本步损害）'))
    elif stable_w:
        p = max(stable_w, key=lambda r: (float(r['old_hit_prob']), -int(r['step'])))
        cases.append(_case_pack(seq_map[int(p['seq'])], by_seq[int(p['seq'])], p, 'wrong',
                                '稳定段错误写入（未造成本步损害）'))
    else:
        cases.append({'kind': 'wrong', 'missing': True, 'desc': '正式运行中未找到错改或损害案例'})
    # 3 should skip: undecided with no probe and still hits
    skip1 = [r for r in holdout if r['probe'] == 'skip' and r['undecided'] and r['hit_new']]
    skip2 = [r for r in holdout if r['probe'] == 'skip' and not r['suspicion'] and
             r['state'] == 'N' and r['hit_new']]
    skip3 = [r for r in holdout if r['probe'] == 'skip' and r['hit_new']]
    if skip1:
        p = skip1[0]
        cases.append(_case_pack(seq_map[int(p['seq'])], by_seq[int(p['seq'])], p, 'skip',
                                '证据不足（未决）且未试探，保留旧模型仍命中'))
    elif skip2:
        p = skip2[0]
        cases.append(_case_pack(seq_map[int(p['seq'])], by_seq[int(p['seq'])], p, 'skip',
                                '未报警、未试探，保留旧模型仍命中'))
    elif skip3:
        p = skip3[0]
        cases.append(_case_pack(seq_map[int(p['seq'])], by_seq[int(p['seq'])], p, 'skip',
                                '跳过试探，保留旧模型仍命中'))
    else:
        cases.append({'kind': 'skip', 'missing': True, 'desc': '未找到应跳过案例'})
    # 4 indistinguishable: W and S both plausible at the same step
    ind = [r for r in holdout if r['state'] in ('W', 'S') and
           float(r['posterior'][0]) >= 0.15 and float(r['posterior'][1]) >= 0.15]
    if ind:
        p = min(ind, key=lambda r: (abs(float(r['posterior'][0]) - float(r['posterior'][1])),
                                    -int(r['step'])))
        cases.append(_case_pack(seq_map[int(p['seq'])], by_seq[int(p['seq'])], p, 'indist',
                                '同一读数下 W 与 S 后验并存，单次同墙/普通读数无法区分'))
    else:
        und = [r for r in holdout if r['undecided']]
        if und:
            p = min(und, key=lambda r: float(r['conf']))
            cases.append(_case_pack(seq_map[int(p['seq'])], by_seq[int(p['seq'])], p, 'indist',
                                    '后验未决（无原因超过阈值）案例'))
        else:
            cases.append({'kind': 'indist', 'missing': True, 'desc': '未找到无法区分案例'})
    return cases


# ------------------------------------------------------------------ HTML

def _build_html(cases, meta):
    data = json.dumps({'cases': cases, 'meta': meta}, ensure_ascii=False,
                      default=lambda x: x.tolist())
    html = """<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>HW-05 证据回放（合成）</title>
<style>
body{font-family:-apple-system,"Microsoft YaHei",Arial,sans-serif;background:#f5f7fa;color:#1f2933;margin:0;padding:18px;}
h1{font-size:20px;margin:0 0 6px 0;}
.banner{background:#fff7e6;border:1px solid #ffd591;color:#874d00;padding:8px 12px;border-radius:6px;margin-bottom:12px;font-size:13px;}
.tabs{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:10px;}
.tab{padding:7px 12px;border:1px solid #cbd5e1;border-radius:6px;background:#fff;cursor:pointer;font-size:13px;}
.tab.active{background:#1d4ed8;color:#fff;border-color:#1d4ed8;}
.card{background:#fff;border:1px solid #d9e2ec;border-radius:8px;padding:12px;margin-bottom:12px;}
.desc{font-size:14px;font-weight:600;margin-bottom:6px;}
.meta{font-size:12px;color:#52606d;line-height:1.7;}
table{border-collapse:collapse;width:100%;font-size:12px;}
th,td{border-bottom:1px solid #e4e7eb;padding:4px 6px;text-align:left;white-space:nowrap;}
th{position:sticky;top:0;background:#eef2f7;z-index:1;}
.scroll{max-height:460px;overflow:auto;border:1px solid #e4e7eb;border-radius:6px;}
tr.warm{color:#9aa5b1;}
tr.hit{background:#f0fdf4;}
tr.miss{background:#fef2f2;}
tr.probe{outline:2px solid #2563eb;outline-offset:-2px;}
tr.focus{background:#eff6ff;}
.tag{display:inline-block;padding:1px 6px;border-radius:10px;font-size:11px;margin-right:4px;background:#e0e7ff;color:#1e3a8a;}
.tag.warn{background:#fee2e2;color:#991b1b;}
.tag.ok{background:#dcfce7;color:#166534;}
.post{background:#fafafa;border:1px dashed #94a3b8;border-radius:8px;padding:12px;margin-top:12px;}
.post h3{font-size:14px;margin:0 0 8px 0;}
code{background:#eef2f7;padding:1px 4px;border-radius:3px;}
</style></head><body>
<h1>HW-05 认知失效诊断与主动修正 · 证据回放</h1>
<div class="banner">合成回放（非实测）· 只读页面 · 数据来自正式运行 <b id="run"></b>。时间线只展示当步可见信息与独立评分；隐藏真值、未选干预的反事实读数只在评分后区域显示。</div>
<div class="tabs" id="tabs"></div>
<div id="view"></div>
<script>
const D = __DATA__;
const $ = (id)=>document.getElementById(id);
const f = (x,n=3)=> (x===null||x===undefined)?'—':(typeof x==='number'? x.toFixed(n): String(x));
const b = (x)=> x? '是':'否';
function render(){
  const tabs=$('tabs'); tabs.innerHTML='';
  D.cases.forEach((c,i)=>{
    const el=document.createElement('div');
    el.className='tab'+(i===cur?' active':'');
    const name={success:'成功',wrong:'错改/损害',skip:'应跳过',indist:'无法区分'}[c.kind]||c.kind;
    el.textContent=name+(c.missing?'（缺失）':'');
    el.onclick=()=>{cur=i;render();};
    tabs.appendChild(el);
  });
  const c=D.cases[cur]; const v=$('view');
  if(c.missing){ v.innerHTML='<div class="card"><div class="desc">'+c.desc+'</div></div>'; return; }
  let h='';
  h+='<div class="card"><div class="desc">'+c.desc+'</div>';
  h+='<div class="meta">序列 <code>'+c.seq+'</code> · 组别（评分后）<code>'+c.group+'</code> · 焦点步 <code>'+c.step+'</code> · 真实 δ='+f(c.delta,3)+' · 事件 '+JSON.stringify(c.events)+'</div></div>';
  // timeline public
  h+='<div class="card"><div class="desc">时间线（步 0–11 为预热标定，不计分；步 12–79 每步发布新任务并独立评分）</div><div class="scroll"><table><thead><tr>'+
     ['步','读数 y','冻结预测均值 [95%区间]','p_change','p_out','报警/质疑','试探(读数)','后验 W/S/O','未决','动作 旧→新','改动 rule v','新目标 g','独立得分','err2 旧→新','err3 旧→新'].map(x=>'<th>'+x+'</th>').join('')+
     '</tr></thead><tbody>';
  c.rows.forEach(r=>{
    const cls=[]; if(r.step<12)cls.push('warm'); if(r.step===c.focus)cls.push('focus');
    if(r.step>=12){cls.push(r.hit_new?'hit':'miss');}
    if(r.probe!=='skip')cls.push('probe');
    const pr=r.probe==='skip'?'跳过':(r.probe+'('+f(r.probe_reading,3)+')');
    const post=r.posterior.map(x=>f(x,2)).join('/');
    const act=r.old_action+'→'+r.new_action;
    const chg=r.committed? (r.rule+' v'+r.version) : ('保留 v'+r.version);
    h+='<tr class="'+cls.join(' ')+'">'+
      '<td>'+r.step+'</td><td>'+f(r.y,4)+'</td><td>'+f(r.pred[0],4)+' ['+f(r.pred[2],3)+', '+f(r.pred[3],3)+']</td>'+
      '<td>'+f(r.p_change,2)+'</td><td>'+f(r.p_out,2)+'</td><td>'+(r.alarm?'报警':'—')+(r.suspicion?' 质疑':'')+'</td>'+
      '<td>'+pr+'</td><td>'+post+'</td><td>'+b(r.undecided)+'</td><td>'+act+'</td><td>'+chg+'</td>'+
      '<td>'+f(r.goal,3)+'</td><td>'+(r.step<12?'—':(r.hit_new?'命中':'未中'))+'</td>'+
      '<td>'+f(r.err2_old,3)+'→'+f(r.err2_new,3)+'</td><td>'+f(r.err3_old,3)+'→'+f(r.err3_new,3)+'</td></tr>';
  });
  h+='</tbody></table></div></div>';
  // post-score truth panel
  const fr=c.rows[c.focus];
  h+='<div class="post"><h3>评分后揭示（隐藏真值 · 未选干预的反事实）</h3>';
  h+='<div class="meta">焦点步 '+c.step+' 隐藏状态 <code>'+fr.state_true+'</code> · 真实读数均值（按真值）· 旧动作命中 '+b(fr.hit_old)+'（旧模型命中概率 '+f(fr.old_hit_prob,2)+'）· 新动作命中 '+b(fr.hit_new)+' · 改动 '+fr.rule+' v'+fr.version+'</div>';
  h+='<table><thead><tr><th>候选干预</th><th>该步成本</th><th>真实原因下的无噪均值</th><th>预抽噪声</th><th>若执行将读到的值</th><th>是否被选</th></tr></thead><tbody>';
  fr.counterfactual.forEach(x=>{
    h+='<tr><td>'+x.probe+'</td><td>'+f(x.cost,4)+'</td><td>'+f(x.mean_true,4)+'</td><td>'+f(x.noise,4)+'</td><td>'+f(x.reading_if_taken,4)+'</td><td>'+(x.chosen?'<span class="tag ok">已选</span>':'<span class="tag">未选</span>')+'</td></tr>';
  });
  h+='</tbody></table>';
  h+='<div class="meta" style="margin-top:8px">旧模型: '+JSON.stringify(fr.shadow)+' · 新模型: '+JSON.stringify(fr.model)+'</div>';
  h+='</div>';
  v.innerHTML=h;
}
let cur=0;
$('run').textContent=D.meta.run;
render();
</script></body></html>"""
    return html.replace('__DATA__', data)


# ------------------------------------------------------------------ report

def _build_report(metrics):
    m = metrics
    rid = m['run_id']
    L = []
    A = L.append
    A(f'# HIDDEN WORLD · 隐界｜HW-05 认知失效诊断与主动修正裁决报告（{rid}）')
    A('')
    A(f"- 生成时间：{m['timestamp']}　运行目录：`{m['run_rel']}`　模式：合成实验（非实物实测）")
    A(f"- 协议 SHA256：`{m['frozen']['protocol_sha256']}`　冻结文件 SHA256：`{m['hashes']['frozen_sha256']}`")
    A(f"- 环境：Python {m['env']['python'].split()[0]} · NumPy {m['env']['numpy']} · 仅标准库 + NumPy")
    A('- 说明：本报告由 `hw05.verify` 根据原始行动重放与隐藏环境自动生成；数值门槛均为内部工程取舍，非赛事要求。')
    A('')
    A('## 一、三项结论')
    A('')
    A('| 结论 | 判定 | 关键数字 |')
    A('|---|---|---|')
    con = m['conclusions']
    A(f"| 能否及时报警（在线发现旧认知失效） | {con['alarm']['verdict']} | 正式集主检测器 {con['alarm']['main_detector']}：稳定误报 {con['alarm']['far_per100']:.2f}/100 步，3 步内召回 {con['alarm']['recall3']:.3f}（目标 ≤2 且 ≥0.80）；相对最佳简单法召回差 {con['alarm']['vs_best_simple']:+.3f} |")
    A(f"| 能否区别原因（一次主动干预） | {con['diagnose']['verdict']} | 受控正式集 proposed 宏 F1 {con['diagnose']['proposed_macro_f1']:.3f}；对同墙复测增益 {con['diagnose']['gain_vs_retest']:+.3f}（目标 ≥0.10）；最佳固定实验 {con['diagnose']['best_fixed']} 宏 F1 {con['diagnose']['best_fixed_macro_f1']:.3f}、净收益差 {con['diagnose']['net_vs_best_fixed']:+.4f} |")
    A(f"| 能否改善新任务（在线闭环与迁移） | {con['repair']['verdict']} | 主比较 proposed − {con['repair']['baseline']} 命中差 {con['repair']['diff']*100:+.2f}pp，95% CI [{con['repair']['ci95'][0]*100:+.2f}, {con['repair']['ci95'][1]*100:+.2f}]pp（门槛 ≥+2pp 且下界 >0）；候选命中 {con['repair']['candidate_hit']*100:.2f}% |")
    A('')
    A('## 二、01 等观测反例与信息边界')
    A('')
    a = m['audit']
    f = a['formula']
    A(f"- 公式输入：m={f['inputs']['m']}, μ={f['inputs']['mu']}, g={f['inputs']['g']}, e₀={f['inputs']['e0']}, e₁={f['inputs']['e1']}, L₀={f['inputs']['L0']}, J₀={f['inputs']['J0']}, σ={f['inputs']['sigma']}")
    A(f"- 自由停距 D={f['D']:.12f} m，旧停点 x(e₀)={f['x_old']:.12f} m，弱挡板停点 x(e₁)={f['x_weak']:.12f} m，单次残差 {f['first_residual_weak_minus_old']:.12f} m（{f['first_residual_sigma']:.2f}σ）")
    A(f"- 相机漂移：s={f['s']:.12f}，中心 L₀，a={f['camera_a']:.12f} m；静止已知原点校准偏移 {f['static_origin_offset_S']:.12f} m（{f['static_origin_sigma']:.2f}σ）")
    A(f"- 同墙等价：{a['equivalence']['hitting_actions']} 个碰墙动作上 max|y_S−y_W|={a['equivalence']['max_abs_yS_minus_yW_hitting']:.3e} m（<1e-9 通过）；未碰墙动作差 {a['equivalence']['max_abs_yS_minus_yW_non_hitting']:.4f} m（等价仅限碰墙停止）")
    mv = a['equivalence']['moved']
    A(f"- 移墙分离：L′=0.20 m 差 {mv['move_low']['formula']:.8f} m，公式误差 {mv['move_low']['max_abs_error_vs_formula']:.3e} m；L′=0.80 m 差 {mv['move_high']['formula']:.8f} m，误差 {mv['move_high']['max_abs_error_vs_formula']:.3e} m（<1e-6 通过）")
    t345 = a['action_set']['old_target_0.345']
    A(f"- 旧目标 0.345 m：e₀ 成功动作 {t345['old_e0']['ids']}（{t345['old_e0']['n']} 个，J={t345['old_e0']['impulse_min']:.3f}–{t345['old_e0']['impulse_max']:.3f} N·s），e₁ 成功动作 {t345['weak_e1']['ids']}（{t345['weak_e1']['n']} 个，J={t345['weak_e1']['impulse_min']:.3f}–{t345['weak_e1']['impulse_max']:.3f} N·s），交集 {t345['intersection']}；已用 1.40 s 精确轨迹独立复核")
    A(f"- 信息上界：首读盲判 1/3；同墙复测后三分类上界 2/3（W/S 仍不可分）；移墙理想上界 Φ(|Δ|/2σ)：0.20 m 为 {a['bounds']['moved_wall_W_vs_S_ideal']['move_low']:.3f}，0.80 m 为 {a['bounds']['moved_wall_W_vs_S_ideal']['move_high']:.3f}；静态校准 S 对其它 {a['bounds']['calibration_S_vs_others_ideal']:.4f}")
    A(f"- 配对噪声：共享噪声逐位相等={a['paired']['shared_noise_bitwise_equal']}（max diff {a['paired']['shared_noise_max_abs_diff']:.1e}）；独立噪声差 sd={a['paired']['independent_noise_diff_sd']:.4f} m（√2σ≈{np.sqrt(2)*SIGMA:.4f}）")
    A('')
    A('## 三、02 在线发现失效')
    A('')
    A(f"调参集（seed {CFG['seeds']['online']['tune']}，{CFG['counts']['online']['tune']} 条）在稳定误报 ≤2/100 步约束下按 3 步内召回选择参数并冻结；主检测器为 **{m['online']['main_detector']}**。")
    A('')
    A('| 检测器 | 调参集 误报/100 | 调参集 召回@3 | 正式集 误报/100 | 正式集 召回@3 | 正式集 毛刺错写率 |')
    A('|---|---|---|---|---|---|')
    for name, fm in m['detection']['formal_all'].items():
        tm = m['detection']['tune'][name]
        A(f"| {name} | {tm['far_per100']:.2f} | {tm['recall3']:.3f} | {fm['far_per100']:.2f} | {fm['recall3']:.3f} | {fm['glitch_wrong_write_rate']:.3f} |")
    A('')
    A(f"- 正式集主检测器：稳定误报 {m['detection']['formal']['far_per100']:.2f}/100 步（目标 ≤2），3 步内召回 {m['detection']['formal']['recall3']:.3f}（目标 ≥0.80），漏报 {m['detection']['formal']['misses']} 次，重复报警 {m['detection']['formal']['repeated_alarms']} 次，预测区间覆盖率 {m['detection']['formal']['coverage_overall']:.3f}")
    A(f"- 与最佳简单法（z/two/cusum/bocpd 中正式集召回最高且误报≤2 者）召回差：{m['conclusions']['alarm']['vs_best_simple']:+.3f}（{m['conclusions']['alarm']['best_simple']}）")
    A('')
    A('## 四、03 一次主动干预与原因识别（受控诊断线）')
    A('')
    ct = m['controlled']
    A(f"受控正式集：seed {CFG['seeds']['controlled']['formal']}，{ct['n_triples']} 个等价三元组（{ct['n_triples']*3} 个任务）；冻结 λ={m['controlled_lam']}，浅规则 {ct['shallow']}；网格加密复核选择一致率 {ct['grid_check']['choice_agreement']:.3f}、最大价值差 {ct['grid_check']['max_abs_value_diff']:.4f}")
    A('')
    A('| 方法 | 宏 F1 | 终局命中 | 旧模型命中 | 错改率 | 未决率 | 平均成本 | 救回率 | 受害率 |')
    A('|---|---|---|---|---|---|---|---|---|')
    for name, mm in ct['methods'].items():
        A(f"| {name} | {mm['macro_f1']:.3f} | {mm['final_hit']:.3f} | {mm['old_hit']:.3f} | {mm['error_write_rate']:.3f} | {mm['undecided_rate']:.2f} | {mm['mean_cost']:.4f} | {mm['rescued_rate']:.3f} | {mm['harmed_rate']:.3f} |")
    A('')
    pr = ct['methods']['proposed']
    A(f"- proposed 混淆矩阵（行=真因 W/S/O，列=预测 W/S/O；未决 {pr['undecided_by_cause']}）：{pr['confusion_rows_true_cols_pred']}")
    A(f"- 各类召回 W/S/O = {', '.join(f'{v:.3f}' for v in pr['recall'])}；NLL {pr['nll']:.3f}，Brier {pr['brier']:.3f}；错误持久写入 {pr['error_write_count']} 次（按原因 {pr['error_write_by_cause']}）")
    A(f"- 与同墙复测（retest 宏 F1 {ct['methods']['retest']['macro_f1']:.3f}）相比宏 F1 增益 {con['diagnose']['gain_vs_retest']:+.3f}（辅助目标 ≥0.10）")
    A(f"- 最佳固定实验（按宏 F1）：{con['diagnose']['best_fixed']} 宏 F1 {con['diagnose']['best_fixed_macro_f1']:.3f}、终局命中 {ct['methods'][con['diagnose']['best_fixed']]['final_hit']:.3f}；proposed 宏 F1 差 {pr['macro_f1'] - con['diagnose']['best_fixed_macro_f1']:+.3f}，按终局命中−平均成本计的净收益差 {con['diagnose']['net_vs_best_fixed']:+.4f}")
    A(f"- 成本敏感性（proposed 在成本倍率下的宏 F1 / 终局命中 / 平均成本）：" + '；'.join(f"×{r['cost_scale']:.1f}: {r['macro_f1']:.3f}/{r['final_hit']:.3f}/{r['mean_cost']:.4f}" for r in ct.get('cost_sensitivity', [])))
    A('')
    A('## 五、04 定向修正与迁移（在线闭环）')
    A('')
    on = m['online']
    A(f"正式集：seed {CFG['seeds']['online']['formal']}，{CFG['counts']['online']['formal']} 条序列 × 80 步（预热 12 步，计分 68 步）；主检测器 {on['main_detector']}，λ={on['lam_star']}，低置信阈值 {on['lowconf_threshold']}，主预算 {MAIN_BUDGET} 次/80 步。")
    A('')
    A('| 选点方法（预算 8，targeted 修正） | 命中 | 旧模型命中 | 平均成本 | 平均试探 | 救回率 | 受害率 | 稳定段提交 | 毛刺错写率 |')
    A('|---|---|---|---|---|---|---|---|---|')
    for name, mm in on['probe_methods'].items():
        A(f"| {name} | {mm['hit']:.4f} | {mm['hit_old']:.4f} | {mm['cost_mean']:.4f} | {mm['probe_count_mean']:.2f} | {mm['rescued']:.4f} | {mm['harmed']:.4f} | {mm['stable_commits']} | {mm['glitch_wrong_write_rate'] if mm['glitch_wrong_write_rate'] is not None else '缺失'} |")
    A('')
    A('| 修正方法（同一 proposed 读数轨迹） | 命中 | 旧模型命中 | 救回率 | 受害率 | 标尺 MAE 旧→新 | 停点 MAE 旧→新 | 稳定段提交 | 毛刺错写率 |')
    A('|---|---|---|---|---|---|---|---|---|')
    for name, mm in on['repair_methods'].items():
        A(f"| {name} | {mm['hit']:.4f} | {mm['hit_old']:.4f} | {mm['rescued']:.4f} | {mm['harmed']:.4f} | {mm['err2_mae_old']:.4f}→{mm['err2_mae']:.4f} | {mm['err3_mae_old']:.4f}→{mm['err3_mae']:.4f} | {mm['stable_commits']} | {mm['glitch_wrong_write_rate'] if mm['glitch_wrong_write_rate'] is not None else '缺失'} |")
    A('')
    A('| 检测器（proposed，预算 8） | 命中 | 平均成本 | 平均试探 |')
    A('|---|---|---|---|')
    for name, mm in on['detectors'].items():
        A(f"| {name} | {mm['hit']:.4f} | {mm['cost_mean']:.4f} | {mm['probe_count_mean']:.2f} |")
    A('')
    A('| 预算上限 | 命中 | 平均成本 | 平均试探 | 移墙/校准均值 |')
    A('|---|---|---|---|---|')
    for bkey in sorted(on['budgets'], key=lambda x: int(x)):
        mm = on['budgets'][bkey]
        A(f"| {bkey} | {mm['hit']:.4f} | {mm['cost_mean']:.4f} | {mm['probe_count_mean']:.2f} | {mm['move_count_mean']:.2f}/{mm['cal_count_mean']:.2f} |")
    A('')
    hp = on['probe_methods']['proposed']
    A(f"- 离线上限：强制给定异常时刻（同检测器/同预算）命中 {on['oracle']['forced_timing']['hit']:.4f}；已知真实世界与目标（离线）命中 {on['oracle']['known_truth_hit']:.4f}；自主检测主方案命中 {hp['hit']:.4f}")
    A(f"- 高置信组（异常读数前旧模型命中概率 ≥0.80，共 {hp['high_n']} 步）：新模型命中 {hp['high_hit']:.4f}，旧模型命中 {hp['high_hit_old']:.4f}，救回 {hp['high_rescued']} 次，受害 {hp['high_harmed']} 次")
    A(f"- 错改损害（proposed）：受害率 {hp['harmed']:.4f}，救回率 {hp['rescued']:.4f}；标尺 MAE {hp['err2_mae_old']:.4f}→{hp['err2_mae']:.4f}，停点 MAE {hp['err3_mae_old']:.4f}→{hp['err3_mae']:.4f}；标尺改善/变差率 {hp['err2_improved_rate']:.3f}/{hp['err2_worsened_rate']:.3f}，停点改善/变差率 {hp['err3_improved_rate']:.3f}/{hp['err3_worsened_rate']:.3f}")
    A(f"- 分状态命中（N/W/S）：" + '；'.join(f"{st}: 新 {hp['by_state'][st]['hit']:.4f} / 旧 {hp['by_state'][st]['hit_old']:.4f}（n={hp['by_state'][st]['n_steps']}）" for st in ('N','W','S') if hp['by_state'][st]['hit'] is not None))
    A('')
    A('## 六、05 主检验、压力组与复现')
    A('')
    p = m['primary']
    A(f"**唯一主比较**：在线正式集 128 条序列预热后 68 步真实新任务命中率，候选 proposed 对调参冠军基线 **{p['baseline']}**（调参集按命中率、−成本选出）。按序列在四组内分层配对重抽 {p['bootstrap']['n_boot']} 次（seed {CFG['seeds']['bootstrap']}）。")
    A('')
    A('| 项目 | 候选 proposed | 基线 ' + p['baseline'] + ' | 差（候选−基线） |')
    A('|---|---|---|---|')
    A(f"| 正式集命中率 | {p['candidate_hit']:.4f} | {p['baseline_hit']:.4f} | {p['diff']*100:+.3f}pp |")
    A(f"| 95% 分层配对 bootstrap 区间 | — | — | [{p['ci95'][0]*100:+.3f}, {p['ci95'][1]*100:+.3f}]pp |")
    A(f"| 平均试探次数 | {p['candidate_probe_mean']:.2f} | {p['baseline_probe_mean']:.2f} | {p['candidate_probe_mean']-p['baseline_probe_mean']:+.2f} |")
    A(f"| 平均成本 | {p['candidate_cost_mean']:.4f} | {p['baseline_cost_mean']:.4f} | {p['candidate_cost_mean']-p['baseline_cost_mean']:+.4f} |")
    A('')
    A('| 主检验门槛 | 要求 | 实际 | 是否达到 |')
    A('|---|---|---|---|')
    A(f"| 命中率差 | ≥ +2.00pp | {p['diff']*100:+.3f}pp | {'达到' if p['checks']['delta_ge_min'] else '未达到'} |")
    A(f"| 95% 区间下界 | > 0 | {p['ci95'][0]*100:+.3f}pp | {'达到' if p['checks']['ci_lower_gt_zero'] else '未达到'} |")
    A(f"| 正式集稳定误报 | ≤ 2/100 步 | {m['detection']['formal']['far_per100']:.2f}/100 步 | {'达到' if p['checks']['far_le_limit'] else '未达到'} |")
    A(f"| 稳定段命中下降（基线−候选） | ≤ 1.00pp | {(p['baseline_stable_hit']-p['candidate_stable_hit'])*100:+.3f}pp | {'达到' if p['checks']['stable_drop_ok'] else '未达到'} |")
    A(f"| **主检验总判定** | 四项全达到 | — | **{'通过' if p['passed'] else '未通过'}** |")
    A('')
    A('**压力组**（seed 85107，独立子流，每组 32 条；均用冻结参数与预算 8）：')
    A('')
    A('| 压力组 | proposed 命中 | 基线 命中 | 差 | proposed 受害率 | proposed 毛刺错写率 | 检测误报/100 | 检测召回@3 |')
    A('|---|---|---|---|---|---|---|---|')
    for g, v in m['stress'].items():
        dd = v['proposed']['hit'] - v['baseline']['hit']
        A(f"| {g} | {v['proposed']['hit']:.4f} | {v['baseline']['hit']:.4f} | {dd*100:+.2f}pp | {v['proposed']['harmed']:.4f} | {v['proposed']['glitch_wrong_write_rate'] if v['proposed']['glitch_wrong_write_rate'] is not None else '缺失'} | {v['detection_far']:.2f} | {v['detection_recall']:.3f} |")
    A('')
    A('**核验与复算**（不信任汇总字段）：')
    A('')
    rp = m['replay']
    A(f"- 从 `actions.jsonl` 的 {rp['n_rows']} 条原始行动在隐藏环境重放 {rp['n_runs']} 个运行（选点/修正/检测器/预算/离线上限/四压力组），与 `transfer.json` 汇总的最大绝对差：命中 {rp['max_diff'].get('hit', 0):.2e}，成本 {rp['max_diff'].get('cost_mean', 0):.2e}，稳定段命中 {rp['max_diff'].get('stable_hit', 0):.2e}；违规 {len(rp['issues'])} 条")
    A(f"- 主检验由重放序列命中重新计算：diff={rp['primary']['diff']*100:+.3f}pp，CI [{rp['primary']['ci95'][0]*100:+.3f}, {rp['primary']['ci95'][1]*100:+.3f}]pp，与汇总一致={rp['primary']['matches_summary']}")
    A(f"- `holdout.jsonl` 逐行重放 {rp['holdout']['n_rows']} 行：hit_new/hit_old/rescued/harmed、err2/err3（标尺与停点）、pred_model、模型版本链均重算，最大差 {rp['holdout']['max_abs_diff']:.2e}，违规 {len(rp['holdout']['issues'])} 条")
    A(f"- 受控正式集 `scoring_formal.jsonl` 重算 proposed 宏 F1 {rp['controlled']['summary']['macro_f1']:.4f}（汇总 {rp['controlled']['summary_ref']['macro_f1']:.4f}），最终命中 {rp['controlled']['summary']['final_hit']:.4f}，违规 {len(rp['controlled']['issues'])} 条")
    A(f"- 检测正式集与四压力组按冻结参数重跑，最大差 {max(list(rp['detection']['max_diff'].values()) + [0.0]):.2e}，违规 {len(rp['detection']['issues'])} 条")
    A(f"- 冻结校验：协议摘要一致={m['frozen']['protocol_ok']}，代码摘要一致={m['frozen']['code_ok']}，冻结文件摘要一致={m['frozen']['files_ok']}，旧项目文件未变={m['frozen']['old_files_unchanged']}（核对 {m['frozen']['old_files_checked']} 个文件）")
    A('')
    A('**测试与耗时**：')
    A('')
    A('| 步骤 | 命令 | 退出码 | 耗时(s) |')
    A('|---|---|---|---|')
    for name, t in m['tests'].items():
        A(f"| {name} | `{t['cmd']}` | {t['returncode']} | {t['seconds']:.1f} |")
    A(f"| verify | `python -B -X utf8 -m hw05.verify --run {m['run_rel']}` | 0 | {m['verify_seconds']:.1f} |")
    A('')
    A(f"- 阶段耗时：tune 总计 {m['timing']['tune_sec']:.1f}s，formal 总计 {m['timing']['formal_sec']:.1f}s；完整运行与测试退出码见上表及 `metrics.json`")
    A(f"- 完整性：`{m['run_rel']}/SHA256SUMS.txt` 覆盖运行目录全部文件；只读回放见 `研究/HW05证据回放_{rid}.html`")
    A('')
    A('## 七、四个真实运行案例（正式集）')
    A('')
    for c in m['cases']:
        nm = {'success': '成功', 'wrong': '错改/损害', 'skip': '应跳过', 'indist': '无法区分'}[c['kind']]
        if c.get('missing'):
            A(f"- **{nm}**：缺失（{c['desc']}）")
        else:
            A(f"- **{nm}**：序列 {c['seq']} 第 {c['step']} 步（组别 {c['group']}，真实 δ={c['delta']:.3f}）—— {c['desc']}；旧动作命中 {_fmt(c['hit_old'])}，新动作命中 {_fmt(c['hit_new'])}，规则 {c['rule']} v{c['version']}，后验 W/S/O={c['posterior']}")
    A('')
    A('## 八、计划门槛与实际结果对照')
    A('')
    A('| 编号 | 门槛 | 要求 | 实际 | 结果 |')
    A('|---|---|---|---|---|')
    for row in m['thresholds']:
        A(f"| {row['id']} | {row['item']} | {row['target']} | {row['actual']} | {row['status']} |")
    A('')
    A('## 九、可撤回结论与触发条件')
    A('')
    for w in m['withdrawal']:
        A(f"- [{'已触发' if w['triggered'] else '未触发'}] {w['condition']} → {w['action']}")
    A('')
    A('## 十、局限与下一步')
    A('')
    for s in m['limitations']:
        A(f"- {s}")
    A('')
    A(f"*本报告由 `hw05/verify.py` 自动生成，运行标识 `{rid}`；所有数字可从 `{m['run_rel']}/metrics.json`、`transfer.json`、`frozen.json`、`actions.jsonl` 与隐藏环境种子复算。*")
    return '\n'.join(L) + '\n'


# ------------------------------------------------------------------ main

def run(R):
    t0 = time.time()
    R = Path(R)
    rid = R.name.split('_', 1)[1] if R.name.startswith('hw05_') else R.name
    frozen = IO.read_json(R / 'frozen.json')
    tr = IO.read_json(R / 'transfer.json')
    env = IO.read_json(R / 'env.json')
    main_detector = frozen['detect']['main_detector']
    baseline = frozen['online']['baseline']
    formal_seqs = S.make_split(CFG['seeds']['online']['formal'], CFG['counts']['online']['formal'])

    frozen_chk = _verify_frozen(R, frozen, tr)
    audit_chk = _verify_audit(R)
    act_chk = _verify_actions(R, tr, formal_seqs, main_detector)
    hold_chk = _verify_holdout(R, formal_seqs, tr)
    ctrl_chk = _verify_controlled(R, tr)
    det_chk = _verify_detection(R, frozen, tr)

    # primary recomputed from replayed raw actions
    rep_prop = act_chk['by_run']['probe:proposed']
    rep_base = act_chk['by_run'][f'probe:{baseline}']
    boot = E.paired_bootstrap(rep_prop['seq_hits'], rep_base['seq_hits'], rep_prop['groups'],
                              n_boot=int(CFG['evaluate']['primary']['bootstrap']),
                              seed=CFG['seeds']['bootstrap'])
    p_sum = tr['primary']
    boot_match = (_close(boot['diff'], p_sum['bootstrap']['diff'], 1e-12) and
                  _close(boot['lo'], p_sum['bootstrap']['lo'], 1e-12) and
                  _close(boot['hi'], p_sum['bootstrap']['hi'], 1e-12))
    if not boot_match:
        act_chk['issues'].append('primary bootstrap differs from summary')
    cand_stable = rep_prop['agg']['stable_hit']
    base_stable = rep_base['agg']['stable_hit']
    checks = {
        'delta_ge_min': bool(boot['diff'] >= CFG['evaluate']['primary']['min_delta']),
        'ci_lower_gt_zero': bool(boot['lo'] > CFG['evaluate']['primary']['ci_lower']),
        'far_le_limit': bool(det_chk['formal']['far_per100'] <=
                             CFG['evaluate']['primary']['far_limit_per100']),
        'stable_drop_ok': bool((base_stable - cand_stable) <=
                               CFG['evaluate']['primary']['stable_drop_limit']),
    }
    passed = bool(all(checks.values()))
    if checks != p_sum['checks']:
        act_chk['issues'].append('primary checks differ from summary')
    if bool(passed) != bool(p_sum['passed']):
        act_chk['issues'].append('primary passed differs from summary')

    tests = _run_tests()
    tests_ok = all(t['returncode'] == 0 for t in tests.values())

    # ---- controlled summary / thresholds
    ct = tr['controlled']
    methods = ct['methods']
    fixed = ['retest', 'light', 'heavy', 'move_low', 'move_high', 'calibrate']
    best_fixed = max(fixed, key=lambda n: (methods[n]['macro_f1'], methods[n]['final_hit'],
                                           -methods[n]['mean_cost']))
    def net(m):
        return float(m['final_hit']) - float(m['mean_cost'])
    best_fixed_net = max(fixed, key=lambda n: (net(methods[n]), n))
    proposed_net = net(methods['proposed'])
    net_diff = proposed_net - net(methods[best_fixed_net])
    gain_retest = methods['proposed']['macro_f1'] - methods['retest']['macro_f1']

    # ---- detection summary
    det_formal = det_chk['formal']
    simple = ['z', 'two', 'cusum', 'bocpd']
    feas_simple = [n for n in simple if tr['detection'][n]['far_per100'] <= 2.0]
    best_simple = max(feas_simple, key=lambda n: tr['detection'][n]['recall3']) if feas_simple else max(simple, key=lambda n: tr['detection'][n]['recall3'])
    vs_best_simple = det_formal['recall3'] - tr['detection'][best_simple]['recall3']

    # ---- stress summary
    stress_sum = {}
    for g, v in tr['stress'].items():
        dg = v.get('detection_by_group', {}).get(main_detector, {})
        stress_sum[g] = {
            'proposed': v['proposed'], 'baseline': v['baseline'],
            'detection_far': float(dg.get('far_per100', float('nan'))),
            'detection_recall': float(dg.get('recall3', float('nan'))),
        }

    # ---- cases
    cases_full = _select_cases(hold_chk['rows'], formal_seqs)
    cases_summary = []
    for c in cases_full:
        if c.get('missing'):
            cases_summary.append(c)
            continue
        fr = c['rows'][c['focus']]
        cases_summary.append({
            'kind': c['kind'], 'desc': c['desc'], 'seq': c['seq'], 'step': c['step'],
            'group': c['group'], 'delta': c['delta'],
            'hit_old': fr['hit_old'], 'hit_new': fr['hit_new'],
            'rule': fr['rule'], 'version': fr['version'],
            'posterior': [round(float(v), 3) for v in fr['posterior']],
            'old_hit_prob': fr['old_hit_prob'],
            'probe': fr['probe'], 'probe_reading': fr['probe_reading'],
            'y': fr['y'], 'goal': fr['goal'],
            'state_true': fr['state_true'],
        })

    # ---- thresholds table
    th = []
    def add_t(id_, item, target, actual, passed_):
        status = '已通过' if passed_ else '未通过'
        th.append({'id': id_, 'item': item, 'target': target, 'actual': actual,
                   'status': status, 'passed': bool(passed_)})
    add_t('01', '同墙 W/S 读数差', '< 1e-9 m',
          f"{audit_chk['equivalence']['max_abs_yS_minus_yW_hitting']:.3e} m",
          audit_chk['equivalence']['max_abs_yS_minus_yW_hitting'] < 1e-9)
    add_t('01', '移墙差与公式误差', '< 1e-6 m',
          f"{max(v['max_abs_error_vs_formula'] for v in audit_chk['equivalence']['moved'].values()):.3e} m",
          all(v['max_abs_error_vs_formula'] < 1e-6 for v in audit_chk['equivalence']['moved'].values()))
    add_t('01', '旧目标 0.345 动作集交集', '空集',
          '空集' if audit_chk['action_set']['old_target_0.345']['intersection'] == [] else '非空',
          audit_chk['action_set']['old_target_0.345']['intersection'] == [])
    add_t('01', '配对共享噪声逐位相等', 'True',
          str(audit_chk['paired']['shared_noise_bitwise_equal']),
          bool(audit_chk['paired']['shared_noise_bitwise_equal']))
    tune_main = frozen['detect']['tune_metrics'][main_detector]
    add_t('02', '调参集主检测器稳定误报', '≤ 2/100 步',
          f"{tune_main['far_per100']:.2f}/100", tune_main['far_per100'] <= 2.0)
    add_t('02', '正式集主检测器稳定误报', '≤ 2/100 步',
          f"{det_formal['far_per100']:.2f}/100", det_formal['far_per100'] <= 2.0)
    add_t('02', '正式集主检测器 3 步内召回', '≥ 0.80',
          f"{det_formal['recall3']:.3f}", det_formal['recall3'] >= 0.80)
    add_t('03', '受控宏 F1 对同墙复测增益', '≥ 0.10',
          f"{gain_retest:+.3f}（{methods['proposed']['macro_f1']:.3f} − {methods['retest']['macro_f1']:.3f}）",
          gain_retest >= 0.10)
    add_t('03', '对最佳固定实验正向净收益', '> 0（命中−成本）',
          f"{net_diff:+.4f}（proposed {proposed_net:.4f} − {best_fixed_net} {net(methods[best_fixed_net]):.4f}）",
          net_diff > 0)
    add_t('03', 'proposed 宏 F1 不低于最佳固定实验（参考）', '≥ 0',
          f"{methods['proposed']['macro_f1'] - methods[best_fixed]['macro_f1']:+.3f}（最佳固定 {best_fixed}）",
          methods['proposed']['macro_f1'] >= methods[best_fixed]['macro_f1'])
    add_t('04', '主比较命中率差', '≥ +2.00pp', f"{boot['diff']*100:+.3f}pp",
          checks['delta_ge_min'])
    add_t('04', '主比较 95% 区间下界', '> 0', f"{boot['lo']*100:+.3f}pp",
          checks['ci_lower_gt_zero'])
    add_t('04', '稳定段命中下降', '≤ 1.00pp',
          f"{(base_stable - cand_stable)*100:+.3f}pp", checks['stable_drop_ok'])
    add_t('04', '预算合规（每序列≤8、每步≤1）', '无违规',
          f"违规 {len(act_chk['issues']) + len(hold_chk['issues'])} 条（含重放/预算/一致性）",
          len(act_chk['issues']) == 0 and len(hold_chk['issues']) == 0)
    add_t('05', '原始行动重放与汇总一致', '最大差 ≤1e-9',
          f"{max([v for v in act_chk['max_diff'].values()] + [0.0]):.2e}",
          len(act_chk['issues']) == 0)
    add_t('05', 'holdout 逐行重放一致', '最大差 ≤1e-9',
          f"{max([v for v in hold_chk['max_diff'].values()] + [0.0]):.2e}",
          len(hold_chk['issues']) == 0)
    add_t('05', '冻结协议/代码/文件摘要', '全部一致',
          f"协议 {m_bool(frozen_chk['protocol_ok'])} / 代码 {m_bool(frozen_chk['code_ok'])} / 文件 {m_bool(frozen_chk['files_ok'])}",
          frozen_chk['protocol_ok'] and frozen_chk['code_ok'] and frozen_chk['files_ok'])
    add_t('05', '旧项目文件未改动', '摘要完全一致',
          f"{frozen_chk['old_files_checked']} 个文件，一致={m_bool(frozen_chk['old_files_unchanged'])}",
          frozen_chk['old_files_unchanged'])
    add_t('05', '旧回归、hw04.verify、hw05 单测', '退出码均为 0',
          '; '.join(f"{k}={v['returncode']}" for k, v in tests.items()), tests_ok)

    # ---- conclusions
    alarm_verdict = '达到' if (det_formal['far_per100'] <= 2.0 and det_formal['recall3'] >= 0.80) else '未达到'
    diag_pass = (gain_retest >= 0.10) and (net_diff > 0)
    diag_verdict = '达到辅助目标' if diag_pass else '未达到（自适应实验设计未超过最佳固定实验）'
    repair_verdict = '主检验通过' if passed else '主检验未通过（保留负结果与强基线）'

    conclusions = {
        'alarm': {'verdict': alarm_verdict, 'main_detector': main_detector,
                  'far_per100': float(det_formal['far_per100']),
                  'recall3': float(det_formal['recall3']),
                  'best_simple': best_simple, 'vs_best_simple': float(vs_best_simple)},
        'diagnose': {'verdict': diag_verdict,
                     'proposed_macro_f1': float(methods['proposed']['macro_f1']),
                     'retest_macro_f1': float(methods['retest']['macro_f1']),
                     'gain_vs_retest': float(gain_retest),
                     'best_fixed': best_fixed,
                     'best_fixed_macro_f1': float(methods[best_fixed]['macro_f1']),
                     'best_fixed_net': best_fixed_net,
                     'net_vs_best_fixed': float(net_diff)},
        'repair': {'verdict': repair_verdict, 'baseline': baseline,
                   'diff': float(boot['diff']), 'ci95': [float(boot['lo']), float(boot['hi'])],
                   'candidate_hit': float(p_sum['candidate_hit']),
                   'baseline_hit': float(p_sum['baseline_hit']),
                   'passed': passed},
    }

    # ---- withdrawal conditions
    withdrawal = [
        {'condition': '同墙已能区分 W/S（同墙读数差 ≥1e-9 m）',
         'action': '先核查坐标中心、加噪时机、碰撞与终止条件，并撤回“必须区别”的解释',
         'triggered': bool(audit_chk['equivalence']['max_abs_yS_minus_yW_hitting'] >= 1e-9)},
        {'condition': '主检验未通过（命中差 <+2pp 或 95% 区间下界 ≤0）',
         'action': '撤回“自适应实验设计优于调参冠军基线”的叙述；若基线为常规多任务价值，承认其解释全部在线收益',
         'triggered': not passed},
        {'condition': '受控诊断 proposed 宏 F1 未超过最佳固定实验或净收益非正',
         'action': '放弃“自适应实验设计优胜”，保留同墙不可辨识评测与强基线',
         'triggered': not diag_pass},
        {'condition': '稳定误报 >2/100 步或稳定段命中下降 >1pp',
         'action': '不能称为全面改进，仅报告分组与成本曲线',
         'triggered': not (checks['far_le_limit'] and checks['stable_drop_ok'])},
        {'condition': '归因改善但新任务命中未改善（主比较 diff ≤0）',
         'action': '撤回“认知修正优势”，只保留归因与信息边界结论',
         'triggered': bool(boot['diff'] <= 0)},
        {'condition': '仅精确匹配构造有效（压力组明显退化或检测失准）',
         'action': '结论限于预设机制，不外推到自然异常与未知机制',
         'triggered': bool(any(v['proposed']['hit'] < 0.80 for v in stress_sum.values()))},
    ]

    limitations = [
        '全部结果为合成实验；未做实物实验，未使用真实相机或滑块数据。',
        '01 的等价性只对碰墙且停止、固定锚点、加性同方差噪声成立；未碰墙动作不保证等价（audit 已给出差 0.14 m 的反例）。',
        '02 的正式集与压力组只用固定冻结阈值；未在正式样本上再调阈值，压力组分布与训练分布不同，指标仅作次要分析。',
        '03 的受控诊断以已知 m、μ、e₀、L₀ 为前提，且只允许一次试探；未知参数与多次试探未纳入。',
        '04/05 的在线闭环每步新任务为随机目标，高置信组用异常前旧模型命中概率 ≥0.80 预定义，样本量有限。',
        '主检验为单一预先指定比较；分组、压力组与受控线均为次要分析，未做多重检验校正。',
        '错误写入惩罚与成本为内部工程取舍，成本敏感性仅覆盖 ×0.5/×1/×2 三档。',
    ]

    # ---- metrics object
    m = {
        'run_id': rid, 'run_rel': R.relative_to(ROOT).as_posix() if R.is_absolute() else str(R),
        'stage': '05 verification and adjudication',
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'env': {'python': env.get('python'), 'numpy': env.get('numpy'),
                'platform': env.get('platform'), 'cwd': env.get('cwd'),
                'protocol_sha256': env.get('protocol_sha256')},
        'frozen': frozen_chk,
        'hashes': {'protocol_sha256': frozen_chk['protocol_sha256'],
                   'frozen_sha256': _sha(R / 'frozen.json'),
                   'code_sha256': frozen['code_sha256']},
        'audit': {'formula': audit_chk['formula'], 'equivalence': audit_chk['equivalence'],
                  'action_set': audit_chk['action_set'], 'bounds': audit_chk['bounds'],
                  'paired': audit_chk['paired'], 'implementations': audit_chk['implementations'],
                  'issues': audit_chk['issues']},
        'tests': tests, 'tests_ok': tests_ok,
        'replay': {
            'n_runs': act_chk['n_runs'], 'n_rows': act_chk['n_rows'],
            'max_diff': act_chk['max_diff'], 'issues': act_chk['issues'],
            'primary': {'diff': float(boot['diff']), 'ci95': [float(boot['lo']), float(boot['hi'])],
                        'matches_summary': boot_match},
            'holdout': {'n_rows': len(hold_chk['rows']), 'issues': hold_chk['issues'],
                        'max_abs_diff': max([v for v in hold_chk['max_diff'].values()] + [0.0]),
                        'summary': hold_chk['summary']},
            'controlled': {'summary': ctrl_chk['summary'], 'summary_ref': methods['proposed'],
                           'issues': ctrl_chk['issues'], 'max_diff': ctrl_chk['max_diff'],
                           'n_probes': ctrl_chk['n_probes'], 'n_scoring': ctrl_chk['n_scoring']},
            'detection': {'formal': det_chk['formal'], 'formal_all': det_chk['formal_all'],
                          'stress': det_chk['stress'], 'issues': det_chk['issues'],
                          'max_diff': det_chk['max_diff']},
        },
        'detection': {'main': main_detector, 'params': frozen['detect']['params'],
                      'formal': det_formal, 'formal_all': det_chk['formal_all'],
                      'tune': frozen['detect']['tune_metrics'],
                      'stress': det_chk['stress']},
        'controlled': {'n_triples': int(CFG['counts']['controlled']['formal']),
                       'lam_star': float(tr['lam_star']), 'shallow': tr['shallow'],
                       'methods': methods,
                       'grid_check': tr.get('grid_check') or frozen['design'].get('grid_check'),
                       'cost_sensitivity': ct.get('cost_sensitivity', [])},
        'controlled_lam': float(tr['lam_star']),
        'online': {'main_detector': main_detector, 'lam_star': float(tr['lam_star']),
                   'lowconf_threshold': float(tr['lowconf_threshold']),
                   'baseline': baseline,
                   'probe_methods': tr['online']['probe_methods'],
                   'repair_methods': tr['online']['repair_methods'],
                   'detectors': tr['online']['detectors'],
                   'budgets': tr['online']['budgets'],
                   'oracle': tr['online']['oracle']},
        'primary': {
            'candidate': 'proposed', 'baseline': baseline,
            'candidate_hit': float(p_sum['candidate_hit']),
            'baseline_hit': float(p_sum['baseline_hit']),
            'diff': float(boot['diff']), 'ci95': [float(boot['lo']), float(boot['hi'])],
            'candidate_stable_hit': float(cand_stable),
            'baseline_stable_hit': float(base_stable),
            'candidate_cost_mean': float(rep_prop['agg']['cost_mean']),
            'baseline_cost_mean': float(rep_base['agg']['cost_mean']),
            'candidate_probe_mean': float(rep_prop['agg']['probe_count_mean']),
            'baseline_probe_mean': float(rep_base['agg']['probe_count_mean']),
            'bootstrap': boot, 'checks': checks, 'passed': passed,
            'thresholds': CFG['evaluate']['primary'],
            'summary_matches_replay': bool(boot_match and not any('primary' in x for x in act_chk['issues'])),
        },
        'stress': stress_sum,
        'cases': cases_summary,
        'thresholds': th,
        'conclusions': conclusions,
        'withdrawal': withdrawal,
        'limitations': limitations,
        'timing': {'tune_sec': float(IO.read_json(R / 'transfer_tune.json').get('elapsed_sec', 0.0)),
                   'formal_sec': float(tr.get('elapsed_sec', 0.0))},
    }
    m['verify_seconds'] = round(time.time() - t0, 2)
    # write metrics first, then report/replay, then checksums
    IO.dump(R / 'metrics.json', m)

    # replay html + report (outside R, refuse overwrite)
    study = ROOT / '研究'
    html_path = study / f'HW05证据回放_{rid}.html'
    md_path = study / f'HW05裁决_{rid}.md'
    meta = {'run': rid, 'protocol_sha256': frozen_chk['protocol_sha256'],
            'generated': m['timestamp']}
    _write_x(html_path, _build_html(cases_full, meta))
    _write_x(md_path, _build_report(m))
    # refresh metrics.json is not allowed ('x'); verify_seconds=0 is fine; record report/replay paths
    sums = []
    for p in sorted(R.iterdir(), key=lambda x: x.name):
        if not p.is_file() or p.name == 'SHA256SUMS.txt':
            continue
        sums.append(f'{_sha(p)}  {p.name}')
    _write_x(R / 'SHA256SUMS.txt', '\n'.join(sums) + '\n')
    return {'metrics': m, 'html': str(html_path), 'report': str(md_path),
            'sums': str(R / 'SHA256SUMS.txt'), 'seconds': m['verify_seconds']}


def m_bool(x):
    return '一致' if x else '不一致'


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    args = ap.parse_args()
    res = run(args.run)
    m = res['metrics']
    print('verify written to', m['run_rel'], 'in %.1fs' % res['seconds'])
    print('  report:', res['report'])
    print('  replay:', res['html'])
    print('  tests:', {k: v['returncode'] for k, v in m['tests'].items()})
    print('  primary passed=%s diff=%.4f ci=[%.4f, %.4f] baseline=%s' % (
        m['primary']['passed'], m['primary']['diff'], m['primary']['ci95'][0],
        m['primary']['ci95'][1], m['primary']['baseline']))
    print('  replay issues: actions=%d holdout=%d controlled=%d detection=%d frozen=%d audit=%d' % (
        len(m['replay']['issues']), len(m['replay']['holdout']['issues']),
        len(m['replay']['controlled']['issues']), len(m['replay']['detection']['issues']),
        len(m['frozen']['issues']), len(m['audit']['issues'])))
