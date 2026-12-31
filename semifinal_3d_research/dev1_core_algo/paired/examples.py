"""Q4 examples: near_far.json (explicit action_grid, tol_m) + withdrawal.json (near/far S0->S1->S2)."""
import argparse
import json

import numpy as np

from common_r import R_DIR, canonical_json, write_json
from paired import physics as PH
from paired import worlds as W
from decision import inference as INF
from decision import source_effect as SE

EX = R_DIR / 'examples'
TAU = 0.5


def _grid_doc():
    g = np.asarray(PH.ACTION_IMPULSES, dtype=float)
    return {'start_ns': float(g[0]), 'stop_ns': float(g[-1]), 'step_ns': 0.05,
            'n_actions': int(len(g)), 'values_sample': [float(g[0]), float(g[1]), float(g[-1])]}


def build_near_far():
    des = W.build_near_far_design(); ev = des['evidence']
    full, variants = SE.diagnose_variants(ev)
    out = {'schema': 'q4-near-far-v1', 'action_grid': _grid_doc(), 'tol_m': PH.TOL_B,
           'speeds': list(des['speeds']), 'world1': des['world1'], 'world2': des['world2'],
           'calibration_position': des['calibration_position'],
           'evidence_sha256': ev['evidence_sha256'], 'evidence': ev,
           'goals': des['goals'], 'variants': {}}
    for gname, g in des['goals'].items():
        task = {'goal_m': g, 'tol_m': PH.TOL_B, 'mass_kg': PH.MASS_B,
                'deadline_s': PH.TERM, 'same_track_as_slide': True}
        prep = SE.prepare(full, task, variants)
        decs = {}
        for m in ('mean_hit', 'worst_minimax', 'candidate_source'):
            r = SE.decide(m, None, task, prep=prep, params={'tau': TAU})
            d = {'action': r['action'], 'impulse': r.get('impulse'), 'why': r.get('why'),
                 'score': r.get('score')}
            if r['action'] == 'execute':
                for wname in ('world1', 'world2'):
                    p = des[wname]
                    x = float(PH.x_nowall_linear(np.array([r['impulse']]), p['mu'], p['k'], PH.TERM)[0])
                    d[f'hit_{wname}'] = bool(abs(x - g) <= PH.TOL_B)
            decs[m] = d
        out['variants'][gname] = {'goal_m': g, 'decisions': decs}
    near = out['variants']['near']['decisions']['candidate_source']
    far = out['variants']['far']['decisions']['candidate_source']
    none = out['variants']['none']['decisions']['candidate_source']
    mh = out['variants']['far']['decisions']['mean_hit']
    out['description'] = (
        f"action_grid=0.05 N*s ({out['action_grid']['n_actions']} actions), tol={PH.TOL_B} m; "
        f"shared evidence sha={ev['evidence_sha256'][:12]}, W1 drag k={des['world1']['k']:.2f}, "
        f"W2 sensor s={des['world2']['s']:.4f}/b={des['world2']['b']:.4f}. "
        f"near {des['goals']['near']:.2f} m candidate={near['action']} impulse={near.get('impulse')} "
        f"hitW1={near.get('hit_world1')} hitW2={near.get('hit_world2')}; "
        f"far {des['goals']['far']:.2f} m candidate={far['action']}, mean_hit={mh['action']} "
        f"impulse={mh.get('impulse')} hitW1={mh.get('hit_world1')} hitW2={mh.get('hit_world2')}; "
        f"none {des['goals']['none']:.2f} m candidate={none['action']}."
    )
    return out


def build_withdrawal():
    # deterministic family where far-goal worst_minimax pauses at S0 and executes+hit after S2 correct
    from decision import withdrawal as WD
    chosen = None
    for idx in range(40):
        f = W.make_withdrawal_family(WITHHELD_SEED, idx)
        goals = f['goals']
        task = {'goal_m': goals['far'], 'tol_m': PH.TOL_B, 'mass_kg': PH.MASS_B,
                'deadline_s': PH.TERM, 'same_track_as_slide': True}
        d0, _ = WD._preps_for_ev(f['s0_evidence'], goals)
        prep0 = SE.prepare(d0, task, [{'name': 'full', 'group': 'full', 'evidence': f['s0_evidence'], 'diag': d0, 'applicable': True}])
        r0 = SE.decide('worst_minimax', None, task, prep=prep0, params={'tau': 0.5})
        if r0['action'] != 'pause':
            continue
        ev2 = WD._ev_with(f['s0_evidence'], f['s2_archive']['correct'])
        d2 = INF.fit_hypotheses(ev2)
        prep2 = SE.prepare(d2, task, [{'name': 'full', 'group': 'full', 'evidence': ev2, 'diag': d2, 'applicable': True}])
        r2 = SE.decide('worst_minimax', None, task, prep=prep2, params={'tau': 0.5})
        if r2['action'] == 'execute' and WD._true_hit_family(f, r2['impulse'], goals['far']):
            ev1 = WD._ev_with(f['s0_evidence'], f['s1_extra'])
            d1 = INF.fit_hypotheses(ev1)
            chosen = (idx, f, goals, d0, d1, d2, r0, r2)
            break
    if chosen is None:
        raise SystemExit('no withdrawal example family found')
    idx, f, goals, d0, d1, d2, r0, r2 = chosen
    doc = {'schema': 'q4-withdrawal-example-v1', 'family_index': idx, 'seed': None,
           'goals': goals, 'truth_kind': f['true_kind'],
           's0_leading': WD._leading(d0), 's1_leading': WD._leading(d1),
           's1_equals_s0': bool(WD._diag_sig(d0) == WD._diag_sig(d1)),
           's2_correct_leading': WD._leading(d2),
           'far_worst_minimax_s0': {'action': r0['action'], 'impulse': r0.get('impulse')},
           'far_worst_minimax_s2_correct': {'action': r2['action'], 'impulse': r2.get('impulse'),
                                             'hit_true_world': WD._true_hit_family(f, r2['impulse'], goals['far'])},
           'action_grid': _grid_doc(), 'tol_m': PH.TOL_B}
    doc['description'] = (
        f"family seed withheld idx={idx}, true_kind={f['true_kind']}, far_goal={goals['far']:.2f} m; "
        f"S0 leading={doc['s0_leading']}, S1 same-source leading={doc['s1_leading']} "
        f"(identical={doc['s1_equals_s0']}); S2 correct leading={doc['s2_correct_leading']}; "
        f"worst_minimax far: S0 {r0['action']} -> S2 {r2['action']} impulse={r2.get('impulse')} "
        f"hit_true={doc['far_worst_minimax_s2_correct']['hit_true_world']}."
    )
    return doc


def write_examples():
    EX.mkdir(parents=True, exist_ok=True)
    for name, doc in (('near_far.json', build_near_far()), ('withdrawal.json', build_withdrawal())):
        p = EX / name
        if p.exists(): p.unlink()
        write_json(p, doc)
    print('wrote examples/near_far.json, examples/withdrawal.json')


def check_examples():
    errs = []
    nf = json.loads((EX / 'near_far.json').read_text(encoding='utf-8'))
    fresh = build_near_far()
    if canonical_json(nf) != canonical_json(fresh):
        errs.append('near_far does not reproduce (action_grid/tol/decisions/description)')
    if nf.get('action_grid', {}).get('step_ns') != 0.05 or nf.get('tol_m') != PH.TOL_B:
        errs.append('near_far missing action_grid/tol_m fields')
    near = nf['variants']['near']['decisions']['candidate_source']
    far = nf['variants']['far']['decisions']['candidate_source']
    none = nf['variants']['none']['decisions']['candidate_source']
    if not (near['action'] == 'execute' and near.get('hit_world1') and near.get('hit_world2')):
        errs.append('near candidate must execute common hit')
    if far['action'] != 'pause' or none['action'] != 'pause':
        errs.append('far/none candidate must pause')
    wd = json.loads((EX / 'withdrawal.json').read_text(encoding='utf-8'))
    fresh_wd = build_withdrawal()
    if canonical_json(wd) != canonical_json(fresh_wd):
        errs.append('withdrawal example does not reproduce')
    if not wd['s1_equals_s0']:
        errs.append('S1 same-source copy must equal S0')
    if not (wd['far_worst_minimax_s0']['action'] == 'pause' and
            wd['far_worst_minimax_s2_correct']['action'] == 'execute' and
            wd['far_worst_minimax_s2_correct']['hit_true_world']):
        errs.append('withdrawal far example must show pause -> execute(hit) after S2 correct')
    if errs:
        print('EXAMPLES CHECK FAILED:'); [print(' -', e) for e in errs]; raise SystemExit(1)
    print('examples check OK: near_far (action_grid=0.05, tol_m) + withdrawal (far S2 correct)')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--write', action='store_true')
    g.add_argument('--check', action='store_true')
    args = ap.parse_args(argv)
    if args.write: write_examples()
    else: check_examples()


if __name__ == '__main__':
    main()
