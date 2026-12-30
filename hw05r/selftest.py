"""HW-05R offline self-tests (no network, no writes to disk).

Covers the acceptance invariants required by the HW-05R task:
  * protocol consistency and task-generator properties (windows, recovery, markers, dedup)
  * future-observation shuffling does not change historical decisions (detector + filter + policy)
  * a single anomalous reading does not corrupt long-term statistics (no write / no rollback)
  * rollback evidence uses only public paired predictions over a >=3-observation window
  * mixed-update harm is counted on the actually unchanged component
  * identical public history yields identical decisions before the task marker is revealed
  * changing the revealed task marker (goal_cam) changes only the action, not the model submission
  * primary-metric windows and equal-weight group aggregation
  * stratified whole-sequence bootstrap properties
  * all policy methods smoke test, independent scoring consistency, budget/cost accounting
  * JSON serialisation of rows/versions/counterfactuals and replay case/html helpers
  * hw05/ and results/hw05_02/ read-only integrity

Run:  python -B -X utf8 -m hw05r.selftest
"""
import copy
import json
import time
import traceback
from pathlib import Path
import numpy as np

from hw05 import config as C
from hw05 import detect as DT
from hw05 import evaluate as E
from hw05 import stream as S
from hw05 import world as W
from hw05r import common as CM
from hw05r import tasks as T
from hw05r import evaluate as EV
from hw05r import policy as P

RUN_REL = 'results/hw05r_01'
_ACTIVE_RUN = None


def _trace_one(seq, proto, seed=86101):
    det, traces = EV.build_traces([seq], seed, proto)
    return det, traces[0]


def _default_params():
    return dict(P.DEFAULT_PARAMS)


def _model_close(a, b, tol=1e-9):
    return all(abs(float(a[k]) - float(b[k])) <= tol for k in ('pW', 'eW', 'a', 's'))


# --------------------------------------------------------------------------- 1
def test_protocol_consistency():
    proto = EV.load_protocol()
    assert proto['protocol_version'] == 'hw05r-1'
    c = proto['counts']
    assert c['dev'] == 24 and c['tune'] == 64
    assert c['formal_per_group'] * len(T.GROUPS) == c['formal_total'] == 256
    assert c['stress_per_mechanism'] * len(T.STRESS_MECH) == c['stress_total'] == 256
    assert c['steps'] == T.STEPS == 80 and c['warmup'] == T.WARMUP == 12
    seeds = proto['seeds']
    assert len({seeds['dev'], seeds['tune'], seeds['formal'], seeds['stress'], seeds['bootstrap']}) == 5
    assert (seeds['dev'], seeds['tune'], seeds['formal'], seeds['stress'], seeds['bootstrap']) == (
        86101, 86102, 86103, 86104, 86108)
    assert list(P.METHODS) == list(proto['policy']['methods'])
    assert list(P.PRIMARY_GROUPS) == ['physics_recover', 'camera_recover']
    dflt = proto['policy']['default_params']
    for k, v in P.DEFAULT_PARAMS.items():
        assert k in dflt, 'default param missing in protocol: ' + k
        if isinstance(v, list):
            assert [float(x) for x in dflt[k]] == [float(x) for x in v], k
        else:
            assert abs(float(dflt[k]) - float(v)) <= 1e-12, k
    assert sorted(proto['policy']['tune_grid']['write_cost']) == sorted(P.WRITE_COST_GRID)
    assert sorted(proto['policy']['tune_grid']['rollback_margin']) == sorted(P.ROLLBACK_MARGIN_GRID)
    assert sorted(proto['policy']['tune_grid']['fixed_conf_threshold']) == sorted(P.FIXED_CONF_GRID)
    thr = proto['formal_thresholds']
    assert thr['min_delta_failure_reduction'] == 0.02 and thr['bootstrap_resamples'] == 5000
    assert thr['bootstrap_ci_lower_gt'] == 0.0 and thr['stable_group_hit_drop_limit'] == 0.01
    assert thr['stable_false_write_per100_limit'] == 2.0 and thr['budget_main'] == 8
    assert EV.TUNE_SEED == seeds['tune'] and EV.FORMAL_SEED == seeds['formal']
    assert EV.STRESS_SEED == seeds['stress'] and EV.BOOT_SEED == seeds['bootstrap']
    assert EV.BUDGET == proto['source']['reused_hw05']['budget_main'] == 8
    return 'protocol hw05r-1 consistent; counts 24/64/256/256; methods=%d' % len(P.METHODS)


# --------------------------------------------------------------------------- 2
def test_generator_properties():
    proto = EV.load_protocol()
    dev = T.make_split(86101, 24)
    assert len(dev) == 24
    counts = {g: sum(1 for s in dev if s['group'] == g) for g in T.GROUPS}
    assert all(v == 6 for v in counts.values()), counts
    allowed_base = {
        'stable': {'N', 'W', 'S'}, 'glitch': {'N', 'W'},
        'physics_recover': {'N', 'W'}, 'camera_recover': {'N', 'S'},
    }
    ep_map = {'physics_recover': {'N': 'W', 'W': 'W2'}, 'camera_recover': {'N': 'S', 'S': 'S1'}}
    n_cam_nonident = 0
    for s in dev:
        g = s['group']
        assert s['baseline'] in allowed_base[g], (s['idx'], g, s['baseline'])
        assert s['states'][0] == s['baseline']
        if g == 'stable':
            assert s['events'] == [] and not any(s['glitch'])
            assert set(s['states']) == {s['baseline']}
        elif g == 'glitch':
            gsteps = [i for i, v in enumerate(s['glitch']) if v]
            assert len(gsteps) == 3 and all(15 <= t <= 74 for t in gsteps)
            assert all(gsteps[i + 1] - gsteps[i] >= 8 for i in range(len(gsteps) - 1))
            assert [e['step'] for e in s['events'] if e['type'] == 'glitch'] == gsteps
            assert set(s['states']) == {s['baseline']}
        else:
            ev = s['events']
            assert [e['type'] for e in ev] == ['onset', 'recovery', 'onset', 'recovery']
            tau1, tau2 = ev[0]['step'], ev[2]['step']
            rec1, rec2 = ev[1]['step'], ev[3]['step']
            dur1, dur2 = rec1 - tau1, rec2 - tau2
            assert 20 <= tau1 <= 26 and 46 <= tau2 <= 52, (tau1, tau2)
            assert 10 <= dur1 <= 15 and 10 <= dur2 <= 15, (dur1, dur2)
            assert rec1 <= tau2 and rec2 <= T.STEPS, 'windows overlap or exceed length'
            ep = ep_map[g][s['baseline']]
            assert all(st == ep for st in s['states'][tau1:rec1])
            assert all(st == ep for st in s['states'][tau2:rec2])
            assert s['states'][rec1] == s['baseline'] and s['states'][rec2] == s['baseline']
            assert set(s['states']) <= {s['baseline'], ep}
            # non-default episode state must differ physically from baseline
            assert s['world'].e_for(ep) != s['world'].e_for(s['baseline']) or \
                s['world'].cam_for(ep) != s['world'].cam_for(s['baseline'])
            if g == 'camera_recover':
                a0, s0 = s['world'].cam_for(s['baseline'])
                a1, s1 = s['world'].cam_for(ep)
                assert (a1, s1) != (a0, s0)
                n_cam_nonident += 1
        # camera-coordinate marker consistency and event hiding
        for t in range(T.STEPS):
            a, sc = s['world'].cam_for(s['states'][t])
            assert abs(float(s['goal_cam'][t]) - (float(a) + float(sc) * float(s['goals'][t]))) <= 1e-12
        assert 'events' in s and not any(k in s for k in ('event_labels', 'public_events'))
    # dedup across dev and tune
    tune = T.make_split(86102, 64)
    ded = T.dedup_report({'dev': dev, 'tune': tune})
    assert ded['ok'] and ded['n_sequences_total'] == 88 and ded['n_unique_signatures'] == 88
    # stress mechanisms use separate substreams and alter the intended mechanism
    stress_sigs = []
    for mech in T.STRESS_MECH:
        ss = T.make_split(86104, 8, stress=mech)
        assert len(ss) == 8 and all(x['stress'] == mech for x in ss)
        stress_sigs.extend(T.signature(x) for x in ss)
        if mech == 'unknown_friction':
            assert all(0.30 - 1e-9 <= x['mu'] <= 0.40 + 1e-9 for x in ss)
        elif mech == 'smooth_wall':
            assert all(x['kind'] == 'smooth' and x['smooth'] is not None for x in ss)
        elif mech == 'camera_bias':
            assert all(x['kind'] == 'camera_bias' for x in ss)
        elif mech == 'natural_glitch':
            gl = [x for x in ss if x['group'] == 'glitch']
            assert gl
            deviates = 0
            for x in gl:
                for t, v in enumerate(x['glitch']):
                    if v and abs(float(x['offsets'][t]) - float(x['matched_offset'])) > 1e-9:
                        deviates += 1
            assert deviates > 0, 'natural_glitch offsets identical to matched offset'
    main_sigs = [T.signature(x) for x in dev + tune]
    assert len(set(main_sigs + stress_sigs)) == len(main_sigs) + len(stress_sigs)
    return 'dev/tune 88 unique signatures; windows non-overlap; recovery to baseline; stress substreams ok'


# --------------------------------------------------------------------------- 3
def test_future_shuffle_invariance():
    proto = EV.load_protocol()
    dev = T.make_split(86101, 24)
    picks = [dev[i] for i in (0, 6, 12, 18)]
    k = 45
    rng = np.random.default_rng(12345)
    n_rows = 0
    for s in picks:
        r = np.asarray(s['readings'], dtype=float)
        perm = rng.permutation(np.arange(k + 1, T.STEPS))
        r2 = r.copy()
        r2[k + 1:] = r[perm]
        mod = copy.deepcopy(s)
        mod['readings'] = r2
        det = DT.run_detector('bocpd_mix', {'theta': 0.3}, np.array([r, r2]))
        for key in ('p_change', 'p_out', 'alarm', 'commit', 'suspicion', 'z'):
            a = np.asarray(det[key][0][:k + 1])
            b = np.asarray(det[key][1][:k + 1])
            assert np.array_equal(a, b), 'detector lookahead in %s seq %d' % (key, s['idx'])
        _, trs1 = EV.build_traces([s], 86101, proto)
        _, trs2 = EV.build_traces([mod], 86101, proto)
        tr1, tr2 = trs1[0], trs2[0]
        for t in range(k + 1):
            a, b = tr1['steps'][t], tr2['steps'][t]
            assert a['probe'] == b['probe'], (s['idx'], t, 'probe')
            assert a['probe_reading'] == b['probe_reading'], (s['idx'], t, 'probe_reading')
            assert np.allclose(a['p_final'], b['p_final'], atol=1e-12, rtol=0), (s['idx'], t, 'p_final')
            assert np.allclose(a['p_prev'], b['p_prev'], atol=1e-12, rtol=0)
            da, db = a['dec'], b['dec']
            assert (da is None) == (db is None)
            if da is not None:
                for key in ('trigger', 'best_rule', 'best_idx', 'undecided'):
                    assert da[key] == db[key], (s['idx'], t, key)
                for key in ('conf', 'change_conf', 'improvement'):
                    assert abs(float(da[key]) - float(db[key])) <= 1e-12, (s['idx'], t, key)
        res1 = P.apply_policy(s, tr1, 'two_step', _default_params())
        res2 = P.apply_policy(mod, tr2, 'two_step', _default_params())
        for t in range(k + 1):
            a, b = res1['rows'][t], res2['rows'][t]
            for key in ('probe', 'probe_reading', 'committed', 'rule', 'rollback',
                        'act_source', 'action', 'hit', 'version'):
                assert a[key] == b[key], (s['idx'], t, key)
            assert _model_close(a['model'], b['model'], 1e-12), (s['idx'], t, 'model')
            assert abs(a['y'] - b['y']) <= 1e-12
            n_rows += 1
    return 'shuffling readings after t=%d left %d historical rows identical (detector/filter/policy)' % (k, n_rows)


# --------------------------------------------------------------------------- 4
def test_outlier_single_point_robustness():
    proto = EV.load_protocol()
    dev = T.make_split(86101, 24)
    target = [s for s in dev if s['group'] == 'stable' and s['baseline'] == 'N'][0]
    default = P.default_model()
    checked = 0
    for t0, mag in ((30, 8.0), (40, 8.0), (40, -8.0), (55, 12.0)):
        mod = copy.deepcopy(target)
        mod['readings'] = np.asarray(mod['readings'], dtype=float).copy()
        mod['readings'][t0] += mag * T.SIG
        det, tr = _trace_one(mod, proto)
        assert float(det['p_out'][0][t0]) > 0.9, 'outlier not flagged by detector'
        res = P.apply_policy(mod, tr, 'two_step', _default_params())
        st = res['stats']
        assert st['writes_total'] == 0, (t0, mag, 'write after single outlier')
        assert st['rollbacks_total'] == 0
        assert st['stable_false_writes'] == 0
        assert res['rows'][t0]['act_source'] == 'temp_mix', 'temporary action should isolate the outlier'
        for row in res['rows']:
            assert not row['committed'] and not row['rollback']
            assert _model_close(row['model'], default, 1e-12)
        assert tr['probe_count'] <= 8
        checked += 1
    return 'single outlier (+/-8..12 sigma at 4 steps) isolated to temp action; 0 writes/rollbacks; model stays default'


# --------------------------------------------------------------------------- 5
def test_rollback_evidence_and_window_stats():
    proto = EV.load_protocol()
    dev = T.make_split(86101, 24)
    _, traces = EV.build_traces(dev, 86101, proto)
    params = _default_params()
    margin = float(params['rollback_margin'])
    min_obs = int(params['rollback_min_obs'])
    window = int(params['rollback_window'])
    rb_total = 0
    pair_checks = 0
    for s, tr in zip(dev, traces):
        res = P.apply_policy(s, tr, 'two_step', params)
        rows, versions = res['rows'], res['versions']
        rbs = [r for r in rows if r['rollback']]
        assert res['stats']['rollbacks_total'] == len(rbs)
        rb_versions = [v for v in versions if v['type'] == 'rollback']
        assert len(rb_versions) == len(rbs)
        for r, v in zip(rbs, rb_versions):
            ev = r['rollback_evidence']
            assert ev is not None
            assert ev['n_obs'] >= min_obs and len(ev['pairs_new']) >= min_obs
            assert len(ev['pairs_new']) == ev['n_obs'] <= window
            assert min_obs <= len(ev['pairs_old']) <= window
            assert ev['diff'] > margin, 'rollback below margin'
            assert abs(ev['diff'] - (ev['cur_loss_mean'] - ev['old_loss_mean'])) <= 1e-12
            assert abs(ev['cur_loss_mean'] - float(np.mean([q['loss'] for q in ev['pairs_new']]))) <= 1e-12
            assert abs(ev['old_loss_mean'] - float(np.mean([q['loss'] for q in ev['pairs_old']]))) <= 1e-12
            for q in ev['pairs_new'] + ev['pairs_old']:
                assert abs(q['loss'] - (q['pred'] - q['y']) ** 2) <= 1e-12
                assert abs(q['y'] - float(s['readings'][q['step']])) <= 1e-12
                pair_checks += 1
            last_new, last_old = ev['pairs_new'][-1], ev['pairs_old'][-1]
            assert last_new['step'] == r['step']
            assert abs(last_new['pred'] - r['pred_new']) <= 1e-12
            assert abs(last_old['pred'] - r['pred_old']) <= 1e-12
            assert abs(last_new['loss'] - r['loss_new']) <= 1e-12
            assert abs(last_old['loss'] - r['loss_old']) <= 1e-12
            assert int(v['step']) == int(r['step'])
            assert int(v['rollback_to']) == int(ev['target_version'])
            assert int(v['model_version']) == int(r['version'])
            rb_total += 1
    assert rb_total > 0, 'no rollback on dev to verify'
    return 'dev rollbacks=%d; all evidence windows >=%d public pairs, diff>margin, loss=(pred-y)^2; pairs checked=%d' % (
        rb_total, min_obs, pair_checks)


# --------------------------------------------------------------------------- 6
def test_mixed_update_harm_accounting():
    params = _default_params()
    old_model = P.default_model()
    lc_old, la_old, ls_old = P._model_losses_single(old_model)
    K = lc_old.shape[1]
    p = np.zeros((3, K))
    p[0, 0] = 0.60
    p[1, :] = 0.25 / K
    p[2, 0] = 0.15
    p /= p.sum()
    cands, _ = P.candidate_models(p, old_model, 1)
    ctx = P.step_gate_context(p, params)
    wc = float(params['write_cost'])
    l_old_tot = lc_old + la_old + ls_old
    descs = {'physics': 'camera_component_under_S_O', 'camera': 'physics_component_under_W_O',
             'joint': 'joint_full'}
    for typ in ('physics', 'camera', 'joint'):
        g = P.candidate_gate(p, old_model, cands[typ], typ, (lc_old, la_old, ls_old), ctx, params)
        pW, eW, a, s, zc = P._cal_variants(cands[typ], params)
        lc_b, la_b, ls_b = P._model_losses_batch(pW, eW, a, s)
        lc0, la0, ls0 = lc_b[zc], la_b[zc], ls_b[zc]
        if typ == 'physics':
            manual = float(np.sum(p[1:] * (la0 - la_old)[1:]))
        elif typ == 'camera':
            manual = float(np.sum(p[0] * (lc0 - lc_old)[0]) + np.sum(p[2] * (lc0 - lc_old)[2]))
        else:
            manual = float(np.sum(p * ((lc0 + la0 + ls0) - l_old_tot)))
        assert abs(g['harm_unchanged'] - manual) <= 1e-12, (typ, g['harm_unchanged'], manual)
        assert g['harm_desc'] == descs[typ]
        assert abs(g['harm_positive'] - max(0.0, manual)) <= 1e-12
        assert g['conservative_benefit'] <= g['base_benefit'] + 1e-12
        assert abs(g['net_conservative'] - (g['conservative_benefit'] - max(0.0, manual))) <= 1e-12
        assert abs(g['net_point'] - (g['base_benefit'] - max(0.0, manual))) <= 1e-12
        assert g['commit_conservative'] == (g['net_conservative'] > wc)
        assert g['commit_point'] == (g['net_point'] > wc)
        if g['commit_conservative']:
            assert g['commit_point'], 'conservative commit must imply point commit'
    # physics-only posterior: physics candidate harm is exactly zero; joint still counts its camera change
    p2 = np.zeros((3, K))
    p2[1, 0] = 1.0
    cands2, _ = P.candidate_models(p2, old_model, 1)
    ctx2 = P.step_gate_context(p2, params)
    g_phys = P.candidate_gate(p2, old_model, cands2['physics'], 'physics', (lc_old, la_old, ls_old), ctx2, params)
    g_cam = P.candidate_gate(p2, old_model, cands2['camera'], 'camera', (lc_old, la_old, ls_old), ctx2, params)
    g_joint = P.candidate_gate(p2, old_model, cands2['joint'], 'joint', (lc_old, la_old, ls_old), ctx2, params)
    assert abs(g_phys['harm_unchanged']) <= 1e-12
    assert abs(g_cam['harm_unchanged']) <= 1e-12
    pW, eW, a, s, zc = P._cal_variants(cands2['joint'], params)
    lc_b, la_b, ls_b = P._model_losses_batch(pW, eW, a, s)
    manual_joint = float(np.sum(p2 * ((lc_b[zc] + la_b[zc] + ls_b[zc]) - l_old_tot)))
    assert abs(g_joint['harm_unchanged'] - manual_joint) <= 1e-12
    # tempering / propagation sanity
    for beta in params['sens_temp']:
        q = P.temper_posterior(p, float(beta))
        assert abs(float(q.sum()) - 1.0) <= 1e-12 and np.all(q >= 0)
    qs = P.propagate_posterior(p, 1.0, int(params['H']))
    assert len(qs) == int(params['H'])
    for q in qs:
        assert q.shape == (3, K) and abs(float(q.sum()) - 1.0) <= 1e-9
    return 'harm_unchanged matches manual formula for physics/camera/joint; conservative<=point; temper/propagate normalized'


# --------------------------------------------------------------------------- 7
def test_same_public_history_same_decision():
    proto = EV.load_protocol()
    dev = T.make_split(86101, 24)
    A = [s for s in dev if s['group'] == 'stable' and s['baseline'] == 'N'][0]
    _, trsA = EV.build_traces([A], 86101, proto)
    trA = trsA[0]
    resA = P.apply_policy(A, trA, 'two_step', _default_params())
    cacheA = E.seq_cache(A)

    # Variant B: same readings / probe readings / marker, different hidden cause (state N -> W)
    B = copy.deepcopy(A)
    B['states'] = ['W'] * T.STEPS
    B['probe_means'] = {'W': A['probe_means']['N']}
    B['world'] = T.WorldR(A['m'], A['mu'], A['e0'], A['e1'], A['e1b'], A['L0'],
                          kind='constant', cam_bias=0.0, smooth=A['smooth'])
    _, trsB = EV.build_traces([B], 86101, proto)
    trB = trsB[0]
    for t in range(T.STEPS):
        a, b = trA['steps'][t], trB['steps'][t]
        assert a['probe'] == b['probe'] and a['probe_reading'] == b['probe_reading']
        assert np.allclose(a['p_final'], b['p_final'], atol=1e-12, rtol=0)
        assert a['det']['p_change'] == b['det']['p_change'] and a['det']['p_out'] == b['det']['p_out']
    resB = P.apply_policy(B, trB, 'two_step', _default_params())
    cacheB = E.seq_cache(B)
    n_hit_diff = 0
    for t in range(T.STEPS):
        ra, rb = resA['rows'][t], resB['rows'][t]
        for key in ('probe', 'probe_reading', 'committed', 'rule', 'rollback', 'act_source', 'action'):
            assert ra[key] == rb[key], ('same public history diverged', t, key)
        assert _model_close(ra['model'], rb['model'], 1e-12)
        assert np.allclose(ra['p_ph'], rb['p_ph'], atol=1e-12)
        assert abs(ra['y'] - rb['y']) <= 1e-12
        if t >= T.WARMUP:
            assert bool(ra['hit']) == bool(cacheA['true_ok'][t][ra['action']])
            assert bool(rb['hit']) == bool(cacheB['true_ok'][t][rb['action']])
            if bool(ra['hit']) != bool(rb['hit']):
                n_hit_diff += 1

    # Variant C: reveal a different task marker (goal_cam + 0.05); submission must not change
    Cv = copy.deepcopy(A)
    Cv['goal_cam'] = np.asarray(A['goal_cam'], dtype=float) + 0.05
    _, trsC = EV.build_traces([Cv], 86101, proto)
    trC = trsC[0]
    for t in range(T.STEPS):
        a, c = trA['steps'][t], trC['steps'][t]
        assert a['probe'] == c['probe'] and a['probe_reading'] == c['probe_reading']
        assert np.allclose(a['p_final'], c['p_final'], atol=1e-12, rtol=0)
    resC = P.apply_policy(Cv, trC, 'two_step', _default_params())
    cacheC = E.seq_cache(Cv)
    n_act_diff = 0
    for t in range(T.STEPS):
        ra, rc = resA['rows'][t], resC['rows'][t]
        for key in ('probe', 'probe_reading', 'committed', 'rule', 'rollback', 'act_source', 'version'):
            assert ra[key] == rc[key], ('task marker changed submission', t, key)
        assert _model_close(ra['model'], rc['model'], 1e-12)
        assert abs(rc['goal_hat'] - (float(Cv['goal_cam'][t]) - rc['act_params']['a']) /
                   max(rc['act_params']['s'], 1e-6)) <= 1e-9
        if t >= T.WARMUP:
            assert bool(rc['hit']) == bool(cacheC['true_ok'][t][rc['action']])
        if ra['action'] != rc['action']:
            n_act_diff += 1
    assert n_act_diff > 0, 'changing goal_cam should change the action'

    # Variant D: change only the hidden true goal; public marker unchanged -> identical action & decision
    D = copy.deepcopy(A)
    D['goals'] = np.asarray(A['goals'], dtype=float) + 0.05
    _, trsD = EV.build_traces([D], 86101, proto)
    trD = trsD[0]
    resD = P.apply_policy(D, trD, 'two_step', _default_params())
    cacheD = E.seq_cache(D)
    n_hit_diff_D = 0
    for t in range(T.STEPS):
        ra, rd = resA['rows'][t], resD['rows'][t]
        for key in ('probe', 'probe_reading', 'committed', 'rule', 'rollback', 'act_source', 'action', 'version'):
            assert ra[key] == rd[key], ('hidden true goal changed decision', t, key)
        assert _model_close(ra['model'], rd['model'], 1e-12)
        if t >= T.WARMUP:
            assert bool(rd['hit']) == bool(cacheD['true_ok'][t][rd['action']])
            if bool(ra['hit']) != bool(rd['hit']):
                n_hit_diff_D += 1
    return ('identical public history -> identical decisions (hidden-cause hit diffs=%d); '
            'goal_cam shift changes %d actions but 0 submission decisions; hidden goal shift changes %d hits, 0 decisions'
            % (n_hit_diff, n_act_diff, n_hit_diff_D))


# --------------------------------------------------------------------------- 8
def test_summarize_metric_windows():
    world = T.WorldR(W.M0, W.MU0, W.E0, W.E0 - 0.10, W.E0 - 0.15, W.L0,
                     kind='constant', cam_bias=0.0, smooth=None)
    events = [{'step': 20, 'type': 'onset'}, {'step': 30, 'type': 'recovery'},
              {'step': 50, 'type': 'onset'}, {'step': 60, 'type': 'recovery'}]
    seq = {'idx': 999, 'group': 'physics_recover', 'baseline': 'N', 'stress': 'main',
           'states': ['N'] * T.STEPS, 'glitch': [False] * T.STEPS, 'events': events, 'world': world}
    base_model = P.default_model()
    rows = []
    for t in range(T.STEPS):
        fail = (20 <= t <= 24) or (30 <= t <= 34) or (50 <= t <= 54)
        rows.append({'step': t, 'scored': t >= T.WARMUP, 'state': 'N', 'glitch': False,
                     'hit': not fail, 'committed': False, 'rule': 'keep', 'rollback': False,
                     'alarm': False, 'model': base_model})
    versions = [{'event': 0, 'step': -1, 'type': 'initial', 'rule': 'initial', 'model_version': 0}]
    st = P.summarize_policy(seq, rows, versions, {'probe_count': 0, 'cost': 0.0}, 'two_step')
    assert st['primary_n_steps'] == 20
    assert abs(st['primary_hit'] - 0.25) <= 1e-12 and abs(st['primary_failure'] - 0.75) <= 1e-12
    assert abs(st['hit'] - (1.0 - 15.0 / 68.0)) <= 1e-12
    assert st['stable_state_n'] == 48 and abs(st['stable_state_hit'] - 1.0) <= 1e-12
    assert st['stable_false_writes'] == 0 and st['stable_alarms'] == 0
    assert st['delay_default'] == [0, 0, 0, 0] and st['delay_physics'] == [] and st['delay_camera'] == []
    assert st['delay_physics_mean'] is None and st['delay_camera_mean'] is None
    assert abs(st['post_recovery_failure'] - 0.125) <= 1e-12
    assert st['writes_total'] == 0 and st['rollbacks_total'] == 0 and st['version_events'] == 0
    assert st['n_scored'] == 68 and st['stable_group_hit'] is None

    # equal-weight group aggregation (unequal sequence counts)
    def dummy(group, pf):
        return {
            'seq': 0, 'group': group, 'stress': 'main', 'baseline': 'N', 'method': 'x',
            'n_scored': 68, 'hit': 1.0 - pf, 'primary_hit': 1.0 - pf, 'primary_failure': pf,
            'primary_n_steps': 20, 'stable_group_hit': None, 'stable_state_hit': 1.0,
            'stable_state_n': 48, 'stable_false_writes': 0, 'stable_false_write_per100': 0.0,
            'stable_alarms': 0, 'stable_alarm_per100': 0.0, 'n_glitches': 0,
            'glitch_wrong_writes': 0, 'glitch_wrong_write_rate': None,
            'glitch_error_durations': [], 'glitch_error_duration_mean': 0.0,
            's_state_steps': 0, 's_physics_writes': 0, 's_camera_writes': 0,
            's_physics_write_per100': 0.0, 'w_state_steps': 0, 'w_physics_writes': 0,
            'w_camera_writes': 0, 'w_camera_write_per100': 0.0, 'o_wrong_writes': 0,
            'delay_physics': [], 'delay_camera': [], 'delay_default': [],
            'delay_physics_mean': None, 'delay_camera_mean': None, 'delay_default_mean': None,
            'post_recovery_failure': 0.0, 'writes_total': 0, 'rollbacks_total': 0,
            'commits_by_rule': {}, 'version_events': 0, 'probe_count': 0, 'cost': 0.0,
            'probe_total': 0,
        }
    stats_list = [dummy('physics_recover', 0.1), dummy('physics_recover', 0.3)] + \
                 [dummy('camera_recover', 0.4) for _ in range(4)]
    agg = P.aggregate_policy(stats_list)
    assert abs(agg['primary_failure'] - 0.3) <= 1e-12, 'groups must be equally weighted'
    assert abs(agg['primary_hit'] - 0.7) <= 1e-12
    assert abs(agg['primary_groups']['physics_recover']['primary_failure'] - 0.2) <= 1e-12
    assert abs(agg['primary_groups']['camera_recover']['primary_failure'] - 0.4) <= 1e-12
    assert agg['n_sequences'] == 6
    return 'primary windows 20 steps/seq; primary_hit 0.25; post-recovery 0.125; equal-weight group mean 0.3 (not 0.3333)'


# --------------------------------------------------------------------------- 9
def test_stratified_bootstrap():
    groups = ['physics_recover', 'physics_recover', 'camera_recover', 'camera_recover']
    ctrl = [1.0, 1.0, 0.2, 0.4]
    cand = [0.0, 0.0, 0.2, 0.4]
    b1 = P.stratified_bootstrap_failure(ctrl, cand, groups, n_boot=300, seed=86108)
    assert abs(b1['diff'] - 0.5) <= 1e-12
    assert abs(b1['lo'] - 0.5) <= 1e-12 and abs(b1['hi'] - 0.5) <= 1e-12
    assert b1['group_diffs'] == [1.0, 0.0]
    # equal inputs -> zero difference and zero interval
    b0 = P.stratified_bootstrap_failure(ctrl, ctrl, groups, n_boot=200, seed=86108)
    assert b0['diff'] == 0.0 and b0['lo'] == 0.0 and b0['hi'] == 0.0
    # stable group sequences are ignored by the primary comparison
    groups2 = groups + ['stable', 'stable']
    ctrl2 = ctrl + [0.0, 0.0]
    cand2 = cand + [1.0, 1.0]
    b2 = P.stratified_bootstrap_failure(ctrl2, cand2, groups2, n_boot=300, seed=86108)
    assert abs(b2['diff'] - b1['diff']) <= 1e-12
    # determinism and non-degenerate interval with noisy values
    rng = np.random.default_rng(7)
    g3 = ['physics_recover'] * 6 + ['camera_recover'] * 6
    c3 = rng.uniform(0, 0.5, 12).tolist()
    d3 = rng.uniform(0, 0.5, 12).tolist()
    r1 = P.stratified_bootstrap_failure(c3, d3, g3, n_boot=400, seed=86108)
    r2 = P.stratified_bootstrap_failure(c3, d3, g3, n_boot=400, seed=86108)
    assert r1 == r2
    assert r1['lo'] <= r1['diff'] <= r1['hi'] and r1['hi'] > r1['lo']
    r3 = P.stratified_bootstrap_failure(c3, d3, g3, n_boot=400, seed=86109)
    assert r3['lo'] <= r3['diff'] <= r3['hi']
    return 'paired stratified bootstrap: hand case diff=0.5 CI=[0.5,0.5]; deterministic; stable ignored; noisy CI ordered'


# --------------------------------------------------------------------------- 10
def test_policy_methods_smoke():
    proto = EV.load_protocol()
    dev = T.make_split(86101, 24)
    picks = [[s for s in dev if s['group'] == g][0] for g in ('physics_recover', 'camera_recover')]
    allowed_rules = {'physics', 'camera', 'joint', 'mix'}
    n_methods = 0
    for s in picks:
        _, trs = EV.build_traces([s], 86101, proto)
        tr = trs[0]
        cache = E.seq_cache(s)
        assert tr['probe_count'] <= 8
        for m in P.METHODS:
            res = P.apply_policy(s, tr, m, _default_params())
            rows, versions, st = res['rows'], res['versions'], res['stats']
            assert len(rows) == T.STEPS
            assert st['probe_count'] == tr['probe_count']
            assert abs(st['cost'] - tr['cost']) <= 1e-12
            assert abs(st['cost'] - sum(float(r['cost']) for r in rows)) <= 1e-9
            for t, r in enumerate(rows):
                assert 0 <= r['action'] < len(E.IMPULSES)
                assert np.isfinite([r['y'], r['goal_hat'], r['act_score']]).all()
                if t < T.WARMUP:
                    assert not r['committed'] and not r['rollback']
                else:
                    assert bool(r['hit']) == bool(cache['true_ok'][t][r['action']]), (m, t, 'scoring')
                    if m == 'true_goal':
                        assert abs(r['goal_hat'] - float(s['goals'][t])) <= 1e-12
                    else:
                        expect = (float(s['goal_cam'][t]) - r['act_params']['a']) / max(r['act_params']['s'], 1e-6)
                        assert abs(r['goal_hat'] - expect) <= 1e-9
                if r['committed']:
                    assert r['rule'] in allowed_rules
                    assert r['version'] >= r['model_version_before']
            if m in ('bma', 'never_commit'):
                assert st['writes_total'] == 0 and st['rollbacks_total'] == 0
                assert all(not r['committed'] and not r['rollback'] for r in rows)
            if m == 'no_rollback':
                assert st['rollbacks_total'] == 0 and all(not r['rollback'] for r in rows)
                assert st['version_events'] == st['writes_total']
            if m == 'mix_rb':
                assert all(r['rule'] == 'mix' for r in rows if r['committed'])
            if m == 'gated':
                for r in rows:
                    if r['committed']:
                        assert r['gate'] and r['gate'].get('selected') in ('physics', 'camera', 'joint')
            if m == 'two_step':
                for r in rows:
                    if r['committed']:
                        assert r['gate'] and int(r['gate'].get('confirmed', 0)) >= 2
            n_methods += 1
    return '10 methods x 2 sequences: scoring matches independent true_ok; budget<=8; write/rollback constraints hold'


# --------------------------------------------------------------------------- 11
def test_json_and_replay_helpers():
    proto = EV.load_protocol()
    dev = T.make_split(86101, 24)
    s = [x for x in dev if x['group'] == 'physics_recover'][0]
    _, trs = EV.build_traces([s], 86101, proto)
    tr = trs[0]
    res = P.apply_policy(s, tr, 'two_step', _default_params(), collect_cf=True)
    rows, versions, cf_rows, st = res['rows'], res['versions'], res['counterfactual'], res['stats']
    for name, obj in (('rows', rows), ('versions', versions), ('cf', cf_rows)):
        txt = json.dumps(obj, allow_nan=False, ensure_ascii=False, default=CM._default)
        assert len(txt) > 100, name
    assert len(cf_rows) == T.STEPS
    cache = E.seq_cache(s)
    for row in cf_rows:
        t = row['step']
        assert set(row['cf'].keys()) == {'keep', 'physics', 'camera', 'mix', 'committed_exp_loss'}
        for mapping in ('keep', 'physics', 'camera', 'mix'):
            c = row['cf'][mapping]
            assert bool(c['hit']) == bool(cache['true_ok'][t][c['action']]), (t, mapping)
            assert np.isfinite(c['exp_loss'])
        if rows[t]['act_source'] == 'committed':
            assert row['cf']['keep']['action'] == rows[t]['action']
    fake = {'per_seq': {int(s['idx']): {'rows': rows, 'versions': versions, 'stats': st}}}
    seqs_by_idx = {int(s['idx']): s}
    replay = {'candidate_method': 'two_step', 'control_method': 'bma', 'formal_seed': 86103, 'cases': {}}
    for kind in ('fixed_correct', 'wrong_write', 'deferred', 'recovered'):
        case = EV._replay_case(seqs_by_idx, fake, 'two_step', [st], kind)
        for key in ('kind', 'seq', 'group', 'baseline', 'events', 'states', 'glitch_steps',
                    'readings', 'goal_cam', 'goal_true', 'stats', 'versions', 'rows'):
            assert key in case, key
        assert case['kind'] == kind and len(case['rows']) == T.STEPS
        txt = json.dumps(case, allow_nan=False, ensure_ascii=False, default=CM._default)
        assert len(txt) > 1000
        replay['cases'][kind] = case
    captured = {}
    orig_write = CM.write_text

    def fake_write(path, text):
        captured['path'] = str(path)
        captured['text'] = text

    CM.write_text = fake_write
    try:
        EV._write_replay_html(Path('dummy_replay.html'), replay, True)
    finally:
        CM.write_text = orig_write
    html = captured.get('text', '')
    assert '<html' in html and '案例一：改对' in html and '案例四：恢复' in html
    assert len(html) > 5000
    assert EV._write_replay_html(Path('dummy_replay.html'), replay, False) is None
    return 'rows/versions/cf/replay json-serialisable; cf hits match true_ok; html builder ok (%d chars)' % len(html)


# --------------------------------------------------------------------------- 12
def _active_run_rel():
    if _ACTIVE_RUN:
        return _ACTIVE_RUN
    results = CM.ROOT / 'results'
    cands = sorted([p for p in results.glob('hw05r_*') if p.is_dir() and (p / 'env.json').is_file()],
                   reverse=True)
    if cands:
        return str(cands[0].relative_to(CM.ROOT)).replace('\\', '/')
    return RUN_REL


def test_readonly_integrity():
    run_rel = _active_run_rel()
    env_path = CM.ROOT / run_rel / 'env.json'
    if not env_path.is_file():
        return 'env.json missing; read-only check skipped'
    env = CM.read_json(env_path)
    cur_hw05 = CM.code_digests()
    assert cur_hw05 == env['hw05_code_sha256'], 'hw05 code changed since env snapshot'
    src_dir = CM.ROOT / 'results' / 'hw05_02'
    for name, digest in env['source_sha256'].items():
        if digest is not None:
            assert (src_dir / name).is_file() and CM.sha(src_dir / name) == digest, \
                'source changed: ' + name
    frozen_path = CM.ROOT / run_rel / 'frozen.json'
    if frozen_path.is_file():
        frozen = CM.read_json(frozen_path)
        assert CM.hw05r_digests() == frozen['code_sha256']['hw05r'], 'hw05r code changed after freeze'
        assert CM.sha(CM.check_path('hw05r/protocol.json')) == frozen['protocol_sha256']
        note = 'frozen code/protocol digests match (%s)' % run_rel
    else:
        note = 'frozen.json not yet present in %s (pre-freeze run)' % run_rel
    return 'hw05/ and results/hw05_02/ hashes match env snapshot; ' + note


TESTS = [
    ('protocol_consistency', test_protocol_consistency),
    ('generator_properties', test_generator_properties),
    ('future_shuffle_invariance', test_future_shuffle_invariance),
    ('outlier_single_point_robustness', test_outlier_single_point_robustness),
    ('rollback_evidence_and_window_stats', test_rollback_evidence_and_window_stats),
    ('mixed_update_harm_accounting', test_mixed_update_harm_accounting),
    ('same_public_history_same_decision', test_same_public_history_same_decision),
    ('summarize_metric_windows', test_summarize_metric_windows),
    ('stratified_bootstrap', test_stratified_bootstrap),
    ('policy_methods_smoke', test_policy_methods_smoke),
    ('json_and_replay_helpers', test_json_and_replay_helpers),
    ('readonly_integrity', test_readonly_integrity),
]


def run_all(verbose=True, run_rel=None):
    """Run all offline tests. Returns (results, log_text)."""
    global _ACTIVE_RUN
    _ACTIVE_RUN = run_rel
    results = []
    lines = []
    t_all = time.time()
    for name, fn in TESTS:
        t0 = time.time()
        ok = False
        detail = ''
        try:
            detail = fn()
            ok = True
        except Exception as exc:  # noqa: BLE001
            detail = 'FAILED: %s: %s | %s' % (
                type(exc).__name__, exc, traceback.format_exc().strip().splitlines()[-1])
        sec = time.time() - t0
        results.append({'name': name, 'ok': bool(ok), 'sec': round(sec, 3), 'detail': detail})
        line = '[%s] %-36s %6.2fs  %s' % ('PASS' if ok else 'FAIL', name, sec, detail)
        lines.append(line)
        if verbose:
            print(line)
    passed = sum(1 for r in results if r['ok'])
    summary = 'selftest: %d/%d passed in %.2fs' % (passed, len(results), time.time() - t_all)
    lines.append(summary)
    if verbose:
        print(summary)
    return results, '\n'.join(lines) + '\n'


def main():
    results, _ = run_all(verbose=True)
    raise SystemExit(0 if all(r['ok'] for r in results) else 1)


if __name__ == '__main__':
    main()
