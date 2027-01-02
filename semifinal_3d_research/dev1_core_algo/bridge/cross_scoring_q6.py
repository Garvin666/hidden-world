"""Q6/03: zero-violation cross-scoring of the formal blind decisions through the
UNMODIFIED dev2_model/scoring.py, on the team-wide 121-point axis.

Per COORDINATION_b_to_a.md contract:
  * reads R6 sealed/predictions/main_predictions.jsonl (kind='decision', split='eval'),
    rows carry protocols:{proto:{method:{action,impulse,score,why}}};
  * exports logs (budget=1, single terminal step; no probes) + score-side truths for
    methods {mean_hit, mean_hit_no_ood_gate, worst_minimax} under protocols
    {crc_alpha_0.05, cov_0.50};
  * calls the UNMODIFIED dev2_model/scoring.audit in-process and compares its metrics
    both against an independent R6-side recomputation and against R6 score.py's
    sealed/summary.json splits.eval.protocols[proto][method] when that structure exists;
    a missing dev1 reference is reported explicitly (never silently scored as 0 diff);
  * writes handoff/dev2/cross_scoring_receipt.json with TOP-LEVEL
    n_records_excluded / protocol_violations / max_metric_diff (score.py gate reads them).

Run: python -B -X utf8 -m bridge.cross_scoring_q6
"""
import json
import sys

import numpy as np

from common_r import R_DIR, read_jsonl, utc_now, write_json

PROTOCOLS = ('crc_alpha_0.05', 'cov_0.50')
METHODS = ('mean_hit', 'mean_hit_no_ood_gate', 'worst_minimax')
CANDIDATE = 'mean_hit'
REFERENCE = 'mean_hit_no_ood_gate'
MODEL_ID = 'dev1-frozen-q6'
# dev2 summarize field -> R6 score.py field
FIELD_MAP = (('hit_rate', 'hit_rate'), ('wrong_exec_rate', 'we_rate'),
             ('execution_rate', 'exec_coverage'), ('abstain_rate', 'pause_rate'),
             ('wrong_given_execution', 'we_given_exec'), ('u_net_mean', 'u_net_mean'),
             ('hc_err_rate', 'hc_err_rate'))
# sentinel used only when nothing at all could be compared (gate must fail loudly, not pass)
UNCOMPARED_DIFF_SENTINEL = 1.0


def _setup():
    sys.path.insert(0, str(R_DIR / 'vendor' / 'dev3' / 'semifinal_3d_research'))
    sys.path.insert(0, str(R_DIR / 'vendor' / 'dev2'))
    sys.path.insert(0, str(R_DIR))
    from dev2_model import scoring as dev2_scoring   # noqa: F401  (unmodified)
    return dev2_scoring


def _true_x_end(impulse, truth):
    from paired import physics as PH   # R6 score-side physics (121-pt team axis)
    p = truth['params']
    v0 = float(impulse) / float(truth['mass_kg'])
    step = truth['deadline_s']
    if p['law'] == 'linear':
        return float(PH.x_nowall_linear(np.array([v0]), p['mu'], p['k'], step)[0])
    if p['law'] == 'quad':
        return float(PH.x_nowall_quad(np.array([v0]), p['mu'], p['q'], step)[0])
    return float(PH.x_nowall_piecewise(np.array([v0]), p['mu'], p['mu2'], p['v_sw'], step)[0])


def _decision(row, proto, method):
    return ((row.get('protocols') or {}).get(proto) or {}).get(method)


def _export(proto, method, pred_rows, truth_rows):
    """Export one (protocol, method) batch into dev2 SCORING.md log/truth rows."""
    logs, truths = [], []
    for t in truth_rows:
        rid = t['rec_id']
        row = pred_rows.get(rid)
        if row is None:
            continue
        pr = _decision(row, proto, method)
        if pr is None:
            continue
        executed = pr.get('action') == 'execute' and pr.get('impulse') is not None
        step = {'remaining': 1, 'locked': False,
                'overlap': bool(row.get('suspect_law') or row.get('suspect_observation')),
                'decision_type': 'execute' if executed else 'abstain',
                'max_feas_prob': float(pr.get('score') or 0.0)}
        if executed:
            step['final_impulse_ns'] = float(pr['impulse'])
        logs.append({'episode_id': f'{rid}::{method}', 'policy_id': method,
                     'model_id': MODEL_ID, 'budget': 1, 'steps': [step]})
        trow = {'episode_id': f'{rid}::{method}', 'world_id': t['family_id'], 'case_id': rid,
                'group': ('ood' if t.get('ood') else 'in_model'),
                'goal_m': float(t['goal_m']), 'tol_m': float(t['tol_m']), 'wall_m': None,
                'final_impulse_ns': float(pr['impulse']) if executed else None,
                'x_end_m': (_true_x_end(float(pr['impulse']), t) if executed else None)}
        if not executed:
            trow['contact'] = False
        truths.append(trow)
    return logs, truths


def _r6_local_metrics(logs, truths):
    """Independent recomputation of the R6-side metrics from the exported rows
    (budget=1, no probes), mirroring dev2 summarize field definitions."""
    by_id = {t['episode_id']: t for t in truths}
    n = len(logs)
    if n == 0:
        return {}
    hits = runs = hc = 0
    for log in logs:
        step = log['steps'][-1]
        t = by_id[log['episode_id']]
        executed = step['decision_type'] == 'execute'
        hit = False
        if executed:
            contact = True if t.get('wall_m') is None else bool(t.get('contact'))
            hit = bool(contact and abs(float(t['x_end_m']) - float(t['goal_m'])) <= float(t['tol_m']))
        hits += int(hit)
        runs += int(executed)
        hc += int(executed and not hit and float(step.get('max_feas_prob', 0.0)) >= 0.80)
    # keys follow R6 score.py naming (same as FIELD_MAP's d1_key column)
    return {'hit_rate': hits / n, 'we_rate': (runs - hits) / n, 'exec_coverage': runs / n,
            'pause_rate': (n - runs) / n,
            'we_given_exec': ((runs - hits) / runs) if runs else None,
            'u_net_mean': (2.0 * hits - runs) / n, 'hc_err_rate': hc / n}


def _compare(dev2_metrics, ref_metrics):
    """Return {field_diff_key: abs_diff} for R6-named fields present in both dicts."""
    diffs = {}
    if not ref_metrics:
        return diffs
    for d2_key, ref_key in FIELD_MAP:
        if d2_key not in dev2_metrics or ref_key not in ref_metrics:
            continue
        a, b = dev2_metrics[d2_key], ref_metrics[ref_key]
        # None only arises from a zero denominator (dev2) where score.py uses 0.0
        a = 0.0 if a is None else float(a)
        b = 0.0 if b is None else float(b)
        diffs[f'{d2_key}|{ref_key}'] = abs(a - b)
    return diffs


def main(argv=None):
    dev2_scoring = _setup()
    pred_path = R_DIR / 'sealed' / 'predictions' / 'main_predictions.jsonl'
    truth_path = R_DIR / 'private' / 'truth' / 'decision.jsonl'
    if not pred_path.exists() or not truth_path.exists():
        raise SystemExit('missing sealed predictions or private truth; run the formal pipeline first')
    pred_rows = {r['rec_id']: r for r in read_jsonl(pred_path)
                 if r.get('kind') == 'decision' and r.get('split') == 'eval'}
    truth_rows = [t for t in read_jsonl(truth_path) if t.get('split') == 'eval']
    if not truth_rows:
        raise SystemExit('no eval truth rows found')

    summary_path = R_DIR / 'sealed' / 'summary.json'
    dev1_metrics = {}
    if summary_path.exists():
        s = json.loads(summary_path.read_text(encoding='utf-8'))
        dev1_metrics = (s.get('splits', {}).get('eval', {}).get('protocols', {}) or {})

    receipt = {'schema': 'q6-cross-scoring-receipt-v1', 'generated_at_utc': utc_now(),
               'dev2_commit': '820f26ada0361f1d5c3b37e7e44dac84ecaa44c7',
               'axis': 'linspace(0.6, 5.5, 121) (team-wide)',
               'split': 'eval', 'protocols': list(PROTOCOLS), 'methods': list(METHODS),
               'n_records_expected': len(truth_rows),
               'dev1_summary_protocol_metrics_present': bool(dev1_metrics), 'details': {}}
    n_excluded = 0
    violations = 0
    max_diff = 0.0
    metrics_compared = 0
    summary_fields_compared = 0

    for proto in PROTOCOLS:
        for method in METHODS:
            logs, truths = _export(proto, method, pred_rows, truth_rows)
            n_excluded += len(truth_rows) - len(logs)
            result = dev2_scoring.audit(logs, truths, method)
            violations += result['protocol_violations']
            m = result['metrics'][method]
            if int(m['n_episodes']) != len(truth_rows):
                n_excluded += abs(int(m['n_episodes']) - len(truth_rows))
            local_diffs = _compare(m, _r6_local_metrics(logs, truths))
            ref = dev1_metrics.get(proto, {}).get(method, {})
            summary_diffs = _compare(m, ref) if ref else {}
            for d in list(local_diffs.values()) + list(summary_diffs.values()):
                max_diff = max(max_diff, float(d))
                metrics_compared += 1
            summary_fields_compared += len(summary_diffs)
            receipt['details'][f'{proto}/{method}'] = {
                'n_episodes': m['n_episodes'],
                'metrics_dev2': {k: m[k] for k in dict(FIELD_MAP)},
                'metric_diffs_local_recompute': local_diffs,
                'metric_diffs_vs_dev1': summary_diffs,
                'dev1_reference_fields_available': len(summary_diffs),
                'protocol_violations': result['protocol_violations'],
            }
    # paired engine contrast per protocol (mean_hit vs mean_hit_no_ood_gate)
    paired = {}
    for proto in PROTOCOLS:
        logs_p, truths_p = [], []
        for pol in (CANDIDATE, REFERENCE):
            lg, tr = _export(proto, pol, pred_rows, truth_rows)
            logs_p.extend(lg)
            truths_p.extend(tr)
        result = dev2_scoring.audit(logs_p, truths_p, CANDIDATE, REFERENCE)
        violations += result['protocol_violations']
        pr = result['candidate_minus_reference']
        paired[proto] = {'delta_u': pr['delta_u'], 'ci95': pr['ci95'], 'worlds': pr['worlds'],
                         'note': 'positive delta_u favors mean_hit + OOD gate'}
        receipt['details'][f'{proto}/paired_mean_hit_vs_no_ood'] = {
            'delta_u': pr['delta_u'], 'ci95': pr['ci95'],
            'protocol_violations': result['protocol_violations']}

    if metrics_compared == 0:
        max_diff = UNCOMPARED_DIFF_SENTINEL
    receipt['n_records_excluded'] = int(n_excluded)
    receipt['protocol_violations'] = int(violations)
    receipt['max_metric_diff'] = float(max_diff)
    receipt['metrics_compared'] = int(metrics_compared)
    receipt['dev1_summary_fields_compared'] = int(summary_fields_compared)
    receipt['metric_comparison_status'] = ('ok' if metrics_compared and summary_fields_compared
                                           else 'missing_dev1_summary_protocol_metrics')
    receipt['paired_engine_contrast'] = paired
    out = R_DIR / 'handoff' / 'dev2' / 'cross_scoring_receipt.json'
    write_json(out, receipt, overwrite=True)
    print(f"records={len(pred_rows)} protocols={len(PROTOCOLS)} methods={len(METHODS)}")
    print(f"n_records_excluded={receipt['n_records_excluded']} "
          f"protocol_violations={receipt['protocol_violations']} "
          f"max_metric_diff={receipt['max_metric_diff']:.3e} "
          f"metrics_compared={metrics_compared} "
          f"dev1_summary_fields_compared={summary_fields_compared}")
    for proto, v in paired.items():
        print(f"  paired[{proto}] delta_u={v['delta_u']:.4f} ci95={v['ci95']}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
