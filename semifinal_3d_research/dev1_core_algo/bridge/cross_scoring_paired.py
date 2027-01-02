"""Q5/03 complement (copy A): PAIRED cross-scoring of the two frozen engines through the
UNMODIFIED dev2 scoring.audit, with explicit in/out-of-domain partitioning.

Why this exists alongside bridge/dev2_integration.py (copy B's runner):
  * dev2's contract domain for executed impulses is [0.6, 5.5] (hard-rejected outside);
    dev1's action axis starts at 0.20, so some executions are OUT of dev2's domain.
  * audit() raises on the first out-of-domain episode, so a naive run crashes; this runner
    partitions records explicitly (no silent drops) and reports the excluded set.
  * it also runs the PAIRED candidate-vs-reference audit (world-stratified bootstrap),
    which the per-policy subprocess run cannot produce.

Run: python -B -X utf8 -m bridge.cross_scoring_paired
"""
import json
import sys

from common_r import R_DIR, write_json
from bridge import dev2_integration as D2I   # sets vendor sys.path; provides true_x_end

CANDIDATE = 'worst_minimax'
REFERENCE = 'mean_hit_no_ood_gate'
DOMAIN_LO, DOMAIN_HI = 0.6, 5.5


def main(argv=None):
    truth_rows = [json.loads(l) for l in
                  (R_DIR / 'private' / 'truth' / 'decision.jsonl').read_text(encoding='utf-8').splitlines()
                  if l.strip()]
    truth_rows = [t for t in truth_rows if t['split'] == 'eval']
    main_rows = [json.loads(l) for l in
                 (R_DIR / 'sealed' / 'predictions' / 'main_predictions.jsonl').read_text(encoding='utf-8').splitlines()
                 if l.strip()]
    dp = {r['rec_id']: r for r in main_rows if r.get('kind') == 'decision'}

    in_logs, in_truths, excluded = [], [], []
    n_exec = n_offgrid = 0
    for t in truth_rows:
        rid = t['rec_id']
        row = dp.get(rid)
        if row is None:
            continue
        methods = row.get('methods') or {}
        if CANDIDATE not in methods or REFERENCE not in methods:
            excluded.append({'rec_id': rid, 'reason': 'policy missing'})
            continue
        # domain partition: executed impulses must lie inside dev2's hard domain
        out_reason = None
        for pol in (CANDIDATE, REFERENCE):
            m = methods[pol]
            if m.get('action') == 'execute' and m.get('impulse') is not None:
                j = float(m['impulse'])
                if not (DOMAIN_LO <= j <= DOMAIN_HI):
                    out_reason = f'executed impulse {j} outside dev2 domain [{DOMAIN_LO},{DOMAIN_HI}]'
        if out_reason:
            excluded.append({'rec_id': rid, 'reason': out_reason})
            continue
        for pol in (CANDIDATE, REFERENCE):
            m = methods[pol]
            executed = m.get('action') == 'execute' and m.get('impulse') is not None
            step = {'remaining': 1, 'locked': False, 'overlap': False,
                    'decision_type': 'execute' if executed else 'abstain',
                    'max_feas_prob': float(m.get('score') or 0.0)}
            if executed:
                step['final_impulse_ns'] = float(m['impulse'])
                n_exec += 1
                if min(abs(float(m['impulse']) - (0.6 + i * 4.9 / 120)) for i in range(121)) > 1e-6:
                    n_offgrid += 1
            in_logs.append({'episode_id': f'{rid}::{pol}', 'policy_id': pol,
                            'model_id': 'dev1-frozen-q5', 'budget': 1, 'steps': [step]})
            p = t['params']
            row_t = {'episode_id': f'{rid}::{pol}', 'world_id': t['family_id'],
                     'case_id': rid, 'group': ('ood' if t['ood'] else 'in_model'),
                     'goal_m': float(t['goal_m']), 'tol_m': float(t['tol_m']), 'wall_m': None,
                     'final_impulse_ns': float(m['impulse']) if executed else None,
                     'x_end_m': (D2I.true_x_end(t, float(m['impulse'])) if executed else None)}
            if not executed:
                row_t['contact'] = False
            in_truths.append(row_t)

    # unmodified dev2 scorer, called in-process (vendor sys.path set by dev2_integration import)
    from dev2_model import scoring as dev2_scoring
    result = dev2_scoring.audit(in_logs, in_truths, CANDIDATE, REFERENCE)
    receipt = {'generated_at_utc': __import__('datetime').datetime.now(
        __import__('datetime').timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'candidate': CANDIDATE, 'reference': REFERENCE, 'n_episodes': len(in_logs),
        'model_ids': result['model_ids']}
    receipt.update({
        'schema': 'q5-cross-scoring-paired-v1',
        'complement_note': 'copy-A complement to handoff/dev2/cross_scoring_receipt.json '
                           '(copy-B per-policy subprocess runs crashed on out-of-domain '
                           'impulses; this runner partitions explicitly and runs the PAIRED audit)',
        'n_eval_records_total': len(truth_rows),
        'n_records_in_domain': len(in_logs) // 2,
        'n_records_excluded': len(excluded),
        'excluded_sample': excluded[:10],
        'executed_rows': n_exec,
        'off_axis_executions': n_offgrid,
        'off_axis_note': 'executions inside [0.6,5.5] but not exactly on dev2 121-pt axis are '
                         'scored with an off-grid violation by dev2 audit (honest interface '
                         'mismatch: dev1 0.05-step axis vs dev2 121-pt axis)',
        'protocol_violations': result['protocol_violations'],
        'metrics': result['metrics'],
        'candidate_minus_reference': result.get('candidate_minus_reference'),
    })
    out = R_DIR / 'handoff' / 'dev2' / 'cross_scoring_paired_receipt.json'
    write_json(out, receipt, overwrite=True)
    print(f"in-domain records: {len(in_logs) // 2}/{len(truth_rows)} "
          f"(excluded {len(excluded)}), executed rows {n_exec}, off-axis {n_offgrid}")
    for pol in (CANDIDATE, REFERENCE):
        m = result['metrics'][pol]
        print(f"  [{pol}] n={m['n_episodes']} hit={m['hit_rate']:.4f} "
              f"we={m['wrong_exec_rate']:.4f} u_net={m['u_net_mean']:.4f}")
    pr = receipt['candidate_minus_reference']
    print(f"  paired delta_u={pr['delta_u']:.4f} ci95={pr['ci95']} "
          f"(worlds={pr['worlds']})")
    print('receipt ->', out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
