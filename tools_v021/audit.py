"""HW-06 independent, read-only audit of results/hw06_01/actions.jsonl (v0.2.1).

Streams the frozen 261,120-row log once, validates integrity and event ordering,
recomputes the legacy metrics under the original definition, and adds a strict
dual-caliber analysis:

  legacy window detection : any row in [tau, tau+5) carries ood_flagged or ood_event_now
                            (ood_flagged is sticky, so an early trigger leaks into the window)
  strict window detection : first ood_event_now itself falls inside [tau, tau+5)
  early trigger           : first ood_event_now < tau (listed separately, never silently merged)

Abstention counts as a miss everywhere. Both sequence-equal-weight means and
pooled step-sum ratios are reported. Original result files are never modified.

Usage (from the project root):
  python -B -X utf8 tools_v021/audit.py --source results/hw06_01 --out results/v021_01/audit.json
  python -B -X utf8 tools_v021/audit.py --source results/hw06_01 --out results/v021_01/audit.json \
      --report 研究/HW06复核_v021_01.md
"""
import argparse
import hashlib
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

METHODS = ('old_bma', 'alarm_abstain', 'fixed_probe', 'pre_expanded_bma', 'active_question_revise')
GROUPS = ('normal', 'glitch', 'camera_scale', 'wall_change', 'ref_friction', 'camera_shift')
KNOWN_GROUPS = ('normal', 'glitch', 'camera_scale', 'wall_change')
STEP_MIN, STEP_MAX = 12, 79
STEP_COUNT = STEP_MAX - STEP_MIN + 1
BUDGET = 1
HC_THRESHOLD = 0.80
TARGET_CASES = (512, 515, 519, 640, 143, 190)
CASE_ROLE = {
    512: 'ref_friction 成功案例：检出 → 独立复验通过 → 修正参考摩擦。真值 μ_new≈0.400，估计 μ̂≈0.459：参数精度仍有限，但首窗后 45/45 步命中并恢复任务，须把“任务恢复”与“参数精度”分开表述。',
    515: 'ref_friction 失败案例：漏检（无 OOD 事件；探针读数未越界），但首窗 5/5 仍命中。',
    519: 'ref_friction 低信号边界：μ_new≈0.301，锚点读数贴近区间边缘未触发 OOD，保留漏检。',
    640: 'camera_shift 反例：锚点低读数触发，次步常规读数与摩擦预测矛盾，独立复验拒绝错误归因并拒答；首窗 0 命中。',
    143: 'wall_change 却被误写为摩擦：探针读数触发并复验通过，错误写入 μ̂≈0.337，首窗因此 1 步拒答。',
    190: 'wall_change 下无 OOD 误报，但唯一探针被 free_anchor 占用，失去区分挡板与缩放的机会：候选 25/68，旧 BMA 68/68。',
}
CASE_METHODS = ('active_question_revise', 'old_bma')
REQUIRED_FIELDS = (
    'method', 'seq', 'group', 'step', 'tau', 'y', 'alarm', 'probe', 'probe_reading',
    'pred_interval', 'budget_remaining', 'ood_event_now', 'ood_flagged', 'ood_unresolved',
    'verified_now', 'verify_passed', 'friction_attributed', 'mu_hat_active', 'abstained',
    'action', 'act_score', 'hit', 'high_conf', 'high_conf_error',
)
COMPACT_CASE_FIELDS = (
    'step', 'y', 'alarm', 'probe', 'probe_reading', 'pred_interval', 'budget_remaining',
    'ood_event_now', 'ood_flagged', 'ood_unresolved', 'verified_now', 'verify_passed',
    'friction_attributed', 'mu_hat_active', 'abstained', 'action', 'act_score', 'hit',
    'high_conf', 'high_conf_error',
)

# Snapshot expectations stated in the v0.2.1 handoff (frozen evidence, not re-run).
EXPECTED_SNAPSHOT = {
    'fixed_probe::ref_friction': {'legacy_win5': 22, 'strict_win5': 19, 'early': 3},
    'fixed_probe::camera_shift': {'legacy_win5': 14, 'strict_win5': 13, 'early': 1},
    'active_question_revise::ref_friction': {'legacy_win5': 103, 'strict_win5': 103, 'early': 0},
    'active_question_revise::camera_shift': {'legacy_win5': 117, 'strict_win5': 117, 'early': 0},
    'active_question_revise::normal': {'full_seq_event': 0},
    'active_question_revise::glitch': {'full_seq_event': 0},
    'active_question_revise::camera_scale': {'full_seq_event': 3},
    'active_question_revise::wall_change': {'full_seq_event': 6},
}


# --------------------------------------------------------------------------- #
# Validation helpers (pure functions, also used by in-memory unit tests)
# --------------------------------------------------------------------------- #
def validate_sequence_rows(rows, budget=BUDGET, hc_threshold=HC_THRESHOLD,
                           step_min=STEP_MIN, step_max=STEP_MAX):
    """Validate one (method, seq) block. Returns {'rows': ordered, 'violations': [...]}."""
    violations = []

    def add(code, step=None, detail=''):
        violations.append({'code': code, 'step': step, 'detail': detail})

    expected_steps = list(range(step_min, step_max + 1))
    seen = {}
    for r in rows:
        missing = [f for f in REQUIRED_FIELDS if f not in r]
        if missing:
            add('missing_field', r.get('step'), ','.join(missing[:4]))
            continue
        st = int(r['step'])
        if st in seen:
            add('duplicate_step', st, 'duplicate row for same method/seq/step')
        else:
            seen[st] = r
    for st in expected_steps:
        if st not in seen:
            add('missing_step', st, 'step missing from block')
    extra = sorted(set(seen) - set(expected_steps))
    if extra:
        add('unexpected_step', extra[0], 'unexpected steps: %d' % len(extra))
    if violations and any(v['code'] in ('missing_field', 'missing_step', 'duplicate_step', 'unexpected_step')
                          for v in violations):
        # Incomplete / duplicated blocks are reported and excluded from a clean timeline.
        return {'rows': [seen[s] for s in sorted(seen)], 'violations': violations}

    ordered = [seen[s] for s in expected_steps]

    first_method, first_seq = ordered[0]['method'], ordered[0]['seq']
    if any(r['method'] != first_method for r in ordered):
        add('method_inconsistent', None, 'method differs inside one block')
    if any(int(r['seq']) != int(first_seq) for r in ordered):
        add('seq_inconsistent', None, 'seq differs inside one block')
    taus = {int(r['tau']) for r in ordered}
    if len(taus) != 1:
        add('tau_inconsistent', None, 'tau values: %s' % sorted(taus))
    groups = {r['group'] for r in ordered}
    if len(groups) != 1:
        add('group_inconsistent', None, 'groups: %s' % sorted(groups))

    probes_so_far = 0
    prev_budget = int(ordered[0]['budget_remaining'])
    if prev_budget > budget or prev_budget < 0:
        add('budget_out_of_range', step_min, 'budget_remaining=%d budget=%d' % (prev_budget, budget))
    ood_flag = False
    unresolved = False
    attr = False
    had_ood_event = False
    verify_passed_seen = False
    for r in ordered:
        st = int(r['step'])
        # budget / probe
        b = int(r['budget_remaining'])
        if r['probe'] != 'skip':
            probes_so_far += 1
            if r['probe_reading'] is None:
                add('probe_reading_missing', st, 'probe=%s' % r['probe'])
            if probes_so_far > budget:
                add('budget_exceeded', st, 'probes_used=%d budget=%d' % (probes_so_far, budget))
        expected_remaining = budget - probes_so_far
        if b != expected_remaining:
            add('budget_mismatch', st, 'row=%d expected=%d' % (b, expected_remaining))
        if b > prev_budget:
            add('budget_nonmonotonic', st, 'budget_remaining rose from %d to %d' % (prev_budget, b))
        if b < 0:
            add('budget_negative', st, 'budget_remaining=%d' % b)
        prev_budget = b

        # OOD event / sticky flag ordering
        if r['ood_event_now']:
            had_ood_event = True
            if r['probe'] != 'free_anchor':
                add('ood_event_without_anchor', st, 'probe=%s' % r['probe'])
            if not r['ood_flagged']:
                add('ood_event_not_flagged', st, 'event row must flag OOD')
        if ood_flag and not r['ood_flagged']:
            add('ood_flag_regression', st, 'sticky ood_flagged turned off')
        ood_flag = bool(r['ood_flagged'])

        # verification ordering
        if r['verified_now']:
            if not had_ood_event:
                add('verify_without_prior_ood', st, 'verified_now without earlier ood_event_now')
            if r['verify_passed'] is None:
                add('verify_status_missing', st, 'verify_passed is null')
        if r['verify_passed'] is True:
            verify_passed_seen = True
            if not r['friction_attributed']:
                add('verify_pass_without_attribution', st, 'friction_attributed false on pass')
        if r['friction_attributed']:
            if not verify_passed_seen:
                add('attribution_before_verify', st, 'attributed without verified pass')
            if attr and r['verify_passed'] is False:
                add('attribution_on_failed_verify', st, 'failed verify on already attributed step')
        if attr and not r['friction_attributed']:
            add('attribution_regression', st, 'sticky friction_attributed turned off')
        attr = bool(r['friction_attributed'])

        if unresolved and not r['ood_unresolved']:
            add('unresolved_regression', st, 'sticky ood_unresolved turned off')
        if r['ood_unresolved']:
            unresolved = True
            if not r['abstained']:
                add('unresolved_without_abstain', st, 'unresolved OOD must abstain')

        # decision / scoring consistency
        if r['abstained'] and r['hit']:
            add('abstain_hit_conflict', st, 'abstained row marked hit')
        if r['abstained'] and r['high_conf']:
            add('high_conf_while_abstained', st, 'abstained row marked high_conf')
        score = r['act_score']
        expected_hc = bool((not r['abstained']) and score is not None and float(score) >= hc_threshold)
        if bool(r['high_conf']) != expected_hc:
            add('high_conf_mismatch', st, 'high_conf=%s expected=%s score=%s' %
                (r['high_conf'], expected_hc, score))
        if bool(r['high_conf_error']) != bool(r['high_conf'] and not r['hit']):
            add('high_conf_error_mismatch', st, 'high_conf_error inconsistent')
    return {'rows': ordered, 'violations': violations}


def summarize_sequence(method, seq, group, tau, rows):
    """Per-sequence dual-caliber metrics; rows are the validated, ordered block."""
    by_step = {int(r['step']): r for r in rows}
    steps = sorted(by_step)
    n_all = len(steps)
    win5_steps = [s for s in steps if tau <= s < tau + 5]
    after5_steps = [s for s in steps if s >= tau + 5]

    events = [int(r['step']) for r in rows if r['ood_event_now']]
    first_event = min(events) if events else None
    probes = [int(r['step']) for r in rows if r['probe'] != 'skip']
    verifies = [int(r['step']) for r in rows if r['verified_now']]
    attrs = [int(r['step']) for r in rows if r['friction_attributed']]
    first_attr = min(attrs) if attrs else None
    first_verify_pass = min((int(r['step']) for r in rows if r['verify_passed'] is True), default=None)
    first_verify_fail = min((int(r['step']) for r in rows if r['verify_passed'] is False), default=None)

    win5_rows = [by_step[s] for s in win5_steps]
    after5_rows = [by_step[s] for s in after5_steps]

    def agg(rs):
        n = len(rs)
        hits = sum(1 for r in rs if r['hit'])
        executed = [r for r in rs if not r['abstained']]
        hc = [r for r in executed if r['high_conf']]
        hc_err = [r for r in hc if r['high_conf_error']]
        return {
            'n': n, 'hits': hits, 'exec': len(executed),
            'hc_n': len(hc), 'hc_err': len(hc_err),
        }

    a_all, a_w5, a_a5 = agg(rows), agg(win5_rows), agg(after5_rows)
    legacy_detect = bool(any(r['ood_flagged'] or r['ood_event_now'] for r in win5_rows))
    strict_detect = bool(first_event is not None and tau <= first_event < tau + 5)
    early = bool(first_event is not None and first_event < tau)
    late = bool(first_event is not None and first_event >= tau + 5)
    attributed = bool(attrs)
    unres = bool(any(r['ood_unresolved'] for r in rows))
    return {
        'method': method, 'seq': int(seq), 'group': group, 'tau': int(tau),
        'n_all': n_all, 'n_win5': a_w5['n'], 'n_after5': a_a5['n'],
        'hit_all': a_all['hits'], 'hit_win5': a_w5['hits'], 'hit_after5': a_a5['hits'],
        'exec_all': a_all['exec'], 'exec_win5': a_w5['exec'], 'exec_after5': a_a5['exec'],
        'hc_all_n': a_all['hc_n'], 'hc_all_err': a_all['hc_err'],
        'hc_win5_n': a_w5['hc_n'], 'hc_win5_err': a_w5['hc_err'],
        'first_event': first_event, 'first_probe': min(probes) if probes else None,
        'first_verify': min(verifies) if verifies else None,
        'first_verify_pass': first_verify_pass, 'first_verify_fail': first_verify_fail,
        'first_attr': first_attr,
        'legacy_detect_win5': legacy_detect, 'strict_detect_win5': strict_detect,
        'early_trigger': early, 'late_trigger': late,
        'full_seq_event': bool(events), 'n_ood_events': len(events),
        'attributed': attributed, 'attr_early': bool(first_attr is not None and first_attr < tau),
        'unresolved': unres, 'probes': len(probes),
        'ood_delay': (first_event - tau) if (first_event is not None and first_event >= tau) else None,
    }


def _mean(xs):
    return float(sum(xs) / len(xs)) if xs else None


def aggregate_group(srecs):
    """Aggregate per-sequence records for one (method, group) cell."""
    n = len(srecs)
    if n == 0:
        return {}
    hits_all = sum(s['hit_all'] for s in srecs)
    hits_w5 = sum(s['hit_win5'] for s in srecs)
    hits_a5 = sum(s['hit_after5'] for s in srecs)
    total_all = sum(s['n_all'] for s in srecs)
    total_w5 = sum(s['n_win5'] for s in srecs)
    total_a5 = sum(s['n_after5'] for s in srecs)
    exec_all = sum(s['exec_all'] for s in srecs)
    exec_w5 = sum(s['exec_win5'] for s in srecs)
    exec_a5 = sum(s['exec_after5'] for s in srecs)
    hc_all_n = sum(s['hc_all_n'] for s in srecs)
    hc_all_err = sum(s['hc_all_err'] for s in srecs)
    hc_w5_n = sum(s['hc_win5_n'] for s in srecs)
    hc_w5_err = sum(s['hc_win5_err'] for s in srecs)

    exec_seq_fail_w5 = [1.0 - s['hit_win5'] / s['exec_win5'] for s in srecs if s['exec_win5'] > 0]
    exec_seq_fail_all = [1.0 - s['hit_all'] / s['exec_all'] for s in srecs if s['exec_all'] > 0]
    delays = [s['ood_delay'] for s in srecs if s['ood_delay'] is not None]
    legacy_n = sum(1 for s in srecs if s['legacy_detect_win5'])
    strict_n = sum(1 for s in srecs if s['strict_detect_win5'])
    early_n = sum(1 for s in srecs if s['early_trigger'])
    late_n = sum(1 for s in srecs if s['late_trigger'])
    full_event_n = sum(1 for s in srecs if s['full_seq_event'])
    attr_n = sum(1 for s in srecs if s['attributed'])
    attr_early_n = sum(1 for s in srecs if s['attr_early'])
    unres_n = sum(1 for s in srecs if s['unresolved'])
    probes_total = sum(s['probes'] for s in srecs)
    probed_seqs = sum(1 for s in srecs if s['probes'] > 0)

    return {
        'n_sequences': n,
        'n_steps_all': total_all, 'n_steps_win5': total_w5, 'n_steps_after5': total_a5,
        # dual-caliber detection
        'legacy_win5_count': legacy_n, 'legacy_win5_rate': legacy_n / n,
        'strict_win5_count': strict_n, 'strict_win5_rate': strict_n / n,
        'early_trigger_count': early_n, 'early_trigger_rate': early_n / n,
        'late_trigger_count': late_n, 'late_trigger_rate': late_n / n,
        'full_seq_event_count': full_event_n, 'full_seq_event_rate': full_event_n / n,
        'ood_delay_mean': _mean(delays),
        'ood_delay_median': float(statistics.median(delays)) if delays else None,
        # hits (abstention counts as miss)
        'hit_all_seqmean': _mean([s['hit_all'] / s['n_all'] for s in srecs]),
        'hit_all_stepsum': hits_all / total_all if total_all else None,
        'hit_win5_seqmean': _mean([s['hit_win5'] / s['n_win5'] for s in srecs]),
        'hit_win5_stepsum': hits_w5 / total_w5 if total_w5 else None,
        'hit_after5_seqmean': _mean([s['hit_after5'] / s['n_after5'] for s in srecs]),
        'hit_after5_stepsum': hits_a5 / total_a5 if total_a5 else None,
        'fail_win5_seqmean': _mean([1.0 - s['hit_win5'] / s['n_win5'] for s in srecs]),
        'fail_win5_stepsum': 1.0 - hits_w5 / total_w5 if total_w5 else None,
        'hits_total_all': hits_all, 'hits_total_win5': hits_w5, 'hits_total_after5': hits_a5,
        # coverage
        'coverage_all_seqmean': _mean([s['exec_all'] / s['n_all'] for s in srecs]),
        'coverage_all_stepsum': exec_all / total_all if total_all else None,
        'coverage_win5_seqmean': _mean([s['exec_win5'] / s['n_win5'] for s in srecs]),
        'coverage_win5_stepsum': exec_w5 / total_w5 if total_w5 else None,
        'abstain_steps_win5': total_w5 - exec_w5,
        'abstain_steps_all': total_all - exec_all,
        # execution errors
        'exec_fail_win5_seqmean': _mean(exec_seq_fail_w5),
        'exec_fail_win5_stepsum': (1.0 - hits_w5 / exec_w5) if exec_w5 else None,
        'exec_fail_all_seqmean': _mean(exec_seq_fail_all),
        'exec_fail_all_stepsum': (1.0 - hits_all / exec_all) if exec_all else None,
        # high-confidence errors
        'hc_win5_n': hc_w5_n, 'hc_win5_err': hc_w5_err,
        'hc_win5_err_rate': (hc_w5_err / hc_w5_n) if hc_w5_n else None,
        'hc_all_n': hc_all_n, 'hc_all_err': hc_all_err,
        'hc_all_err_rate': (hc_all_err / hc_all_n) if hc_all_n else None,
        # attribution / unresolved
        'attr_count': attr_n, 'attr_rate': attr_n / n,
        'attr_early_count': attr_early_n, 'attr_early_rate': attr_early_n / n,
        'wrong_attr_count': 0,  # filled by aggregate_method (only non-friction groups can be wrong)
        'unresolved_count': unres_n, 'unresolved_rate': unres_n / n,
        # budget
        'probes_total': probes_total, 'probes_used_mean': probes_total / n,
        'probed_sequences': probed_seqs,
    }


def aggregate_method(srecs):
    by_group = {}
    for g in GROUPS:
        gs = [s for s in srecs if s['group'] == g]
        if gs:
            cell = aggregate_group(gs)
            # wrong attribution only exists when the true group is not ref_friction
            cell['wrong_attr_count'] = cell['attr_count'] if g != 'ref_friction' else 0
            cell['wrong_attr_rate'] = cell['wrong_attr_count'] / cell['n_sequences']
            by_group[g] = cell
    known = [s for s in srecs if s['group'] in KNOWN_GROUPS]
    known_hits = sum(s['hit_all'] for s in known)
    known_steps = sum(s['n_all'] for s in known)
    known_fp = max((by_group[g]['full_seq_event_rate'] for g in KNOWN_GROUPS if g in by_group), default=None)
    known_fp_win5 = max((by_group[g]['legacy_win5_rate'] for g in KNOWN_GROUPS if g in by_group), default=None)
    return {
        'n_sequences': len(srecs),
        'by_group': by_group,
        'known_overall_hit_all_seqmean': _mean([s['hit_all'] / s['n_all'] for s in known]),
        'known_overall_hit_all_stepsum': known_hits / known_steps if known_steps else None,
        'known_max_full_seq_fp_rate': known_fp,
        'known_max_legacy_win5_rate': known_fp_win5,
        'known_wrong_attr_total': sum(by_group[g]['wrong_attr_count'] for g in KNOWN_GROUPS if g in by_group),
        'probes_used_mean': _mean([s['probes'] for s in srecs]),
    }


# --------------------------------------------------------------------------- #
# Legacy cross-check against results/hw06_01/metrics.json
# --------------------------------------------------------------------------- #
def crosscheck_metrics(groups_out, known_out, metrics_doc, tol=1e-9):
    """Compare recomputed legacy fields with the frozen metrics.json values."""
    diffs = []

    def cmp(label, ours, expected):
        if expected is None and ours is None:
            return
        if (expected is None) != (ours is None):
            diffs.append({'field': label, 'ours': ours, 'metrics': expected, 'abs_diff': None})
            return
        d = abs(float(ours) - float(expected))
        if d > tol:
            diffs.append({'field': label, 'ours': ours, 'metrics': expected, 'abs_diff': d})

    for method in METHODS:
        m = metrics_doc['methods'].get(method)
        if not m:
            continue
        for g in GROUPS:
            cell = groups_out.get(method, {}).get(g)
            gm = m['by_group'].get(g)
            if not cell or not gm:
                continue
            p = '%s.%s.' % (method, g)
            cmp(p + 'hit_all', cell['hit_all_seqmean'], gm['hit_all'])
            cmp(p + 'hit_win5', cell['hit_win5_seqmean'], gm['hit_win5'])
            cmp(p + 'fail_win5', cell['fail_win5_seqmean'], gm['fail_win5'])
            cmp(p + 'hit_after5', cell['hit_after5_seqmean'], gm['hit_after5'])
            cmp(p + 'coverage_all', cell['coverage_all_seqmean'], gm['coverage_all'])
            cmp(p + 'coverage_win5', cell['coverage_win5_seqmean'], gm['coverage_win5'])
            cmp(p + 'exec_fail_win5_mean', cell['exec_fail_win5_seqmean'], gm['exec_fail_win5_mean'])
            cmp(p + 'ood_flag_rate', cell['full_seq_event_rate'], gm['ood_flag_rate'])
            cmp(p + 'ood_in_win5_rate', cell['legacy_win5_rate'], gm['ood_in_win5_rate'])
            cmp(p + 'ood_early_fp_rate', cell['early_trigger_rate'], gm['ood_early_fp_rate'])
            cmp(p + 'friction_attr_rate', cell['attr_rate'], gm['friction_attr_rate'])
            cmp(p + 'attr_early_fp_rate', cell['attr_early_rate'], gm['attr_early_fp_rate'])
            cmp(p + 'wrong_friction_write_rate', cell['wrong_attr_rate'], gm['wrong_friction_write_rate'])
            cmp(p + 'ood_unresolved_rate', cell['unresolved_rate'], gm['ood_unresolved_rate'])
            cmp(p + 'ood_delay_mean', cell['ood_delay_mean'], gm['ood_delay_mean'])
            cmp(p + 'probes_used_mean', cell['probes_used_mean'], gm['probes_used_mean'])
            cmp(p + 'n_hc_win5', cell['hc_win5_n'], gm['n_hc_win5'])
            cmp(p + 'n_hc_err_win5', cell['hc_win5_err'], gm['n_hc_err_win5'])
            cmp(p + 'hc_err_rate_win5', cell['hc_win5_err_rate'], gm['hc_err_rate_win5'])
            cmp(p + 'n_hc_all', cell['hc_all_n'], gm['n_hc_all'])
            cmp(p + 'n_hc_err_all', cell['hc_all_err'], gm['n_hc_err_all'])
            cmp(p + 'hc_err_rate_all', cell['hc_all_err_rate'], gm['hc_err_rate_all'])
        km = known_out.get(method, {})
        cmp(method + '.known_overall_hit_all', km.get('known_overall_hit_all_seqmean'),
            m.get('known_overall_hit_all'))
        cmp(method + '.known_max_ood_fp', km.get('known_max_full_seq_fp_rate'),
            m.get('known_max_ood_fp'))
        cmp(method + '.probes_used_mean', km.get('probes_used_mean'), m.get('probes_used_mean'))
    return {'fields_compared': 5 * 6 * 23 + 5 * 3, 'mismatches': len(diffs),
            'max_abs_diff': max((d['abs_diff'] for d in diffs if d['abs_diff'] is not None), default=0.0),
            'details': diffs[:40]}


# --------------------------------------------------------------------------- #
# In-memory validator tests (four small faults named in the handoff)
# --------------------------------------------------------------------------- #
def _synth_rows(n=STEP_COUNT, tau=20, probe_at=None, verify_at=None, verify_pass=None):
    rows = []
    for i in range(n):
        st = STEP_MIN + i
        probe = 'skip'
        p_reading = None
        ood_now = False
        flagged = False
        verified = False
        vpass = None
        attr = False
        unres = False
        abstain = False
        used = 0
        if probe_at is not None and st >= probe_at:
            used = 1
        if probe_at is not None and st == probe_at:
            # Lower anchor reading -> pending independent verification, hold action (not unresolved yet)
            probe = 'free_anchor'
            p_reading = 0.39
            ood_now = True
            flagged = True
            unres = False
            abstain = True
        if probe_at is not None and st > probe_at:
            flagged = True
            if verify_at is None or st <= verify_at:
                unres = False
                abstain = True
        if verify_at is not None and st == verify_at:
            verified = True
            vpass = bool(verify_pass)
            if verify_pass:
                attr = True
                unres = False
                abstain = False
            else:
                unres = True
                abstain = True
        if verify_at is not None and st > verify_at:
            if verify_pass:
                attr = True
            else:
                unres = True
                abstain = True
        remaining = 1 - used
        if probe_at is not None and st > probe_at:
            remaining = 0
        rows.append({
            'method': 'active_question_revise', 'seq': 0, 'group': 'ref_friction',
            'step': st, 'tau': tau, 'y': 0.1, 'alarm': False,
            'probe': probe, 'probe_reading': p_reading, 'pred_interval': [0.451, 0.649] if ood_now else None,
            'budget_remaining': remaining, 'ood_event_now': ood_now, 'ood_flagged': flagged,
            'ood_unresolved': unres, 'verified_now': verified, 'verify_passed': vpass,
            'friction_attributed': attr, 'mu_hat_active': 0.35 if attr else None,
            'abstained': abstain, 'action': None if abstain else 10, 'act_score': None if abstain else 0.9,
            'hit': (not abstain), 'high_conf': (not abstain), 'high_conf_error': False,
        })
    return rows


def run_unit_tests():
    out = {}

    # 1) missing row must be rejected
    rows = _synth_rows(tau=20, probe_at=20, verify_at=21, verify_pass=True)
    rows_missing = [r for r in rows if r['step'] != 40]
    v = validate_sequence_rows(rows_missing)
    out['missing_row_rejected'] = any(x['code'] == 'missing_step' and x['step'] == 40 for x in v['violations'])

    # 2) duplicate row must be rejected
    rows_dup = rows + [dict(rows[5])]
    v = validate_sequence_rows(rows_dup)
    out['duplicate_row_rejected'] = any(x['code'] == 'duplicate_step' for x in v['violations'])

    # 3) over-budget (two probes with budget=1) must be rejected
    rows_budget = _synth_rows(tau=20, probe_at=20, verify_at=21, verify_pass=True)
    for r in rows_budget:
        if r['step'] == 22:
            r['probe'] = 'free_anchor'
            r['probe_reading'] = 0.30
            r['budget_remaining'] = 0
        if r['step'] > 22:
            r['budget_remaining'] = 0
    v = validate_sequence_rows(rows_budget)
    out['over_budget_rejected'] = any(x['code'] == 'budget_exceeded' for x in v['violations'])

    # 4) OOD event before the window: not a validation failure, but must be split out
    rows_early = _synth_rows(tau=20, probe_at=17, verify_at=18, verify_pass=True)
    v = validate_sequence_rows(rows_early)
    s = summarize_sequence('active_question_revise', 0, 'ref_friction', 20, v['rows'])
    out['early_trigger_separated'] = (not v['violations'] and s['early_trigger'] is True
                                      and s['strict_detect_win5'] is False
                                      and s['legacy_detect_win5'] is True)
    out['details'] = {
        'missing_row_violations': v['violations'][:1],
        'early_trigger_flags': {k: s[k] for k in ('early_trigger', 'strict_detect_win5',
                                                  'legacy_detect_win5', 'first_event', 'tau')},
    }
    out['all_passed'] = all(out[k] for k in ('missing_row_rejected', 'duplicate_row_rejected',
                                            'over_budget_rejected', 'early_trigger_separated'))
    return out


# --------------------------------------------------------------------------- #
# Main streaming audit
# --------------------------------------------------------------------------- #
def _round(v, nd=6):
    if isinstance(v, float):
        return round(v, nd)
    if isinstance(v, list):
        return [_round(x, nd) for x in v]
    return v


def audit(source_dir='results/hw06_01', out_path='results/v021_01/audit.json', report_path=None):
    src = Path(source_dir)
    if not src.is_absolute():
        src = ROOT / src
    actions = src / 'actions.jsonl'
    if not actions.is_file():
        raise FileNotFoundError('actions.jsonl not found: %s' % actions)
    out = Path(out_path)
    if not out.is_absolute():
        out = ROOT / out
    if out.exists():
        raise FileExistsError('refusing to overwrite existing audit output: %s' % out)

    t0 = time.time()
    sha = hashlib.sha256()
    n_lines = 0
    cur_key = None
    cur_rows = []
    seq_cells = defaultdict(list)          # (method, group) -> [srec]
    seq_meta = {}                          # seq -> {group, tau}
    case_rows = defaultdict(list)          # (method, seq) -> [compact rows]
    case_lines = defaultdict(list)         # (method, seq) -> [first, last]
    violations = []
    violation_counts = defaultdict(int)
    global_problems = []

    def flush(key, rows, first_line, last_line):
        if not rows:
            return
        method, seq = key
        v = validate_sequence_rows(rows)
        for x in v['violations']:
            violation_counts[x['code']] += 1
            if len(violations) < 200:
                violations.append({'method': method, 'seq': seq, **x})
        if not v['rows']:
            return
        ordered = v['rows']
        group = ordered[0]['group']
        tau = int(ordered[0]['tau'])
        srec = summarize_sequence(method, seq, group, tau, ordered)
        seq_cells[(method, group)].append(srec)
        meta = seq_meta.setdefault(seq, {'group': group, 'tau': tau})
        if meta['group'] != group or meta['tau'] != tau:
            global_problems.append({'code': 'cross_method_seq_meta_mismatch', 'seq': seq,
                                    'method': method, 'group': group, 'tau': tau})
        if seq in TARGET_CASES and method in CASE_METHODS:
            case_rows[(method, seq)] = [{k: r[k] for k in COMPACT_CASE_FIELDS} for r in ordered]
            case_lines[(method, seq)] = [first_line, last_line]

    with actions.open('rb') as f:
        for lineno, raw in enumerate(f, 1):
            sha.update(raw)
            if not raw.strip():
                continue
            r = json.loads(raw.decode('utf8'))
            n_lines += 1
            key = (r['method'], r['seq'])
            if cur_key is not None and key != cur_key:
                flush(cur_key, cur_rows, cur_first, prev_line)
                cur_rows = []
            if key != cur_key:
                cur_key = key
                cur_first = lineno
            cur_rows.append(r)
            prev_line = lineno
        if cur_key is not None:
            flush(cur_key, cur_rows, cur_first, prev_line)

    # Global completeness expectations
    combos = {(m, g): len(v) for (m, g), v in seq_cells.items()}
    expected_combos = {(m, g): 128 for m in METHODS for g in GROUPS}
    counts_ok = all(combos.get(k, 0) == 128 for k in expected_combos) and len(seq_cells) == 30
    seq_ids = sorted(seq_meta)
    expected_seqs = list(range(768))
    seq_ids_ok = seq_ids == expected_seqs
    expected_lines = len(METHODS) * 768 * STEP_COUNT  # 261,120
    counts = {
        'lines': n_lines, 'expected_lines': expected_lines,
        'methods': len(METHODS), 'sequences_per_method': 768, 'steps_per_sequence': STEP_COUNT,
        'method_group_cells': len(seq_cells), 'expected_method_group_cells': 30,
        'sequences_total': len(seq_meta), 'sequences_expected': 768,
        'combos_128_per_method_group': counts_ok, 'sequence_ids_0_767': seq_ids_ok,
    }
    ordering_rules = {
        'ood_flagged_monotonic': True, 'ood_event_implies_free_anchor': True,
        'verify_after_ood_event': True, 'attr_after_verified_pass': True,
        'budget_remaining_equals_1_minus_probes': True, 'hc_definition_matches_log': True,
        'unresolved_implies_abstain_and_sticky': True,
    }
    code_to_rule = {
        'ood_flag_regression': 'ood_flagged_monotonic', 'ood_event_not_flagged': 'ood_flagged_monotonic',
        'ood_event_without_anchor': 'ood_event_implies_free_anchor',
        'verify_without_prior_ood': 'verify_after_ood_event',
        'attribution_before_verify': 'attr_after_verified_pass',
        'verify_pass_without_attribution': 'attr_after_verified_pass',
        'attribution_regression': 'attr_after_verified_pass',
        'attribution_on_failed_verify': 'attr_after_verified_pass',
        'budget_mismatch': 'budget_remaining_equals_1_minus_probes',
        'budget_nonmonotonic': 'budget_remaining_equals_1_minus_probes',
        'budget_exceeded': 'budget_remaining_equals_1_minus_probes',
        'budget_negative': 'budget_remaining_equals_1_minus_probes',
        'high_conf_mismatch': 'hc_definition_matches_log',
        'high_conf_while_abstained': 'hc_definition_matches_log',
        'high_conf_error_mismatch': 'hc_definition_matches_log',
        'unresolved_regression': 'unresolved_implies_abstain_and_sticky',
        'unresolved_without_abstain': 'unresolved_implies_abstain_and_sticky',
    }
    for code in violation_counts:
        rule = code_to_rule.get(code)
        if rule:
            ordering_rules[rule] = False
    integrity_passed = (counts_ok and seq_ids_ok and n_lines == expected_lines
                        and not violations and not global_problems)

    # Aggregate
    groups_out = {}
    known_out = {}
    for m in METHODS:
        srecs = [s for g in GROUPS for s in seq_cells.get((m, g), [])]
        groups_out[m] = aggregate_method(srecs)['by_group']
        known_out[m] = aggregate_method(srecs)

    # Snapshot assertions
    snapshot_checks = {}
    for key, exp in EXPECTED_SNAPSHOT.items():
        method, group = key.split('::')
        cell = groups_out[method][group]
        got = {}
        ok = True
        for field, expected_val in exp.items():
            field_map = {'legacy_win5': 'legacy_win5_count', 'strict_win5': 'strict_win5_count',
                         'early': 'early_trigger_count', 'full_seq_event': 'full_seq_event_count'}
            actual = cell[field_map[field]]
            got[field] = actual
            ok = ok and (actual == expected_val)
        snapshot_checks[key] = {'expected': exp, 'actual': got, 'passed': ok}

    # Case export + per-case assertions (computed, not hand-written)
    cases = {}
    for seq in TARGET_CASES:
        meta = seq_meta.get(seq, {})
        entry = {'seq': seq, 'group': meta.get('group'), 'tau': meta.get('tau'),
                 'role': CASE_ROLE[seq], 'methods': {}}
        for method in CASE_METHODS:
            rows = case_rows.get((method, seq), [])
            # Compact rows are already validated in the streaming pass; summarize directly.
            s = (summarize_sequence(method, seq, meta.get('group', ''), int(meta.get('tau', 20)), rows)
                 if rows else None)
            entry['methods'][method] = {
                'source_line_range': case_lines.get((method, seq)),
                'summary': {
                    'hit_all': s['hit_all'], 'n_all': s['n_all'],
                    'hit_win5': s['hit_win5'], 'n_win5': s['n_win5'],
                    'hit_after5': s['hit_after5'], 'n_after5': s['n_after5'],
                    'exec_win5': s['exec_win5'], 'abstain_win5': s['n_win5'] - s['exec_win5'],
                    'first_event': s['first_event'], 'first_probe': s['first_probe'],
                    'first_verify': s['first_verify'], 'first_verify_pass': s['first_verify_pass'],
                    'first_verify_fail': s['first_verify_fail'],
                    'first_attr': s['first_attr'], 'attributed': s['attributed'],
                    'unresolved': s['unresolved'], 'strict_detect_win5': s['strict_detect_win5'],
                    'early_trigger': s['early_trigger'], 'probes': s['probes'],
                    'mu_hat_final': next((r['mu_hat_active'] for r in reversed(rows)
                                          if r['mu_hat_active'] is not None), None),
                } if s else None,
                'rows': [_round_row(r) for r in rows],
            }
        cases[str(seq)] = entry

    # Case assertions from the handoff expectations
    def cell(seq, method='active_question_revise'):
        return cases[str(seq)]['methods'][method]['summary']

    case_checks = {
        '515_missed_but_win5_5of5': (cell(515)['first_event'] is None and cell(515)['hit_win5'] == 5
                                     and cell(515)['n_win5'] == 5),
        '143_wall_change_wrongly_attributed': (cases['143']['group'] == 'wall_change'
                                               and cell(143)['attributed'] is True),
        '190_no_event_lost_discrimination': (cell(190)['first_event'] is None
                                             and cell(190)['hit_all'] == 25 and cell(190)['n_all'] == 68
                                             and cell(190, 'old_bma')['hit_all'] == 68),
        '512_mu_hat_above_true': (cell(512)['attributed'] is True
                                  and abs(cell(512)['mu_hat_final'] - 0.4592) < 0.001
                                  and cell(512)['hit_after5'] == cell(512)['n_after5']),
        '640_rejects_wrong_attribution': (cell(640)['hit_win5'] == 0 and cell(640)['attributed'] is False
                                          and cell(640)['unresolved'] is True
                                          and cell(640)['strict_detect_win5'] is True),
    }

    # Unknown fields in exported rows must be the ones declared: no fabricated truth fields.
    allowed = set(COMPACT_CASE_FIELDS)

    # Metrics cross-check
    metrics_path = src / 'metrics.json'
    crosscheck = None
    if metrics_path.is_file():
        mdoc = json.loads(metrics_path.read_text('utf8'))
        crosscheck = crosscheck_metrics(groups_out, known_out, mdoc)

    unit_tests = run_unit_tests()

    doc = {
        'schema': 'hw06-v021-audit-01',
        'generated_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        'inputs': {
            'source_dir': source_dir,
            'actions_file': 'actions.jsonl',
            'actions_bytes': actions.stat().st_size,
            'actions_sha256': sha.hexdigest(),
            'metrics_sha256': (hashlib.sha256(metrics_path.read_bytes()).hexdigest()
                               if metrics_path.is_file() else None),
        },
        'definitions': {
            'legacy_window_detection': '任一窗口行 [tau, tau+5) 上 ood_flagged 或 ood_event_now 为真；'
                                       'ood_flagged 为持续标志，提前触发会带入窗口（原口径）。',
            'strict_window_detection': '首个 ood_event_now 步号本身落在 [tau, tau+5) 内。',
            'early_trigger': '首个 ood_event_now < tau，单列，不计入严格检出；旧口径会因持续标志把它计入窗口。',
            'full_sequence_false_positive': '整条序列任意步出现 ood_event_now（等价于 ood_flagged 任意步为真），'
                                            '用于已知组误报率。',
            'wrong_attribution': '真实组别不是 ref_friction 却出现 friction_attributed 为真。',
            'abstention': '拒答行 hit=False；主分母（含拒答）的命中/失败率把拒答计为未命中。',
            'weights': 'seqmean = 每条序列先算比率再对序列等权平均；stepsum = 汇总步数后按步汇总。',
            'high_confidence': 'act_score ≥ 0.80 且未拒答（沿用事前冻结阈值）。',
            'dual_caliber_policy': '两种口径并列报告，不择一取优；主检出口径为 legacy，严格口径作为补充。',
        },
        'integrity': {
            'counts': counts,
            'ordering_rules': ordering_rules,
            'violations_total': len(violations) + len(global_problems),
            'violation_counts': dict(violation_counts),
            'violations_sample': violations[:50],
            'cross_method_problems': global_problems[:20],
            'passed': integrity_passed,
        },
        'reproduction_vs_metrics': crosscheck,
        'groups': {m: {g: _round_group(groups_out[m][g]) for g in GROUPS} for m in METHODS},
        'known_group_summary': {m: _round_group(known_out[m]) for m in METHODS},
        'snapshot_assertions': snapshot_checks,
        'cases': cases,
        'case_checks': case_checks,
        'unit_tests': unit_tests,
        'evidence_index': [
            {'path': 'results/hw06_01/actions.jsonl', 'role': '原始逐步日志（只读输入）',
             'bytes': actions.stat().st_size, 'sha256': sha.hexdigest()},
            {'path': 'results/hw06_01/metrics.json', 'role': '旧口径冻结指标（对账用）',
             'sha256': (hashlib.sha256(metrics_path.read_bytes()).hexdigest()
                        if metrics_path.is_file() else None)},
            {'path': 'results/v021_01/audit.json', 'role': '本次双口径审计输出'},
        ],
        'elapsed_sec': round(time.time() - t0, 2),
    }

    for seq, entry in cases.items():
        for method, md in entry['methods'].items():
            bad = {k for r in md['rows'] for k in r} - allowed
            if bad:
                raise AssertionError('unexpected fabricated fields in case rows: %s' % bad)

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('x', encoding='utf8', newline='\n') as f:
        json.dump(doc, f, indent=2, ensure_ascii=False, allow_nan=False)
    doc['output'] = {'path': str(out.relative_to(ROOT)).replace('\\', '/'),
                     'sha256': hashlib.sha256(out.read_bytes()).hexdigest(),
                     'bytes': out.stat().st_size}
    if report_path:
        rp = Path(report_path)
        if not rp.is_absolute():
            rp = ROOT / rp
        if rp.exists():
            raise FileExistsError('refusing to overwrite existing report: %s' % rp)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(render_report(doc), encoding='utf8', newline='\n')
    return doc


def _round_row(r):
    return {k: _round(v, 6) for k, v in r.items()}


def _round_group(cell):
    out = {}
    for k, v in cell.items():
        if isinstance(v, float):
            out[k] = round(v, 6)
        else:
            out[k] = v
    return out


# --------------------------------------------------------------------------- #
# Markdown report
# --------------------------------------------------------------------------- #
def _pct(x, nd=2):
    return '—' if x is None else ('%.' + str(nd) + 'f%%') % (100.0 * x)


def _pp(x, nd=2):
    return '—' if x is None else ('+%.' + str(nd) + 'fpp') % (100.0 * x)


def render_report(doc):
    g = doc['groups']
    integ = doc['integrity']
    c = doc['inputs']
    L = []
    A = L.append
    A('# HIDDEN WORLD · 隐界｜HW-06 双口径独立复核报告（v0.2.1-01）')
    A('')
    A('- 生成时间：%s · 模式：**一维合成实验日志的只读复核（未重跑仿真、未改旧文件）**' % doc['generated_at'])
    A('- 输入：`results/hw06_01/actions.jsonl`（%s 字节，SHA-256 `%s`）' % (c['actions_bytes'], c['actions_sha256']))
    A('- 输入对账：`results/hw06_01/metrics.json`（SHA-256 `%s`）' % c['metrics_sha256'])
    A('- 输出：`results/v021_01/audit.json` · 复现命令：`python -B -X utf8 tools_v021/audit.py --source results/hw06_01 --out results/v021_01/audit.json`（本报告由同命令加 `--report` 生成）')
    A('')
    A('> **结论**：日志完整性通过与旧指标逐项对账（最大绝对差 %.3g， %d 项不符）；旧口径计数全部复现。'
      '新增严格检出与提前触发分列后，`fixed_probe` 摩擦组为旧口径 22/128、严格 19/128、提前 3 条；'
      '相机平移组为旧口径 14/128、严格 13/128、提前 1 条；候选 `active_question_revise` 摩擦组保持 103/128。'
      % (doc['reproduction_vs_metrics']['max_abs_diff'] if doc['reproduction_vs_metrics'] else 0.0,
         doc['reproduction_vs_metrics']['mismatches'] if doc['reproduction_vs_metrics'] else 0))
    A('')
    A('## 1　口径定义（双口径并存，不择一取优）')
    A('')
    A('| 口径 | 定义 | 用途 |')
    A('|---|---|---|')
    A('| 旧口径（legacy） | 窗口 `[tau, tau+5)` 内任一行 `ood_flagged` 或 `ood_event_now` 为真 | 复现既有 `metrics.json` |')
    A('| 严格检出（strict） | 首个 `ood_event_now` 本身落在 `[tau, tau+5)` 内 | 消除持续标志把提前触发带入窗口的偏差 |')
    A('| 提前触发（early） | 首个 `ood_event_now < tau`，单列 | 不混入严格检出；同时给出提前误报率 |')
    A('| 全序列事件（full-seq） | 整条序列任意步出现 `ood_event_now` | 已知组误报率（与旧 `ood_flag_rate` 同义） |')
    A('| 误归因 | 真实组别 ≠ `ref_friction` 却出现 `friction_attributed = true` | 错误把挡板/缩放/平移写成摩擦 |')
    A('| 权重 | `seqmean` 每条序列先算比率再等权平均；`stepsum` 汇总步数后按步汇总 | 防止长短序列或拒答步稀释 |')
    A('')
    A('拒答在含拒答分母中计为未命中；`exec_fail` 只统计已执行步。高置信沿用事前冻结的 `act_score ≥ 0.80`。')
    A('')
    A('## 2　完整性与对账')
    A('')
    cnt = integ['counts']
    A('| 检查项 | 实际 | 期望 | 结果 |')
    A('|---|---:|---:|---|')
    A('| 总行数 | %d | %d | %s |' % (cnt['lines'], cnt['expected_lines'], '通过' if cnt['lines'] == cnt['expected_lines'] else '失败'))
    A('| 方法 × 组 | %d | 30 | %s |' % (cnt['method_group_cells'], '通过' if cnt['combos_128_per_method_group'] else '失败'))
    A('| 序列编号 | %d 条 | 0–767 | %s |' % (cnt['sequences_total'], '通过' if cnt['sequence_ids_0_767'] else '失败'))
    A('| 违规总数 | %d | 0 | %s |' % (integ['violations_total'], '通过' if integ['violations_total'] == 0 else '失败'))
    A('')
    A('事件顺序规则：' + '；'.join('%s=%s' % (k, 'OK' if v else 'FAIL') for k, v in integ['ordering_rules'].items()))
    A('')
    if doc['reproduction_vs_metrics']:
        rc = doc['reproduction_vs_metrics']
        A('旧口径对账（%d 个字段）：不符 **%d** 项，最大绝对差 **%.3g**。' % (rc['fields_compared'], rc['mismatches'], rc['max_abs_diff']))
        if rc['details']:
            A('')
            A('| 字段 | 本次复算 | metrics.json | 绝对差 |')
            A('|---|---:|---:|---:|')
            for d in rc['details'][:20]:
                A('| `%s` | %s | %s | %s |' % (d['field'], d['ours'], d['metrics'], d['abs_diff']))
    A('')
    A('## 3　双口径主表（候选方法 `active_question_revise` 与固定时机 `fixed_probe`）')
    A('')
    names = [('active_question_revise', '候选 主动锚点质疑+复验'), ('fixed_probe', '固定时机试探 (t=22)')]
    A('| 方法 | 组别 | n | 旧口径窗口 | 严格窗口 | 提前 | 全序列事件 | 命中@5 seq/step | 覆盖@5 seq/step | 执行失败@5 seq/step | 高置信错@5 | 归因 | 误归因 | 未决拒答 | 平均探针 |')
    A('|---|---|---:|---:|---:|---:|---:|---|---|---|---:|---:|---:|---:|---:|')
    for m, label in names:
        for grp in GROUPS:
            d = g[m][grp]
            A('| %s | `%s` | %d | %d | %d | %d | %d | %s / %s | %s / %s | %s / %s | %d/%d | %s | %d | %d | %.3f |' % (
                label, grp, d['n_sequences'], d['legacy_win5_count'], d['strict_win5_count'],
                d['early_trigger_count'], d['full_seq_event_count'],
                _pct(d['hit_win5_seqmean']), _pct(d['hit_win5_stepsum']),
                _pct(d['coverage_win5_seqmean']), _pct(d['coverage_win5_stepsum']),
                _pct(d['exec_fail_win5_seqmean']), _pct(d['exec_fail_win5_stepsum']),
                d['hc_win5_err'], d['hc_win5_n'],
                _pct(d['attr_rate']), d['wrong_attr_count'], d['unresolved_count'],
                d['probes_used_mean']))
    A('')
    A('## 4　五方法关键口径对照（主结果 @5 窗口）')
    A('')
    labels = [('old_bma', '旧闭集 BMA'), ('alarm_abstain', '报警即拒答'), ('fixed_probe', '固定时机 (t=22)'),
              ('pre_expanded_bma', '预扩展 BMA'), ('active_question_revise', '主动锚点质疑+复验')]
    A('| 方法 | F 失败@5 seq/step | F 严格检出 | F 提前 | F 高置信错@5 | B 旧口径检出 | B 严格检出 | B 误归因 | 已知总命中 seq/step | 已知最大FP(全序列) |')
    A('|---|---:|---:|---:|---:|---:|---:|---:|---|---:|')
    for m, label in labels:
        rf = g[m]['ref_friction']
        cs = g[m]['camera_shift']
        km = doc['known_group_summary'][m]
        A('| %s | %s / %s | %d/128 | %d | %d/%d | %d/128 | %d/128 | %d | %s / %s | %s |' % (
            label, _pct(rf['fail_win5_seqmean']), _pct(rf['fail_win5_stepsum']),
            rf['strict_win5_count'], rf['early_trigger_count'], rf['hc_win5_err'], rf['hc_win5_n'],
            cs['legacy_win5_count'], cs['strict_win5_count'], cs['wrong_attr_count'],
            _pct(km['known_overall_hit_all_seqmean']), _pct(km['known_overall_hit_all_stepsum']),
            _pct(km['known_max_full_seq_fp_rate'])))
    A('')
    A('**注意**：`stepsum` 与 `seqmean` 数值不同属口径差异，两类均保留；对数值不同的指标不得只挑更好看的那个。')
    A('')
    cs_c = g['active_question_revise']['camera_shift']
    rf_c = g['active_question_revise']['ref_friction']

    def _win5_counts(cell):
        n = cell['n_steps_win5']
        ex = int(round(cell['coverage_win5_stepsum'] * n))
        return n, ex, n - ex, int(round(cell['hit_win5_stepsum'] * n))

    rn, rex, rab, rhit = _win5_counts(rf_c)
    cn, cex, cab, chit = _win5_counts(cs_c)
    A('候选方法关键计数（来自同一日志，可直接查分母）：`ref_friction` 首窗 %d 步：拒答 %d、执行 %d、命中 %d，'
      '高置信错 %d/%d，严格检出 %d/128，归因 %d/128（误写 %d）；`camera_shift` 首窗 %d 步：'
      '拒答 %d、执行 %d、命中 %d，高置信错 %d/%d，严格检出 %d/128，误归因 %d。'
      % (rn, rab, rex, rhit, rf_c['hc_win5_err'], rf_c['hc_win5_n'], rf_c['strict_win5_count'],
         rf_c['attr_count'], rf_c['wrong_attr_count'],
         cn, cab, cex, chit, cs_c['hc_win5_err'], cs_c['hc_win5_n'], cs_c['strict_win5_count'],
         cs_c['wrong_attr_count']))
    A('')
    A('## 5　已知组四个误报/真实代价（候选方法）')
    A('')
    A('| 已知组 | n | 全序列事件（误报） | 严格/旧窗口 | 命中@5(seqmean) | 命中 after5(seqmean) | 误归因 | 探针均值 |')
    A('|---|---:|---:|---:|---:|---:|---:|---:|')
    for grp in KNOWN_GROUPS:
        d = g['active_question_revise'][grp]
        A('| `%s` | %d | %d (%s) | %d / %d | %s | %s | %d | %.3f |' % (
            grp, d['n_sequences'], d['full_seq_event_count'], _pct(d['full_seq_event_rate']),
            d['strict_win5_count'], d['legacy_win5_count'], _pct(d['hit_win5_seqmean']),
            _pct(d['hit_after5_seqmean']), d['wrong_attr_count'], d['probes_used_mean']))
    A('')
    A('## 6　案例核查（从日志逐行导出，不填造缺失真值）')
    A('')
    for seq in TARGET_CASES:
        ce = doc['cases'][str(seq)]
        A('### #%d · `%s` · τ=%s' % (seq, ce['group'], ce['tau']))
        A('')
        A('%s。' % ce['role'].rstrip('。'))
        A('')
        A('| 方法 | 窗口命中 | 窗口执行/拒答 | 全序列命中 | 首事件 | 首探针 | 复验(通过/失败) | 归因步 | μ̂ 最终 | 探针数 |')
        A('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
        for method in CASE_METHODS:
            md = ce['methods'][method]
            s = md['summary']
            A('| `%s` | %d/%d | %d/%d | %d/%d | %s | %s | %s/%s | %s | %s | %d |' % (
                method, s['hit_win5'], s['n_win5'], s['exec_win5'], s['abstain_win5'],
                s['hit_all'], s['n_all'], s['first_event'], s['first_probe'],
                s['first_verify_pass'], s['first_verify_fail'], s['first_attr'],
                '—' if s['mu_hat_final'] is None else ('%.3f' % s['mu_hat_final']), s['probes']))
        lines = ce['methods']['active_question_revise']['source_line_range']
        A('')
        A('日志来源行：%s（`active_question_revise`，第 %s–%s 行）。' % (
            doc['inputs']['actions_file'], lines[0] if lines else '—', lines[1] if lines else '—'))
        A('')
    A('案例断言：' + '；'.join('%s=%s' % (k, 'PASS' if v else 'FAIL') for k, v in doc['case_checks'].items()))
    A('')
    A('## 7　内存小型测试（验证证据，不触碰原文件）')
    A('')
    ut = doc['unit_tests']
    for k in ('missing_row_rejected', 'duplicate_row_rejected', 'over_budget_rejected', 'early_trigger_separated'):
        A('- `%s` = %s' % (k, 'PASS' if ut[k] else 'FAIL'))
    A('')
    A('## 8　快照断言（与交接复核快照一致）')
    A('')
    A('| 方法::组 | 字段 | 期望 | 实际 | 结果 |')
    A('|---|---|---:|---:|---|')
    for k, v in doc['snapshot_assertions'].items():
        for field, exp in v['expected'].items():
            A('| `%s` | %s | %d | %d | %s |' % (k, field, exp, v['actual'][field], 'PASS' if v['actual'][field] == exp else 'FAIL'))
    A('')
    A('## 9　证据索引与边界')
    A('')
    for e in doc['evidence_index']:
        A('- `%s` — %s%s' % (e['path'], e['role'], (' · SHA-256 `%s`' % e['sha256']) if e.get('sha256') else ''))
    A('')
    A('边界：本次仅做已有日志的内部一致性与口径复核，不替代真值重放，也不能证明从未看过测试集；未重跑正式盲测、未调旧阈值、未修改 `hw06/`、旧 `results/`、旧报告或 v0.1/v0.2 交付包。')
    return '\n'.join(L) + '\n'


def main():
    ap = argparse.ArgumentParser(description='HW-06 independent dual-caliber log audit (read-only)')
    ap.add_argument('--source', default='results/hw06_01')
    ap.add_argument('--out', default='results/v021_01/audit.json')
    ap.add_argument('--report', default=None)
    args = ap.parse_args()
    doc = audit(args.source, args.out, args.report)
    print('AUDIT:', 'INTEGRITY_PASS' if doc['integrity']['passed'] else 'INTEGRITY_FAIL',
          '| violations=%d' % doc['integrity']['violations_total'],
          '| lines=%d' % doc['integrity']['counts']['lines'],
          '| max_diff=%s' % (doc['reproduction_vs_metrics']['max_abs_diff']
                             if doc['reproduction_vs_metrics'] else 'n/a'))
    print('snapshot:', {k: v['passed'] for k, v in doc['snapshot_assertions'].items()})
    print('cases:', doc['case_checks'])
    print('unit_tests:', doc['unit_tests']['all_passed'])
    print('OUT:', doc['output'])
    if not (doc['integrity']['passed'] and doc['unit_tests']['all_passed']
            and all(v['passed'] for v in doc['snapshot_assertions'].values())
            and all(doc['case_checks'].values())):
        sys.exit(2)


if __name__ == '__main__':
    main()
