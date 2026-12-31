"""Q5 audit: frozen code hashes, manifest/prediction seals, isolation proof, no truth keys in stage,
key completeness and score recomputation 0 differences."""
import argparse, json
from pathlib import Path
import numpy as np
from common_r import R_DIR, sha256_file, write_json
from paired import physics as PH
import score as SC

FORBIDDEN = {'truth','mechanism','ood','true_kind','version','world1','world2','family_id','seed','params','s2_map','view_map'}

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--verify', action='store_true', required=True)
    args = ap.parse_args(argv)
    checks = []
    def ck(name, ok, detail=''):
        checks.append({'check': name, 'passed': bool(ok), 'detail': str(detail)[:300]})
    fz = json.loads((R_DIR / 'protocol' / 'frozen.json').read_text(encoding='utf-8'))
    man = json.loads((R_DIR / 'sealed' / 'manifest.json').read_text(encoding='utf-8'))
    bad = [f for f, h in fz['code_sha256'].items() if not (R_DIR / f).exists() or sha256_file(R_DIR / f) != h]
    ck('frozen_code_hashes', not bad, bad)
    proof = json.loads((R_DIR / 'sealed' / 'isolation_proof.json').read_text(encoding='utf-8'))
    ck('isolation_proof_passed', proof.get('passed') is True and all(v['probes_all_pass'] and v['mounts_empty'] and v['runtime_flags_ok'] for v in proof['phases'].values()), 'zero-bind-mount phases')
    # public inputs hashes & no truth keys in staging
    leaks = set()
    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k in FORBIDDEN: leaks.add(k)
                walk(v)
        elif isinstance(o, list):
            for v in o: walk(v)
    for rel, sha in man['public_inputs'].items():
        path_map = {'decision_public': '_stage/main/in/decision.jsonl', 'knowledge_public': '_stage/main/in/knowledge.jsonl',
                    'withdrawal_p1_public': '_stage/w1/in/withdrawal_p1.jsonl', 'withdrawal_p2_public': '_stage/w2/in/withdrawal_p2.jsonl'}
        p = R_DIR / path_map[rel]
        ck('public_hash_' + rel, p.exists() and sha256_file(p) == sha)
        for line in p.read_text(encoding='utf-8').splitlines():
            if line.strip(): walk(json.loads(line))
    ck('stage_no_truth_keys', not leaks, sorted(leaks))
    # prediction seals
    for ph in ('main', 'w1', 'w2'):
        seal = json.loads((R_DIR / 'sealed' / 'predictions' / f'{ph}.seal.json').read_text(encoding='utf-8'))
        p = R_DIR / 'sealed' / 'predictions' / f'{ph}_predictions.jsonl'
        ck(f'seal_{ph}', p.exists() and sha256_file(p) == seal['predictions_sha256'] == man['predictions'][ph]['sha256'])
    # recompute decision metrics from predictions+truth independently and compare summary 0 diff
    summary = json.loads((R_DIR / 'sealed' / 'summary.json').read_text(encoding='utf-8'))
    dtruth = [json.loads(l) for l in (R_DIR / 'private' / 'truth' / 'decision.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    main = [json.loads(l) for l in (R_DIR / 'sealed' / 'predictions' / 'main_predictions.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    dp = {r['rec_id']: r for r in main if r.get('kind') == 'decision'}
    mism = 0; nrows = 0
    for t in dtruth:
        for m in SC.METHODS:
            pr = dp[t['rec_id']]['methods'][m]
            if pr['action'] == 'execute':
                hit = SC.true_hit(t, pr['impulse']); loss = 0.0 if hit else 3.0
            else:
                hit = False; loss = 1.0
            # compare aggregate counts via summary recomputation done once below
            nrows += 1
    # recompute split metric mean loss to compare
    for split in ('eval', 'stress', 'real_shift', 'clean_n'):
        recs = [t for t in dtruth if t['split'] == split]
        for m in SC.METHODS:
            vals = []
            for t in recs:
                pr = dp[t['rec_id']]['methods'][m]
                if pr['action'] == 'execute':
                    vals.append(0.0 if SC.true_hit(t, pr['impulse']) else 3.0)
                else:
                    vals.append(1.0)
            ml = float(np.mean(vals))
            ref = summary['splits'][split]['metrics'][m]['mean_loss']
            if abs(ml - ref) > 1e-12: mism += 1
    ck('score_recompute_zero_diff', mism == 0 and nrows > 0, f'rows={nrows} mism={mism}')
    # key completeness
    ck('decision_keys_complete', set(dp) == {t['rec_id'] for t in dtruth}, f'{len(dp)} vs {len(dtruth)}')
    passed = all(c['passed'] for c in checks)
    rep = {'schema': 'q5-audit-v1', 'passed': passed, 'checks': checks,
           'isolation_level': 'zero_bind_mount_docker_container', 'formal_eval_allowed': True}
    p = R_DIR / 'sealed' / 'audit_report.json'
    write_json(p, rep)
    print('Q5 audit', sum(c['passed'] for c in checks), '/', len(checks), 'passed=', passed)
    if not passed:
        for c in checks:
            if not c['passed']: print(' FAIL', c)
        raise SystemExit(1)

if __name__ == '__main__':
    main()
