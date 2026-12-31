"""Q5 one-shot formal blind data generator. Writes ONLY public inputs to _stage/ and truth to private/truth/.
Refuses overwrite; requires frozen.json; asserts no truth keys in public records. Never enters container."""
import argparse, json, sys
from pathlib import Path
import numpy as np
from common_r import R_DIR, canonical_json, sha256_file, sha256_text, utc_now, write_json, write_jsonl
from paired import physics as PH
from paired import worlds as W

FORBIDDEN_PUBLIC = {'truth','mechanism','ood','true_kind','version','world1','world2','family_id','seed','mu_true','k_true','s_true','b_true','outlier_slots','family_index'}


def _rid(*parts):
    return 'r5_' + sha256_text('|'.join(map(str, parts)))[:16]


def _assert_public(obj):
    bad = set()
    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k in FORBIDDEN_PUBLIC: bad.add(k)
                walk(v)
        elif isinstance(o, list):
            for v in o: walk(v)
    walk(obj)
    if bad: raise SystemExit(f'public payload leak keys: {sorted(bad)}')


def build_decision(cfg):
    pub, tru = [], []
    for split in ('eval', 'stress', 'real_shift'):
        sc = cfg[split]
        for seed in sc['seeds']:
            n = int(sc['per_seed'])
            profile = 'real_shift' if split == 'real_shift' else 'default'
            for idx in range(n):
                w = W.make_world(int(seed), idx, profile=profile)
                fam = w['family_id']; tr = w['truth']; task = w['public']
                rid = _rid('decision', split, fam)
                rec = {'rec_id': rid, 'split': split,
                       'task': {k: val for k, val in task.items() if k != 'evidence'},
                       'evidence': task['evidence']}
                _assert_public(rec); pub.append(rec)
                tru.append({'rec_id': rid, 'split': split, 'seed': int(seed), 'family_id': fam,
                            'mechanism': tr['mechanism'], 'ood': bool(tr['ood']),
                            'goal_m': task['goal_m'], 'tol_m': task['tol_m'], 'mass_kg': task['mass_kg'],
                            'deadline_s': task['deadline_s'], 'params': tr['params']})
    sc = cfg['clean_n_formal']
    for idx in range(int(sc['n'])):
        w = W.make_world(int(sc['seed']), idx, force_mechanism='clean')
        fam = w['family_id']; tr = w['truth']; task = w['public']
        rid = _rid('clean_n', sc['seed'], fam)
        rec = {'rec_id': rid, 'split': 'clean_n', 'task': {k: val for k, val in task.items() if k != 'evidence'}, 'evidence': task['evidence']}
        _assert_public(rec); pub.append(rec)
        tru.append({'rec_id': rid, 'split': 'clean_n', 'seed': int(sc['seed']), 'family_id': fam,
                    'mechanism': tr['mechanism'], 'ood': False, 'goal_m': task['goal_m'], 'tol_m': task['tol_m'],
                    'mass_kg': task['mass_kg'], 'deadline_s': task['deadline_s'], 'params': tr['params']})
    return pub, tru


def _k_family(seed, idx):
    rng = np.random.default_rng(np.random.SeedSequence(int(seed), spawn_key=(int(idx), 77)))
    s_obs = 1.0 + float(rng.normal(0.06, 0.04))
    obs = {'position': 0.90, 'value': round(float(PH.camera(0.90, s_obs, 0.0)) + float(rng.normal(0.0, 0.01)), 6),
           'sigma': 0.045, 'origin_id': 'obs_main'}
    return obs


def _k_origin(seed, idx, version, true_s, origin_index):
    """Independent archive origin; spawn keys match s1/knowledge.py (177+500*oi, +100 for M)."""
    rng = np.random.default_rng(np.random.SeedSequence(
        int(seed), spawn_key=(int(idx), 177 + 500 * int(origin_index) + (100 if version == 'M' else 0))))
    arch = []
    for p in (0.20, 0.30, 0.80, 0.90):
        y = round(float(PH.camera(p, true_s, 0.0)) + float(rng.normal(0.0, 0.015)), 6)
        arch.append({'position': p, 'value': y, 'sigma': 0.015, 'origin_id': f'archive_origin_{origin_index}'})
    return arch


def _k_arch(seed, idx, version, true_s):
    rng2 = np.random.default_rng(np.random.SeedSequence(int(seed), spawn_key=(int(idx), 178 if version == 'W' else 278)))
    contam = bool(rng2.random() < 0.05)
    arch = _k_origin(seed, idx, version, true_s, 0)
    single = [dict(r) for r in arch]
    if contam:
        k = int(rng2.integers(0, len(single)))
        single[k]['value'] = round(float(PH.camera(single[k]['position'], 1.0 if true_s > 1.0 else 1.12, 0.0)), 6)
    whole = [dict(r, value=round(float(PH.camera(r['position'], 1.0 if true_s > 1.0 else 1.12, 0.0)), 6)) for r in arch]
    other = 1.0 if true_s > 1.0 else 1.12
    arch1_clean = _k_origin(seed, idx, version, true_s, 1)     # second clean independent origin
    arch1_flip = _k_origin(seed, idx, version, other, 1)       # second whole-origin-flipped origin
    return arch, single, whole, contam, arch1_clean, arch1_flip


def build_knowledge(cfg):
    sc = cfg['knowledge_formal']; seed, n = int(sc['seed']), int(sc['n'])
    pub, tru = [], []
    for idx in range(n):
        obs = _k_family(seed, idx)
        for version in ('W', 'M'):
            true_s = 1.12 if version == 'W' else 1.0
            arch, single, whole, contam, arch1_clean, arch1_flip = _k_arch(seed, idx, version, true_s)
            variants = {'no_archive': [], 'same_source_copy': [dict(obs)], 'independent_archive': arch,
                        'single_point_contam': single, 'whole_origin_contam': whole,
                        'two_origin_clean': arch + arch1_clean,       # Q6: two clean origins, K recall preserved
                        'two_origin_contam': arch + arch1_flip,       # Q6: 1 clean + 1 whole-flipped; conflict -> unresolved
                        'naive_k8': [dict(obs, origin_id=f'fake_{j}') for j in range(8)]}
            # anonymize public view keys with deterministic permutation
            keys = sorted(variants.keys())
            rr = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(idx, 999 if version == 'W' else 1999)))
            perm = list(rr.permutation(len(keys)))
            arch_pub = {}; mapping = {}
            for j, k in enumerate(keys):
                ak = f'v{int(perm[j])}'
                arch_pub[ak] = variants[k]; mapping[ak] = k
            rid = _rid('knowledge', seed, idx, version)
            rec = {'rec_id': rid, 'obs_calibration': obs, 'archives': arch_pub}
            _assert_public(rec); pub.append(rec)
            tru.append({'rec_id': rid, 'idx': idx, 'version': version, 'true_s': true_s,
                        'contaminated': contam, 'view_map': mapping})
    return pub, tru


def build_withdrawal(cfg):
    sc = cfg['withdrawal_formal']; seed, n = int(sc['seed']), int(sc['n'])
    p1, p2, tru = [], [], []
    for idx in range(n):
        f = W.make_withdrawal_family(seed, idx)
        rid = _rid('withdrawal', seed, idx)
        rec1 = {'rec_id': rid, 's0_evidence': f['s0_evidence'], 's1_extra': f['s1_extra'], 'goals': f['goals']}
        _assert_public(rec1); p1.append(rec1)
        sem = ['correct', 'support_original', 'uninformative']
        rr = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(idx, 555)))
        perm = list(rr.permutation(3))
        s2_pub = {}; mapping = {}
        for j, k in enumerate(sem):
            ak = f's{int(perm[j])}'
            s2_pub[ak] = f['s2_archive'][k]; mapping[ak] = k
        rec2 = {'rec_id': rid, 's0_evidence': f['s0_evidence'], 's2_archive': s2_pub, 'goals': f['goals']}
        _assert_public(rec2); p2.append(rec2)
        tru.append({'rec_id': rid, 'idx': idx, 'true_kind': f['true_kind'], 'goals': f['goals'],
                    'world1': {'mu': f['world1']['mu'], 'k': f['world1']['k']},
                    'world2': {'mu': f['world2']['mu'], 'k': f['world2']['k']},
                    's2_map': mapping})
    return p1, p2, tru


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--split', default='all', choices=['all'])
    args = ap.parse_args(argv)
    fz = R_DIR / 'protocol' / 'frozen.json'
    if not fz.exists(): raise SystemExit('protocol/frozen.json missing; run run.py --stage freeze first')
    proto = json.loads(fz.read_text(encoding='utf-8'))
    if not proto.get('formal_eval_allowed'):
        raise SystemExit('BLOCKED: formal_eval_allowed=false')
    manp = R_DIR / 'sealed' / 'manifest.json'
    if manp.exists(): raise SystemExit('sealed/manifest.json exists; refusing overwrite (one-shot formal)')
    for p in (R_DIR / 'private' / 'truth' / 'decision.jsonl', R_DIR / 'private' / 'truth' / 'knowledge.jsonl',
              R_DIR / 'private' / 'truth' / 'withdrawal.jsonl', R_DIR / '_stage' / 'main' / 'in' / 'decision.jsonl'):
        if p.exists(): raise SystemExit(f'refusing overwrite existing formal artifact: {p}')
    cfg = proto['seeds']
    d_pub, d_tru = build_decision(cfg)
    k_pub, k_tru = build_knowledge(cfg)
    w1_pub, w2_pub, w_tru = build_withdrawal(cfg)
    # write private truth
    td = R_DIR / 'private' / 'truth'; td.mkdir(parents=True, exist_ok=True)
    write_jsonl(td / 'decision.jsonl', d_tru)
    write_jsonl(td / 'knowledge.jsonl', k_tru)
    write_jsonl(td / 'withdrawal.jsonl', w_tru)
    # write public staging (container inputs)
    st = R_DIR / '_stage'
    for phase, files in (('main', {'decision.jsonl': d_pub, 'knowledge.jsonl': k_pub}),
                         ('w1', {'withdrawal_p1.jsonl': w1_pub}),
                         ('w2', {'withdrawal_p2.jsonl': w2_pub})):
        ind = st / phase / 'in'; ind.mkdir(parents=True, exist_ok=True)
        for name, rows in files.items():
            write_jsonl(ind / name, rows)
    params_pub = {'schema': 'q5-frozen-params-v1', 'protocol_id': proto['protocol_id'], 'params_protocols': proto['params_protocols']}
    for phase in ('main', 'w1', 'w2'):
        pd = st / phase / 'params'; pd.mkdir(parents=True, exist_ok=True)
        if (pd / 'frozen_params.json').exists(): (pd / 'frozen_params.json').unlink()
        write_json(pd / 'frozen_params.json', params_pub)
    hashes = {'decision_public': sha256_file(st / 'main' / 'in' / 'decision.jsonl'),
              'knowledge_public': sha256_file(st / 'main' / 'in' / 'knowledge.jsonl'),
              'withdrawal_p1_public': sha256_file(st / 'w1' / 'in' / 'withdrawal_p1.jsonl'),
              'withdrawal_p2_public': sha256_file(st / 'w2' / 'in' / 'withdrawal_p2.jsonl'),
              'truth_decision': sha256_file(td / 'decision.jsonl'),
              'truth_knowledge': sha256_file(td / 'knowledge.jsonl'),
              'truth_withdrawal': sha256_file(td / 'withdrawal.jsonl')}
    _public_hashes = {'decision_public': hashes['decision_public'], 'knowledge_public': hashes['knowledge_public'],
                      'withdrawal_p1_public': hashes['withdrawal_p1_public'], 'withdrawal_p2_public': hashes['withdrawal_p2_public']}
    # Q6 zero-patch ordering: frozen.json must reach its FINAL content BEFORE the manifest
    # freezes its sha256, so manifest.frozen_sha256 == sha256(current protocol/frozen.json) forever.
    proto['formal_data_generated'] = True
    proto['formal_data_generated_at_utc'] = utc_now()
    fz.write_text(json.dumps(proto, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    man = {'schema': 'q6-sealed-manifest-v1', 'protocol_id': proto['protocol_id'], 'created_at_utc': utc_now(),
           'frozen_sha256': sha256_file(fz), 'isolation_level': 'zero_bind_mount_docker_container',
           'formal_eval_allowed': True, 'formal_eval_status': 'FORMAL_ONESHOT_DATA_GENERATED',
           'public_inputs': _public_hashes,
           'n_decision_records': len(d_pub), 'n_knowledge_records': len(k_pub),
           'n_withdrawal_records': len(w1_pub),
           'truth_private_hashes': {'decision': hashes['truth_decision'], 'knowledge': hashes['truth_knowledge'],
                                    'withdrawal': hashes['truth_withdrawal']},
           'predictions': {}, 'scores': {}}
    write_json(manp, man)
    print('generated formal blind data: decision', len(d_pub), 'knowledge', len(k_pub), 'withdrawal', len(w1_pub))


if __name__ == '__main__':
    main()
