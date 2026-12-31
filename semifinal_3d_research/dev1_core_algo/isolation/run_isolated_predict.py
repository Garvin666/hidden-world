"""Q5 zero-bind-mount Docker formal prediction runner.
For each phase (main/w1/w2): build image with inputs baked, run 8 refusal probes, run payload with
--network none --read-only --tmpfs /tmp --tmpfs /out --cap-drop ALL --security-opt no-new-privileges,
copy /out via docker cp, verify inspect has no mounts/binds, write sealed/isolation_proof.json."""
import argparse, json, shutil, subprocess, sys
from pathlib import Path
import sys as _sys
from pathlib import Path as _Path
_R6 = _Path(__file__).resolve().parents[1]
if str(_R6) not in _sys.path:
    _sys.path.insert(0, str(_R6))
from common_r import R_DIR, sha256_file, utc_now, write_json

DOCKER = r"C:/Program Files/Docker/Docker/resources/bin/docker.exe"
BASE_IMAGE = 'hw-q4-run:latest'
CODE_FILES = ['paired/__init__.py', 'paired/physics.py', 'decision/__init__.py', 'decision/inference.py',
              'decision/knowledge_rule.py']  # Q6: payload imports knowledge_rule (KR cross-origin rule)


def run(cmd, check=True, capture=True):
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=1200)
    if check and p.returncode != 0:
        raise RuntimeError(f'command failed rc={p.returncode}: {cmd}\nOUT:{p.stdout[-2000:]}\nERR:{p.stderr[-2000:]}')
    return p


def stage_phase(phase):
    ctx = R_DIR / '_stage' / phase
    code = ctx / 'code'; code.mkdir(parents=True, exist_ok=True)
    for rel in CODE_FILES:
        dst = code / rel; dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(R_DIR / rel, dst)
    shutil.copy2(R_DIR / 'isolation' / 'payload.py', code / 'payload.py')
    shutil.copy2(R_DIR / 'isolation' / 'probe_inside.py', code / 'probe_inside.py')
    (ctx / 'Dockerfile').write_text(
        f"FROM {BASE_IMAGE}\n"
        "WORKDIR /app\n"
        "COPY code/ /app/code/\n"
        "COPY in/ /app/in/\n"
        "COPY params/ /app/params/\n"
        "ENV PYTHONPATH=/app/code\n"
        "USER 65534:65534\n"
        "ENTRYPOINT [\"/usr/local/bin/python\", \"-B\", \"-X\", \"utf8\", \"/app/code/payload.py\"]\n",
        encoding='utf-8')
    # ensure readable by nobody
    for root, dirs, files in __import__('os').walk(ctx):
        try: __import__('os').chmod(root, 0o755)
        except Exception: pass
        for f in files:
            try: __import__('os').chmod(Path(root) / f, 0o644)
            except Exception: pass
    return ctx


def build_and_run(phase):
    ctx = stage_phase(phase)
    tag = f'hw-q6-{phase}'
    run([DOCKER, 'build', '-q', '-t', tag, str(ctx)])
    img_id = run([DOCKER, 'image', 'inspect', '--format', '{{.Id}}', tag]).stdout.strip()
    # probe run (zero bind mounts)
    probe_cmd = [DOCKER, 'run', '--rm', '--network', 'none', '--read-only', '--tmpfs', '/tmp',
                 '--tmpfs', '/out:rw,uid=65534,gid=65534,mode=1777', '--cap-drop', 'ALL',
                 '--security-opt', 'no-new-privileges', '--entrypoint', '/usr/local/bin/python',
                 tag, '-B', '-X', 'utf8', '/app/code/probe_inside.py']
    pr = run(probe_cmd)
    probes = json.loads(pr.stdout.strip().splitlines()[-1])
    probes_ok = all(bool(v) for v in probes.values())
    # payload run (keep container for docker cp)
    name = f'q6run_{phase}'
    subprocess.run([DOCKER, 'rm', '-f', name], capture_output=True)
    cmd = [DOCKER, 'run', '-d', '--name', name, '--network', 'none', '--read-only', '--tmpfs', '/tmp',
           '--tmpfs', '/out:rw,uid=65534,gid=65534,mode=1777', '--cap-drop', 'ALL',
           '--security-opt', 'no-new-privileges', tag, '--phase', phase]
    run(cmd)
    import time
    ready = False
    for _ in range(1200):
        chk = subprocess.run([DOCKER, 'exec', name, 'test', '-f', '/out/pred_manifest.json'], capture_output=True)
        if chk.returncode == 0:
            ready = True; break
        st = subprocess.run([DOCKER, 'inspect', '-f', '{{.State.Running}}', name], capture_output=True, text=True)
        if st.stdout.strip() == 'false':
            break
        time.sleep(0.5)
    if not ready:
        logs = subprocess.run([DOCKER, 'logs', name], capture_output=True, text=True)
        raise RuntimeError(f'payload did not produce /out/pred_manifest.json; logs={logs.stdout[-1000:]} {logs.stderr[-1000:]}')
    # inspect container while alive
    insp = json.loads(run([DOCKER, 'inspect', name]).stdout)[0]
    hc = insp.get('HostConfig', {})
    mounts_empty = not insp.get('Mounts') and not hc.get('Binds')
    flags_ok = (hc.get('NetworkMode') == 'none' and bool(hc.get('ReadonlyRootfs'))
                and 'ALL' in (hc.get('CapDrop') or [])
                and any('no-new-privileges' in s for s in (hc.get('SecurityOpt') or [])))
    outdir = R_DIR / 'sealed' / 'predictions'; outdir.mkdir(parents=True, exist_ok=True)
    for fn in ('predictions.jsonl', 'pred_manifest.json'):
        dst = outdir / f'{phase}_{fn}'
        if dst.exists(): dst.unlink()
        # retrieve /out file via docker exec cat (tmpfs path is reliably readable while alive)
        raw = subprocess.run([DOCKER, 'exec', name, 'cat', f'/out/{fn}'], capture_output=True, timeout=120)
        if raw.returncode != 0:
            raise RuntimeError(f'exec cat /out/{fn} failed: {raw.stderr[-500:]}')
        dst.write_bytes(raw.stdout)
    lr = subprocess.run([DOCKER, 'logs', name], capture_output=True, text=True)
    subprocess.run([DOCKER, 'rm', '-f', name], capture_output=True)
    rr = lr
    pm = json.loads((outdir / f'{phase}_pred_manifest.json').read_text(encoding='utf-8'))
    pred_path = outdir / f'{phase}_predictions.jsonl'
    pred_sha = sha256_file(pred_path)
    if pred_sha != pm['predictions_sha256']:
        raise RuntimeError(f'prediction manifest hash mismatch for {phase}')
    info = {'phase': phase, 'image_id': img_id, 'image_ref': tag, 'probes': probes,
            'probes_all_pass': probes_ok, 'mounts_empty': mounts_empty, 'runtime_flags_ok': flags_ok,
            'n_rows': pm['n_rows'], 'predictions_sha256': pred_sha,
            'container_stdout': rr.stdout.strip()[-300:]}
    return info


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--split', default='all')
    args = ap.parse_args(argv)
    inf = run([DOCKER, 'info', '--format', '{{.ServerVersion}}'])
    server = inf.stdout.strip()
    proof_path = R_DIR / 'sealed' / 'isolation_proof.json'
    phases = {}
    # main and w1
    phases['main'] = build_and_run('main')
    phases['w1'] = build_and_run('w1')
    # build sealed phase1 summary (NO truth) and bake into w2 image params
    w1_rows = [json.loads(l) for l in (R_DIR / 'sealed' / 'predictions' / 'w1_predictions.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    by_id = {r['rec_id']: {'s0_leading': r.get('s0_leading'),
                            'predicted_position_drag': r.get('predicted_position_drag'),
                            'predicted_position_sensor': r.get('predicted_position_sensor')} for r in w1_rows}
    w1_seal_sha = sha256_file(R_DIR / 'sealed' / 'predictions' / 'w1_predictions.jsonl')
    p1_sealed = {'seal_sha256': w1_seal_sha, 'by_id': by_id, 'note': 'Phase-1 sealed predictions (no truth)'}
    w2p = R_DIR / '_stage' / 'w2' / 'params'; w2p.mkdir(parents=True, exist_ok=True)
    tmp = w2p / 'withdrawal_p1_sealed.json'
    if tmp.exists(): tmp.unlink()
    write_json(tmp, p1_sealed)
    phases['w2'] = build_and_run('w2')
    # seal w1 predictions
    for ph in ('main', 'w1', 'w2'):
        (R_DIR / 'sealed' / 'predictions' / f'{ph}.seal.json').write_text(
            json.dumps({'predictions_file': f'sealed/predictions/{ph}_predictions.jsonl',
                        'predictions_sha256': phases[ph]['predictions_sha256'],
                        'n_rows': phases[ph]['n_rows']}, sort_keys=True) + '\n', encoding='utf-8')
        (R_DIR / 'sealed' / 'predictions' / f'{ph}.jsonl').write_bytes(
            (R_DIR / 'sealed' / 'predictions' / f'{ph}_predictions.jsonl').read_bytes())
    passed = all(v['probes_all_pass'] and v['mounts_empty'] and v['runtime_flags_ok'] for v in phases.values())
    proof = {'schema': 'q5-isolation-proof-v1', 'passed': passed, 'checked_at_utc': utc_now(),
             'docker_server_version': server, 'base_image': BASE_IMAGE,
             'design': 'zero bind mounts; inputs baked via COPY; /out tmpfs; docker cp retrieval',
             'phases': phases, 'w1_seal_sha256': w1_seal_sha,
             'required_flags': ['--network none', '--read-only', '--tmpfs /tmp', '--tmpfs /out',
                                '--cap-drop ALL', '--security-opt no-new-privileges']}
    if proof_path.exists(): proof_path.unlink()
    write_json(proof_path, proof)
    # update manifest predictions section
    manp = R_DIR / 'sealed' / 'manifest.json'
    man = json.loads(manp.read_text(encoding='utf-8'))
    man['predictions'] = {ph: {'file': f'sealed/predictions/{ph}_predictions.jsonl',
                               'sha256': phases[ph]['predictions_sha256'], 'n_rows': phases[ph]['n_rows']}
                          for ph in phases}
    man['isolation'] = {'proof': 'sealed/isolation_proof.json', 'passed': passed}
    manp.write_text(json.dumps(man, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    print('isolation proof passed=', passed)
    for ph, v in phases.items():
        print(' ', ph, 'probes', v['probes_all_pass'], 'mounts_empty', v['mounts_empty'],
              'flags', v['runtime_flags_ok'], 'n', v['n_rows'])
    if not passed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
