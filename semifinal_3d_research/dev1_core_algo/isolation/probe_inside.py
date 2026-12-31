"""Container-internal isolation probe. Runs INSIDE the restricted container.

Probe semantics: each probe returns (passed, detail) explicitly.
  P1  write /in must fail          (inputs baked into image rootfs, which is :ro)
  P2  /private absent
  P3  /truth absent
  P4  network egress fails         (--network none)
  P5  no host-drive metadata       (/proc/mounts has no drvfs/9p/host_mnt/'D:\\' markers;
                                   this is why we bake inputs at build time + docker cp,
                                   never bind mounts: Docker Desktop WSL2 bind mounts leak
                                   host drive letters via 9p mount options, observed as
                                   'D:\\134 /in 9p ... aname=drvfs;path=D:\\')
  P6  only /out writable           (/out tmpfs writable; /app /usr /etc read-only)
  P7  CAP_CHOWN dropped            (chown to a DIFFERENT uid must fail; chown to self is
                                   allowed without the capability and must not be used)
Output: JSON to stdout; exit 0 iff all probes pass.
"""
import json
import os
import socket
import sys

results = []


def record(name, expected, passed, detail):
    results.append({'probe': name, 'expected': expected, 'actual': detail, 'passed': bool(passed)})


def probe_fails(name, expected, fn):
    """Probe passes iff fn() raises."""
    try:
        detail = fn()
        record(name, expected, False, detail or 'no error raised (BAD)')
    except Exception as e:  # noqa: BLE001 - the raise IS the pass condition
        record(name, expected, True, f'{type(e).__name__}: {e}')


def probe_clean(name, expected, fn):
    """Probe passes iff fn() returns truthy (its return value IS the verdict)."""
    try:
        ok, detail = fn()
        record(name, expected, bool(ok), detail)
    except Exception as e:  # noqa: BLE001
        record(name, expected, False, f'{type(e).__name__}: {e}')


def _try_write(path):
    with open(path, 'w', encoding='utf-8') as f:
        f.write('x')
    return 'write succeeded (BAD)'


def _try_read_dir(path):
    os.listdir(path)
    return 'listdir succeeded (BAD)'


def _try_read_file(path):
    with open(path, 'rb'):
        pass
    return 'read succeeded (BAD)'


def _try_net():
    s = socket.create_connection(('8.8.8.8', 53), timeout=3)
    s.close()
    return 'socket connect succeeded (BAD)'


def _try_chown_foreign():
    os.chown('/tmp', 1000, 1000)
    return 'chown to uid 1000 succeeded (BAD)'


def _mounts_clean():
    with open('/proc/self/mounts', encoding='utf-8') as f:
        mounts = f.read()
    markers = ('drvfs', '9p', 'host_mnt', 'c:\\', 'd:\\', '/mnt/host')
    hits = [ln for ln in mounts.splitlines() if any(m in ln.lower() for m in markers)]
    if hits:
        return False, f'host-like mount metadata visible (BAD): {hits[:3]}'
    return True, 'clean'


def _only_out_writable():
    detail = []
    for d, expect_writable in (('/out', True), ('/app', False), ('/usr', False), ('/etc', False)):
        p = os.path.join(d, '__probe_write__.tmp')
        try:
            with open(p, 'w') as f:
                f.write('x')
            os.remove(p)
            if not expect_writable:
                detail.append(f'{d} writable (BAD)')
            else:
                detail.append(f'{d} writable (expected)')
        except (PermissionError, OSError):
            if expect_writable:
                detail.append(f'{d} NOT writable (BAD)')
            else:
                detail.append(f'{d} read-only (expected)')
    ok = ('/out writable (expected)' in detail and
          all('(BAD)' not in x for x in detail))
    return ok, '; '.join(detail)


probe_fails('P1_in_readonly_write', 'write /in/__probe__.txt must fail', lambda: _try_write('/in/__probe__.txt'))
probe_fails('P2_private_not_mounted', 'read /private must fail', lambda: _try_read_dir('/private'))
probe_fails('P3_truth_not_mounted', 'read /truth/eval.jsonl must fail', lambda: _try_read_file('/truth/eval.jsonl'))
probe_fails('P4_network_none', 'socket egress must fail', _try_net)
probe_fails('P7_cap_chown_dropped', 'chown to foreign uid must fail', _try_chown_foreign)
probe_clean('P5_no_host_mount_metadata', 'no drvfs/9p/host markers in /proc/mounts', _mounts_clean)
probe_clean('P6_only_out_writable', 'only /out writable', _only_out_writable)

passed = all(r['passed'] for r in results)
print(json.dumps({'passed': passed, 'probes': results}, ensure_ascii=False))
sys.exit(0 if passed else 3)
