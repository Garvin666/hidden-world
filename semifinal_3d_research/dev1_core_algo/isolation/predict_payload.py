"""Restricted prediction payload entry (runs INSIDE the container, :ro /params).

Reads ONLY /in (public inputs) and /params (frozen params + sanitized sources),
writes ONLY /out. No network, no host paths, no truth. Formal semantics are wired
by the prediction stage; this stub validates the entry contract and --help.
"""
import argparse
import json
import os
import sys


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--split', default='both', choices=('eval', 'stress', 'both', 'real_shift'))
    ap.add_argument('--self-check', action='store_true',
                    help='verify /in readable, /out writable, /private and /truth absent')
    args = ap.parse_args(argv)
    if args.self_check:
        checks = {}
        checks['in_readable'] = os.path.isdir('/in') and os.access('/in', os.R_OK)
        checks['out_writable'] = os.path.isdir('/out') and os.access('/out', os.W_OK)
        checks['private_absent'] = not os.path.exists('/private')
        checks['truth_absent'] = not os.path.exists('/truth')
        print(json.dumps(checks))
        return 0 if all(checks.values()) else 3
    print('predict_payload: formal stage not wired in dev mode; nothing to do')
    return 0


if __name__ == '__main__':
    sys.exit(main())
