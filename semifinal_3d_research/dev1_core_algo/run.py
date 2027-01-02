"""Q4 dev-only pipeline runner (seeds WITHHELD-WITHHELD consumed; formal 181xx/182xx never run without isolation)."""
import argparse
from common_r import R_DIR
from decision import experiment as EX


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage', required=True, choices=['dev', 'calibrate', 'select', 'freeze'])
    args = ap.parse_args(argv)
    if args.stage == 'dev':
        EX.run_dev(); print('stage dev finished')
    elif args.stage == 'calibrate':
        EX.run_calibrate(); print('stage calibrate finished')
    elif args.stage == 'select':
        EX.run_select(); print('stage select finished')
    elif args.stage == 'freeze':
        from decision import freeze as FZ
        FZ.freeze_protocol(); print('stage freeze finished')


if __name__ == '__main__':
    main()
