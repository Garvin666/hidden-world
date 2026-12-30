"""HW-05 protocol constants shared by policy and harness. No truth simulator here."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / 'hw05/protocol.json').read_text('utf8'))
PH = CFG['physics']

G = PH['g']
M0 = PH['m0']
MU0 = PH['mu0']
E0 = PH['e0']
E1 = PH['e1']
L0 = PH['L0']
J0 = PH['J0']
LIGHT = PH['light']
HEAVY = PH['heavy']
MOVE_LOW = PH['move_low']
MOVE_HIGH = PH['move_high']
SIGMA = PH['sigma']
READ_TIME = PH['read_time']
TERM_WALL = PH['term_wall']
TERM_TIME = PH['term_time']
TOL = PH['tol']
IMPULSES = np.linspace(CFG['actions']['j0'], CFG['actions']['j1'], CFG['actions']['n'])
PROBES = CFG['design']['probe_spec']
PROBE_NAMES = list(PROBES.keys())
