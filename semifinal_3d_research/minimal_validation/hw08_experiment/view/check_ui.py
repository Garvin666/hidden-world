#!/usr/bin/env python
"""Offline acceptance checker for the HW-08 3D preview (P/index.html).

What it does
------------
1. Static scan of the single-file bundle (no external URLs, no network APIs).
2. Real Chrome + Edge (Playwright channels, offline file://) at 1366x768 and
   1920x1080: WebGL2 support, request log (all file://), console/page errors.
3. Click-driven 7-stage replay for all 7 frozen cases, including anti-leak checks
   before the reveal, budget idempotence, reset/scene-change invalidation,
   pause/step, orbit/zoom/reset view and post-reveal counterfactual branches.
4. Physics cross-check: fixed HW-06 pair + 20 dev samples from 20 different
   seeds (N/W/S/F cycle): positions, readings, terminal and decision/budget
   against Python (world.py / policy.py / run.py), tolerance 1e-3 m.
5. Trajectory checks: closed-form positions at 30/60/120 Hz agree at common
   physical times, no wall penetration, no drift after stop.
6. Fixture mode, manual teaching mode, corrupted-scene handling and WebGL-off
   Canvas2D fallback.
7. Screenshots, report.json / summary.md, and a real-time 30-45 s interaction
   video (frozen replay, precomputed; not live inference).

Run from the project root:
  python -B -X utf8 tasks/HW08_01/view/check_ui.py
Exit code 0 only if every check passes.
"""
import argparse
import hashlib
import json
import math
import re
import shutil
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

VIEW = Path(__file__).resolve().parent
R = VIEW.parent
ROOT = R.parents[1]
P = ROOT / '交付' / 'HW08研究预览_01'
HTML = P / 'index.html'
PREVIEW = P / 'preview.png'
OUT = R / 'results' / 'ui'
EXT_PAT = re.compile(r'https?://', re.I)
PRIVATE_PAT = re.compile(r'(?i)(?:[A-Z]:\\Users\\|[A-Z]:/Users/|[A-Z]:\\Github\\|[A-Z]:/Github/)')
PLACEHOLDERS = ('/*__CSS__*/', '/*__DATA__*/', '/*__PHYSICS__*/', '/*__BRIDGE__*/', '/*__RENDER__*/', '/*__APP__*/')
GROUP_CN = {
    'N': '稳定正常世界', 'W': '挡板恢复系数变化', 'S': '围绕 L 的相机缩放', 'F': '参考摩擦变化',
    'G': '前两次读数之一瞬时跳变', 'B': '相机平移（库外压力组）', 'U': '挡板 + 摩擦复合（留出机制）'
}

sys.path.insert(0, str(R))
import numpy as np  # noqa: E402
import world as W  # noqa: E402
import policy as P_mod  # noqa: E402
import run as RUN  # noqa: E402


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def rel(p):
    try:
        return str(Path(p).resolve().relative_to(ROOT)).replace('\\', '/')
    except Exception:
        return str(p)


class Suite:
    def __init__(self):
        self.checks = {}
        self.failures = []
        self.details = {}

    def ok(self, name, cond, detail=None):
        self.checks[name] = bool(cond)
        if not cond:
            self.failures.append({'check': name, 'detail': str(detail)[:600] if detail is not None else ''})
        if detail is not None:
            self.details.setdefault(name, str(detail)[:600])
        return bool(cond)

    def note(self, name, value):
        self.details[name] = value


def fixture_and_dev_expectations():
    """Python side for fixed pair + 20 dev samples from 20 different seeds."""
    fb = W.fixture_fb_pair()
    fc = W.fixture_four_causes(0.08)
    fixture = {
        'FB': {k: float(v) for k, v in fb.items()},
        'worlds': {
            'F': {'mu_ref': 0.35, 'e': W.E0, 'a': 0.0, 's': 1.0},
            'B': {'mu_ref': W.MU0, 'e': W.E0, 'a': float(fb['shift_b']), 's': 1.0},
        },
        'four': {
            'worlds': {c: {k: float(fc[c][k]) for k in ('e', 'mu', 'a', 's')} for c in ('W', 'S', 'B', 'F')},
            'probe_pred': {c: [float(W.probe_mean(fc[c]['e'], fc[c]['mu'], fc[c]['a'], fc[c]['s'], x)) for x in W.X_PROBES]
                           for c in ('W', 'S', 'B', 'F')},
        },
    }
    rows, groups = [], ('N', 'W', 'S', 'F')
    for k in range(20):
        seed = 10801 + k
        g = groups[k % len(groups)]
        rows.append((seed, g, W.sample_episode_arrays(seed, 1, [g])))
    keys = list(rows[0][2].keys())
    comb = {}
    for key in keys:
        if key == 'n':
            comb[key] = len(rows)
        elif key == 'group':
            comb[key] = np.concatenate([r[2][key] for r in rows])
        else:
            comb[key] = np.concatenate([np.atleast_1d(r[2][key]) for r in rows], axis=0)
    fits = RUN.compute_fits(comb, need_ext=False)
    acts = RUN.select_method_action('adaptive', comb, fits, 0, None)
    thr = json.loads((R / 'results' / 'calibration.json').read_text('utf8'))['methods']['adaptive']['threshold']
    w_all = P_mod.w_of_a(fits['a0'])
    U_all = (1.0 - w_all[:, None]) * fits['D'] + w_all[:, None] * fits['Q'] - W.PROBE_COST
    cases, expected = [], []
    for i, (seed, g, d) in enumerate(rows):
        c = comb
        world = dict(mu_ref=float(c['mu_ref'][i]), e_true=float(c['e_true'][i]), terminal_e=float(c['terminal_e'][i]),
                     a=float(c['a_true'][i]), s=float(c['s_true'][i]), task_m=float(c['task_m'][i]),
                     task_mu=float(c['task_mu'][i]), goal_phys=float(c['goal_phys'][i]))
        D = [float(v) for v in fits['D'][i]]
        Q = [float(v) for v in fits['Q'][i]]
        U = [float(v) for v in U_all[i]]
        xstar = int(acts[i])
        Jstar = float(W.ACTIONS[xstar]) if xstar >= 0 else None
        cases.append({'id': 'D%05d-%s' % (seed, g), 'seed': int(seed), 'group': g, 'y1': float(c['y1'][i]), 'y2': float(c['y2'][i]),
                      'world': world, 'D': D, 'Q': Q, 'w': float(w_all[i]), 'severe': bool(fits['severe'][i]), 'Jstar': Jstar})
        exp = {
            'id': 'D%05d-%s' % (seed, g), 'seed': seed, 'group': g,
            'xStopReg': float(W.impact_stop(W.M0, world['mu_ref'], world['e_true'], W.J0, W.L0)),
            'regMean': float(W.regular_mean(world['e_true'], world['mu_ref'], world['a'], world['s'], W.J0)),
            'probeStops': [float(W.free_stop(W.M0, world['mu_ref'], W.probe_impulse(x))) for x in W.X_PROBES],
            'probeMeans': [float(W.probe_mean(world['e_true'], world['mu_ref'], world['a'], world['s'], x)) for x in W.X_PROBES],
            'xstar': xstar, 'budgetUsed': 1 if xstar >= 0 else 0,
            'sealMean': float(fits['a0'][i]), 'w': float(w_all[i]),
        }
        if Jstar is not None:
            x_t, hit_t, ok_t = W.terminal_point(np.array([world['task_m']]), np.array([world['task_mu']]),
                                                np.array([world['terminal_e']]), np.array([Jstar]), np.array([world['goal_phys']]))
            exp['term'] = {'xEnd': float(np.ravel(x_t)[0]), 'hit': bool(np.ravel(hit_t)[0]), 'ok': bool(np.ravel(ok_t)[0])}
        else:
            exp['term'] = None
        expected.append(exp)
    fixture['threshold'] = float(thr)
    return fixture, cases, expected


def js_physics_batch(page, fixture, cases):
    js = r"""
    ({fixture, cases}) => {
      const PH = window.__hw08.physics, C = PH.C;
      const fb = fixture.FB;
      const out = {fixture: {}, cases: []};
      // fixed pair
      const wF = fixture.worlds.F, wB = fixture.worlds.B;
      const sFreeF = PH.shot(C.M0, wF.mu_ref, wF.e, fb.J_anchor, Infinity, true);
      const sFreeB = PH.shot(C.M0, wB.mu_ref, wB.e, fb.J_anchor, Infinity, true);
      const sRegF = PH.shot(C.M0, wF.mu_ref, wF.e, C.J0, C.L0, false);
      const sRegB = PH.shot(C.M0, wB.mu_ref, wB.e, C.J0, C.L0, false);
      out.fixture = {
        freeF: wF.a + wF.s * sFreeF.xStop, freeB: wB.a + wB.s * sFreeB.xStop,
        regF: wF.a + wF.s * sRegF.xStop, regB: wB.a + wB.s * sRegB.xStop,
        xStopFreeF: sFreeF.xStop, xStopFreeB: sFreeB.xStop
      };
      // four-cause probe means
      out.four = {};
      for (const c of ['W', 'S', 'B', 'F']) {
        const w = fixture.four.worlds[c];
        out.four[c] = C.X_PROBES.map(x => {
          const sh = PH.shot(C.M0, w.mu, w.e, PH.probeImpulse(x), Infinity, true);
          return w.a + w.s * sh.xStop;
        });
      }
      // dev samples
      for (const c of cases) {
        const w = c.world;
        const sR = PH.shot(C.M0, w.mu_ref, w.e_true, C.J0, C.L0, false);
        const regMean = w.a + w.s * sR.xStop;
        const probeStops = [], probeMeans = [];
        for (let j = 0; j < 5; j++) {
          const sh = PH.shot(C.M0, w.mu_ref, w.e_true, PH.probeImpulse(C.X_PROBES[j]), Infinity, true);
          probeStops.push(sh.xStop); probeMeans.push(w.a + w.s * sh.xStop);
        }
        const d = PH.deriveAction(c.D, c.Q, c.w, c.severe);
        let term = null;
        if (c.Jstar !== null) {
          const t = PH.terminal(w.task_m, w.task_mu, w.e_terminal, c.Jstar, w.goal_phys);
          term = {xEnd: t.xEnd, hit: t.hit, ok: t.ok, dist: t.dist};
        }
        out.cases.push({id: c.id, xStopReg: sR.xStop, regMean, probeStops, probeMeans,
          xstar: d.xstar, maxU: d.maxU, term});
      }
      return out;
    }
    """
    return page.evaluate(js, {'fixture': fixture, 'cases': cases})


def compare_dev(s, fixture, expected, js):
    fb = fixture['FB']
    f = js['fixture']
    errs = [
        abs(f['freeF'] - fb['free_reading_F']), abs(f['freeB'] - fb['free_reading_B']),
        abs(f['regF'] - fb['regular_reading_F']), abs(f['regB'] - fb['regular_reading_B'])
    ]
    s.ok('fixed_pair_js_physics_le_1e-3', max(errs) <= 1e-3, 'max_err=%.3e' % max(errs))
    s.note('fixed_pair', {'freeF': f['freeF'], 'freeB': f['freeB'], 'regF': f['regF'], 'regB': f['regB'],
                          'max_err': max(errs), 'free_diff': abs(f['freeF'] - f['freeB'])})
    four_err = 0.0
    for c in ('W', 'S', 'B', 'F'):
        for a, b in zip(js['four'][c], fixture['four']['probe_pred'][c]):
            four_err = max(four_err, abs(a - b))
    s.ok('four_cause_probe_means_le_1e-3', four_err <= 1e-3, 'max_err=%.3e' % four_err)
    byid = {c['id']: c for c in js['cases']}
    max_pos = max_read = 0.0
    dec_bad, budget_bad, term_bad = [], [], []
    for e in expected:
        c = byid[e['id']]
        max_pos = max(max_pos, abs(c['xStopReg'] - e['xStopReg']))
        for a, b in zip(c['probeStops'], e['probeStops']):
            max_pos = max(max_pos, abs(a - b))
        max_read = max(max_read, abs(c['regMean'] - e['regMean']))
        for a, b in zip(c['probeMeans'], e['probeMeans']):
            max_read = max(max_read, abs(a - b))
        if c['xstar'] != e['xstar']:
            dec_bad.append(e['id'])
        if (1 if c['xstar'] >= 0 else 0) != e['budgetUsed']:
            budget_bad.append(e['id'])
        if e['term'] is None:
            if c['term'] is not None:
                term_bad.append(e['id'])
        else:
            t = c['term']
            if t is None or abs(t['xEnd'] - e['term']['xEnd']) > 1e-6 or t['hit'] != e['term']['hit'] or t['ok'] != e['term']['ok']:
                term_bad.append(e['id'])
    s.ok('dev20_positions_le_1e-3', max_pos <= 1e-3, 'max_pos_err=%.3e' % max_pos)
    s.ok('dev20_readings_le_1e-3', max_read <= 1e-3, 'max_read_err=%.3e' % max_read)
    s.ok('dev20_decision_js_eq_python', len(dec_bad) == 0, 'mismatch=' + ','.join(dec_bad))
    s.ok('dev20_budget_consistent', len(budget_bad) == 0 and all((1 if e['xstar'] >= 0 else 0) == e['budgetUsed'] for e in expected), str(budget_bad))
    s.ok('dev20_terminal_js_eq_python', len(term_bad) == 0, 'mismatch=' + ','.join(term_bad))
    s.note('dev20', {'n': len(expected), 'max_pos_err': max_pos, 'max_read_err': max_read,
                     'decision_mismatch': dec_bad, 'terminal_mismatch': term_bad,
                     'seeds': [e['seed'] for e in expected[:5]] + ['...'],
                     'actions': {e['id']: e['xstar'] for e in expected}})


# ------------------------------------------------------------------ page helpers
READY_JS = "window.__hw08 && window.__hw08.ui().frames > 2"


def open_page(ctx, url, errors, requests, init_script=None):
    page = ctx.new_page()
    if init_script:
        page.add_init_script(init_script)
    page.on('pageerror', lambda e: errors.append('pageerror: ' + str(e)))
    page.on('console', lambda m: errors.append('console: ' + m.text) if m.type == 'error' else None)
    page.on('request', lambda r: requests.append(r.url))
    page.goto(url, wait_until='load')
    page.wait_for_function(READY_JS, timeout=20000)
    page.wait_for_timeout(120)
    return page


def ext_requests(reqs):
    out = []
    for u in reqs:
        if u.startswith('file://') or u.startswith('data:') or u.startswith('blob:') or u.startswith('about:'):
            continue
        out.append(u)
    return out


def js(page, expr, arg=None):
    if arg is None:
        return page.evaluate(expr)
    return page.evaluate(expr, arg)


def snap(page):
    return page.evaluate("window.__hw08.snapshot()")


def click(page, sel):
    lo = page.locator(sel).first
    lo.scroll_into_view_if_needed()
    lo.click()
    page.wait_for_timeout(30)


def finish_all(page):
    for _ in range(8):
        st = snap(page)
        playing = bool(st['anim']) and not st['anim']['done']
        if not playing:
            break
        page.evaluate("window.__hw08.finishAnim()")
        page.wait_for_timeout(25)


def visible_text(page):
    return page.evaluate("document.body.innerText")


def _collect_nums(o, out):
    if isinstance(o, bool):
        return
    if isinstance(o, (int, float)):
        out.append(float(o))
    elif isinstance(o, dict):
        for v in o.values():
            _collect_nums(v, out)
    elif isinstance(o, list):
        for v in o:
            _collect_nums(v, out)


def leak_tokens(scene):
    """Hidden truth tokens (group label + non-public parameters) that must not be
    visible before the reveal.  Values that also exist as legitimate public numbers
    (e.g. goal_phys == goal_cam under the identity camera, reg_mean == observed y1)
    or as fixed protocol constants are excluded to avoid false positives."""
    t = scene['truth']
    p = scene['public']
    toks = [GROUP_CN.get(t['group'], '')]
    pub_nums = []
    _collect_nums(p, pub_nums)
    pub4 = set('%.4f' % x for x in pub_nums) | {
        '0.0000', '1.0000', '-0.0000', '0.2500', '0.6500', '0.5500', '0.0450', '3.3000',
        '0.9000', '1.4000', '0.0850', '0.0150', '0.4000', '0.1375', '0.2750', '0.4125'}
    for key in ('mu_ref', 'e_true', 'a_true', 's_true', 'task_m', 'task_mu'):
        v = t.get(key)
        if v is None:
            continue
        s4 = ('%.4f' % float(v))
        if s4 in pub4:
            continue
        toks.append(s4)
    return [x for x in toks if x]


def check_leak(s, tag, page, scene):
    txt = visible_text(page)
    toks = leak_tokens(scene)
    hits = [t for t in toks if t in txt]
    has_reveal = page.locator('.card.reveal').count()
    st = snap(page)
    ok = (not hits) and has_reveal == 0 and (not st['revealed'])
    s.ok('no_truth_leak_' + tag, ok, {'hits': hits, 'reveal_cards': has_reveal, 'revealed': st['revealed']})
    return ok


def run_case_clicks(s, page, scene, do_real_auto=False):
    """Click-driven 7-stage replay for one episode + anti-leak/budget checks."""
    sid = scene['id']
    sc = scene
    p = sc['public']
    tag = sid
    # select via picker button
    page.locator('.pick[data-id="%s"]' % sid).click()
    page.wait_for_timeout(60)
    st = snap(page)
    s.ok('case_%s_initial_state' % tag, st['stage'] == 0 and not st['sealed'] and st['budgetUsed'] == 0 and not st['revealed'] and st['mode'] == 'episodes')
    s.ok('case_%s_stage0_no_truth' % tag, check_leak(s, tag + '_s0', page, sc))
    # stage 0 -> 1
    click(page, '#btnNext'); page.wait_for_timeout(40)
    st = snap(page)
    s.ok('case_%s_stage1' % tag, st['stage'] == 1 and
         ('%.4f' % p['anonymous_history']['y1']) in page.locator('#readouts').inner_text() and
         ('%.4f' % p['anonymous_history']['y2']) in page.locator('#readouts').inner_text(), st['stage'])
    check_leak(s, tag + '_s1', page, sc)
    # stage 1 -> 2 (pre-seal table)
    click(page, '#btnNext'); page.wait_for_timeout(40)
    st = snap(page)
    lefttxt = page.locator('#leftBody').inner_text()
    righttxt = page.locator('#rightBody').inner_text()
    s.ok('case_%s_stage2_preseal' % tag, st['stage'] == 2 and not st['sealed'] and ('D 辨识' in lefttxt) and ('Q 反证' in lefttxt)
         and ('预算 1/1' in lefttxt or '预算 1/1' in righttxt), st['stage'])
    s.ok('case_%s_preseal_no_seal_card' % tag, page.locator('#btnSeal').count() == 1 and page.locator('#leftBody .bigPick').count() == 0)
    s.ok('case_%s_preseal_workpiece_hidden' % tag, '独立工件' not in page.locator('#leftBody').inner_text())
    check_leak(s, tag + '_s2pre', page, sc)
    # seal via real click
    click(page, '#btnSeal'); page.wait_for_timeout(50)
    st = snap(page)
    want_used = 1 if p['xstar'] >= 0 else 0
    s.ok('case_%s_seal_state' % tag, st['sealed'] and st['budgetUsed'] == want_used, st)
    # double charge test: call seal twice more; budget must not change
    page.evaluate("window.__hw08.seal(); window.__hw08.seal();")
    st2 = snap(page)
    s.ok('case_%s_seal_idempotent_budget' % tag, st2['budgetUsed'] == want_used and st2['sealed'])
    s.ok('case_%s_budget_display' % tag, ('1/1' in page.locator('#budgetBadge').inner_text()))
    righttxt = page.locator('#rightBody').inner_text()
    s.ok('case_%s_seal_shows_evidence' % tag, ('所用证据' in righttxt) and ('可反驳本次判断的条件' in righttxt) and ('x_D' in righttxt) and ('x_Q' in righttxt))
    s.ok('case_%s_workpiece_after_seal' % tag, '独立工件' in page.locator('#leftBody').inner_text())
    # no U column before seal was checked; after seal U column appears
    s.ok('case_%s_u_column_after_seal' % tag, ('U' in page.locator('#leftBody table.tbl').first.inner_text()))
    check_leak(s, tag + '_s2post', page, sc)
    # seal -> stage 3
    click(page, '#btnNext'); page.wait_for_timeout(40)
    st = snap(page)
    s.ok('case_%s_stage3_start' % tag, st['stage'] == 3, st['stage'])
    if p['xstar'] >= 0:
        s.ok('case_%s_probe_anim_running' % tag, bool(st['anim']) and not st['anim']['done'] and (not st['zSeen']))
        s.ok('case_%s_probe_next_disabled' % tag, page.locator('#btnNext').is_disabled())
        s.ok('case_%s_probe_z_hidden_while_running' % tag, '%.4f' % p['probe']['z'] not in page.locator('#readouts').inner_text())
        finish_all(page)
        st = snap(page)
        s.ok('case_%s_probe_done' % tag, st['zSeen'] and ('%.4f' % p['probe']['z']) in page.locator('#readouts').inner_text(), st['zSeen'])
    else:
        s.ok('case_%s_skip_no_probe' % tag, (not st['zSeen']) and st['stageDone'], st['zSeen'])
        s.ok('case_%s_skip_budget_kept' % tag, st['budgetUsed'] == 0)
    check_leak(s, tag + '_s3', page, sc)
    # stage 3 -> 4 (independent recheck)
    click(page, '#btnNext'); page.wait_for_timeout(40)
    st = snap(page)
    s.ok('case_%s_stage4_start' % tag, st['stage'] == 4 and bool(st['anim']) and not st['anim']['done'], st['stage'])
    s.ok('case_%s_y3_hidden_while_running' % tag, ('%.4f' % p['y3']) not in page.locator('#readouts').inner_text() and not st['y3Seen'])
    finish_all(page)
    st = snap(page)
    s.ok('case_%s_y3_done' % tag, st['y3Seen'] and ('%.4f' % p['y3']) in page.locator('#readouts').inner_text(), st['y3Seen'])
    check_leak(s, tag + '_s4', page, sc)
    # stage 4 -> 5 (judge)
    click(page, '#btnNext'); page.wait_for_timeout(40)
    st = snap(page)
    rtxt = page.locator('#rightBody').inner_text()
    s.ok('case_%s_stage5' % tag, st['stage'] == 5 and ('判定' in rtxt) and ('阈值' in rtxt) and ('MAP' in rtxt), st['stage'])
    check_leak(s, tag + '_s5', page, sc)
    # stage 5 -> 6 (reveal)
    click(page, '#btnNext'); page.wait_for_timeout(50)
    st = snap(page)
    s.ok('case_%s_stage6_revealed' % tag, st['stage'] == 6 and st['revealed'] and st['frame']['dual'] if st['frame'] else False, st['stage'])
    if p['executed']:
        s.ok('case_%s_terminal_anim_starts' % tag, bool(st['anim']) and st['anim']['kind'] == 'terminal' and not st['anim']['done'])
        finish_all(page)
    else:
        finish_all(page)
    st = snap(page)
    s.ok('case_%s_stage6_done' % tag, st['stageDone'] and st['lastHit'] == bool(p['hit']), {'lastHit': st['lastHit'], 'hit': p['hit']})
    rtxt = page.locator('#rightBody').inner_text()
    s.ok('case_%s_truth_card_visible' % tag, page.locator('.card.reveal').count() >= 1 and '公开真值' in rtxt and GROUP_CN[p['map_class'] if False else sc['truth']['group']] in rtxt)
    s.ok('case_%s_result_text' % tag, ('工件命中' in rtxt) if p['hit'] else (('未命中' in rtxt) or ('暂停' in rtxt)))
    s.ok('case_%s_cf_panel' % tag, page.locator('[data-act="playBranch"]').count() == 6 and ('不是新样本' in rtxt))
    return st


# ------------------------------------------------------------------ suites
def full_browser_suite(s, browser_name, browser, url, viewport, scenes, fixture, cases, expected, shots_dir, do_branches=True, do_full_clicks=True):
    tag = '%s_%dx%d' % (browser_name, viewport['width'], viewport['height'])
    errors, reqs = [], []
    ctx = browser.new_context(viewport=viewport, offline=True, device_scale_factor=1)
    page = open_page(ctx, url, errors, reqs)
    # Software-GL startup can race on the very first page of a fresh browser process;
    # retry cleanly (documented in the report) so the 3-D WebGL2 path is actually exercised.
    init_retries = 0
    while page.evaluate("() => window.__hw08.ui().renderer") != 'webgl2' and init_retries < 3:
        init_retries += 1
        page.close(); page.wait_for_timeout(300 * init_retries)
        reqs.clear(); errors.clear()
        page = open_page(ctx, url, errors, reqs)
    info = page.evaluate("""() => {
      const c=document.createElement('canvas'); let gl=null, err='';
      try{ gl=c.getContext('webgl2'); }catch(e){ err=String(e); }
      return {gl: gl?{version:gl.getParameter(gl.VERSION), renderer:gl.getParameter(gl.RENDERER), vendor:gl.getParameter(gl.VENDOR)}:null,
              err, ua:navigator.userAgent, dpr:devicePixelRatio, iw:innerWidth, ih:innerHeight,
              ui:window.__hw08.ui()};
    }""")
    s.ok('%s_webgl2_supported' % tag, info['gl'] is not None, info)
    s.ok('%s_renderer_webgl2' % tag, info['ui']['renderer'] == 'webgl2', {'renderer': info['ui']['renderer'], 'init_retries': init_retries, 'glError': info['ui'].get('glError'), 'initError': info['ui'].get('initError')})
    # layout containment
    lay = page.evaluate("""() => {
      const r = s => { const e=document.querySelector(s); if(!e) return null; const b=e.getBoundingClientRect(); return {l:b.left,t:b.top,r:b.right,b:b.bottom,w:b.width,h:b.height}; };
      return {docW:document.documentElement.scrollWidth, docH:document.documentElement.scrollHeight, iw:innerWidth, ih:innerHeight,
              left:r('#leftPanel'), center:r('.centerPanel'), right:r('#rightPanel'), wrap:r('#stageWrap'), controls:r('#controls'),
              btns:[...document.querySelectorAll('#controls button')].map(b=>{const q=b.getBoundingClientRect(); return {t:b.textContent.trim(),l:q.left,r:q.right,b:q.bottom,tp:q.top,w:q.width,h:q.height};})};
    }""")
    in_view = (lay['docW'] <= lay['iw'] + 1 and lay['docH'] <= lay['ih'] + 1 and lay['left']['l'] >= 0 and lay['right']['r'] <= lay['iw'] + 1 and
               lay['controls']['b'] <= lay['ih'] + 1 and lay['wrap']['w'] > 200 and lay['wrap']['h'] > 150 and
               all(b['r'] <= lay['iw'] + 1 and b['b'] <= lay['ih'] + 1 and b['w'] > 0 for b in lay['btns']))
    s.ok('%s_layout_fits_viewport' % tag, in_view, {'doc': [lay['docW'], lay['docH']], 'vp': [lay['iw'], lay['ih']], 'wrap': [lay['wrap']['w'], lay['wrap']['h']],
                                                    'nbtns': len(lay['btns']), 'bad': [b['t'] for b in lay['btns'] if not (b['r'] <= lay['iw'] + 1 and b['b'] <= lay['ih'] + 1 and b['w'] > 0)]})
    s.note(tag + '_layout', {'wrap': [round(lay['wrap']['w']), round(lay['wrap']['h'])], 'doc': [lay['docW'], lay['docH']]})

    # consistency of all curated scenes in JS
    cons = page.evaluate("window.__hw08.consistency()")
    s.ok('%s_scene_validation_all_ok' % tag, all(len(c['validate']) == 0 for c in cons), cons)
    chk = [c for c in cons if 'choice' in c]
    s.ok('%s_choice_rederive_7_ok' % tag, all(c['choice']['ok'] for c in chk), [(c['id'], c['choice']['reasons']) for c in chk if not c['choice']['ok']])
    s.ok('%s_choice_count_7' % tag, len(chk) == 7, len(chk))

    # ---- click-driven flow for all 7 cases (Chrome both viewports; Edge at 1366 only full, 1920 subset)
    if do_full_clicks:
        for sc in scenes:
            if sc['kind'] != 'episode':
                continue
            before = snap(page)
            st = run_case_clicks(s, page, sc, False)
            if sc['id'] == 'E10811-194':
                page.screenshot(path=str(shots_dir / ('%s_case01_reveal.png' % tag)))
    # screenshots for this viewport
    page.evaluate("window.__hw08.select('E10811-194'); window.__hw08.quickTo(2)")
    page.wait_for_timeout(120)
    page.screenshot(path=str(shots_dir / ('%s_case01_preseal.png' % tag)))
    page.evaluate("window.__hw08.quickTo(6)")
    page.wait_for_timeout(180)
    page.screenshot(path=str(shots_dir / ('%s_case01_reveal.png' % tag)))
    # other representative states screenshots
    page.evaluate("window.__hw08.select('E10811-775'); window.__hw08.quickTo(6)")
    page.wait_for_timeout(150)
    page.screenshot(path=str(shots_dir / ('%s_case02_paused.png' % tag)))
    page.evaluate("window.__hw08.select('E10811-1'); window.__hw08.quickTo(6)")
    page.wait_for_timeout(150)
    page.screenshot(path=str(shots_dir / ('%s_case05_stable.png' % tag)))
    page.evaluate("window.__hw08.select('E10811-768'); window.__hw08.quickTo(4)")
    page.wait_for_timeout(150)
    page.screenshot(path=str(shots_dir / ('%s_case04_stage4.png' % tag)))

    # ---- counterfactual branch replay (case 01)
    if do_branches:
        page.evaluate("window.__hw08.select('E10811-194'); window.__hw08.quickTo(6)")
        page.wait_for_timeout(80)
        br = scenes[0]['future']['branches']['0']
        page.locator('[data-act="playBranch"][data-branch="0"]').first.click()
        page.wait_for_timeout(50)
        st = snap(page)
        s.ok('%s_cf_starts' % tag, st['cf'] and st['cfAction'] == 0 and st['cfPlaying'] and st['stage'] == 6)
        finish_all(page)
        st = snap(page)
        s.ok('%s_cf_branch0_done' % tag, st['cf'] and st['cfDone'] and st['lastHit'] == bool(br['hit']) and st['cfPlaying'] is False,
             {'lastHit': st['lastHit'], 'frozen': br['hit']})
        rtxt = page.locator('#rightBody').inner_text()
        s.ok('%s_cf_badge_text' % tag, ('事后反事实' in rtxt) and ('不是新样本' in rtxt) and (('分支冻结结果' in rtxt)))
        s.ok('%s_cf_budget_unchanged' % tag, st['budgetUsed'] == 1)
        page.locator('[data-act="cfExit"]').first.click()
        page.wait_for_timeout(60)
        st = snap(page)
        s.ok('%s_cf_exit_restores' % tag, (not st['cf']) and st['lastHit'] == bool(scenes[0]['public']['hit']) and st['budgetUsed'] == 1)
        # a non-executed branch on the alarm case (case 02 branch skip)
        page.evaluate("window.__hw08.select('E10811-775'); window.__hw08.quickTo(6)")
        page.wait_for_timeout(60)
        page.locator('[data-act="playBranch"][data-branch="3"]').first.click()
        page.wait_for_timeout(40)
        finish_all(page)
        st = snap(page)
        br2 = scenes[1]['future']['branches']['3']
        s.ok('%s_cf_case02_branch3' % tag, st['cf'] and st['cfDone'] and st['lastHit'] == bool(br2['hit']) and (st['lastHit'] is False),
             {'lastHit': st['lastHit'], 'branch_alarm': br2['alarm']})
        page.locator('[data-act="cfExit"]').first.click(); page.wait_for_timeout(40)

    # ---- pause / step / reset
    page.evaluate("window.__hw08.select('E10811-778'); window.__hw08.gotoStageAnim(3)")
    page.wait_for_timeout(60)
    st = snap(page)
    s.ok('%s_stage3_anim_paused_ready' % tag, st['paused'] and st['anim'] and st['anim']['kind'] == 'probe' and abs(st['anim']['t']) < 1e-9)
    click(page, '#btnStep'); page.wait_for_timeout(40)
    t1 = snap(page)['anim']['t']
    s.ok('%s_step_advances_1_30' % tag, abs(t1 - 1 / 30) < 1e-6, t1)
    # pause button should now be "继续"
    s.ok('%s_pause_button_label' % tag, '继续' in page.locator('#btnPause').inner_text(), page.locator('#btnPause').inner_text())
    click(page, '#btnPause'); page.wait_for_timeout(320)
    st = snap(page); t2 = st['anim']['t']
    s.ok('%s_resume_advances_realtime' % tag, (not st['paused']) and t2 > t1 + 0.15, {'t1': t1, 't2': t2})
    click(page, '#btnPause'); page.wait_for_timeout(40)
    ta = snap(page)['anim']['t']; page.wait_for_timeout(220); tb = snap(page)['anim']['t']
    s.ok('%s_pause_freezes_time' % tag, abs(ta - tb) < 1e-9, {'ta': ta, 'tb': tb})
    click(page, '#btnStep'); page.wait_for_timeout(40)
    tc = snap(page)['anim']['t']
    s.ok('%s_step_after_pause' % tag, abs(tc - tb - 1 / 30) < 1e-6, {'tb': tb, 'tc': tc})
    click(page, '#btnReset'); page.wait_for_timeout(60)
    st = snap(page)
    s.ok('%s_reset_clears_round' % tag, st['stage'] == 0 and not st['sealed'] and not st['revealed'] and st['budgetUsed'] == 0 and
         (not st['anim']) and len(st['pins']) == 0 and st['frame']['dual'] is False, st['stage'])
    # scene change clears old seal/trajectory/budget/future callbacks
    page.evaluate("window.__hw08.select('E10811-194'); window.__hw08.quickTo(4)")
    page.wait_for_timeout(50)
    before_sw = snap(page)
    page.locator('.pick[data-id="E10811-1"]').click()
    page.wait_for_timeout(80)
    st = snap(page)
    s.ok('%s_scene_change_clears' % tag, before_sw['sealed'] and st['stage'] == 0 and not st['sealed'] and not st['revealed'] and
         st['budgetUsed'] == 0 and len(st['pins']) == 0 and (not st['anim']) and st['sceneId'] == 'E10811-1', st)
    page.wait_for_timeout(500)
    s.ok('%s_scene_change_no_stale_callbacks' % tag, snap(page)['stage'] == 0 and not snap(page)['sealed'])

    # ---- view interactions
    page.evaluate("window.__hw08.select('E10811-194')"); page.wait_for_timeout(60)
    v0 = page.evaluate("window.__hw08.getView()")
    box = page.locator('#stageWrap').bounding_box()
    cx, cy = box['x'] + box['width'] * 0.5, box['y'] + box['height'] * 0.5
    page.mouse.move(cx, cy); page.mouse.down(); page.mouse.move(cx + 110, cy - 30, steps=6); page.mouse.up()
    page.wait_for_timeout(50)
    v1 = page.evaluate("window.__hw08.getView()")
    s.ok('%s_view_rotate_drag' % tag, abs(v1['yaw'] - v0['yaw']) > 0.2 and abs(v1['pitch'] - v0['pitch']) > 0.05, {'v0': v0, 'v1': v1})
    page.mouse.move(cx, cy); page.mouse.wheel(0, -500); page.wait_for_timeout(50)
    v2 = page.evaluate("window.__hw08.getView()")
    s.ok('%s_view_zoom_wheel' % tag, v2['dist'] < v1['dist'] - 0.15, {'v1': v1, 'v2': v2})
    click(page, '#btnViewReset'); page.wait_for_timeout(40)
    v3 = page.evaluate("window.__hw08.getView()")
    s.ok('%s_view_reset' % tag, abs(v3['yaw'] - 0.42) < 1e-6 and abs(v3['pitch'] - 0.40) < 1e-6 and abs(v3['dist'] - 2.38) < 1e-6, v3)
    click(page, '#btnViewTop'); page.wait_for_timeout(40)
    v4 = page.evaluate("window.__hw08.getView()")
    s.ok('%s_view_top' % tag, abs(v4['pitch'] - 1.22) < 1e-6 and abs(v4['yaw']) < 1e-6, v4)
    page.mouse.dblclick(cx, cy); page.wait_for_timeout(50)
    v5 = page.evaluate("window.__hw08.getView()")
    s.ok('%s_view_dblclick_reset' % tag, abs(v5['yaw'] - 0.42) < 1e-6 and abs(v5['pitch'] - 0.40) < 1e-6 and abs(v5['dist'] - 2.38) < 1e-6, v5)
    s.note(tag + '_view', {'after_drag': v1, 'after_zoom': v2, 'after_reset': v3})

    # ---- physics: fixed pair + 20 dev samples
    res_js = js_physics_batch(page, fixture, cases)
    compare_dev(s, fixture, expected, res_js)

    # ---- trajectory checks at 30/60/120 Hz (case 01: probe, regular, terminal)
    traj = page.evaluate(r"""() => {
      const out = {};
      const PH = window.__hw08.physics;
      const times = [0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0,1.1,1.2,1.3,1.4,1.5,1.6,1.7,1.8];
      for (const stage of [3,4,6]) {
        const ok = window.__hw08.gotoStageAnim(stage);
        if (!ok) { out[stage] = {ok:false}; continue; }
        const rows = {};
        let meta = null;
        for (const fps of [30,60,120]) {
          let tt = times.filter(t => t <= Math.max(0.75, Math.min(1.4, (stage===6?1.4:0.85))));
          // run max up to 1.0 s for probe/regular to include post-stop drift check
          if (stage !== 6) tt = times.filter(t => t <= 1.0); else tt = times.filter(t => t <= 1.8);
          const r = window.__hw08.simFrames(fps, tt);
          rows[fps] = r;
          meta = r;
        }
        // compare across fps at each requested time
        let maxCross = 0, maxAnalytic = 0, maxX = -1e9, minX = 1e9, driftAfterStop = 0;
        const n = rows[30].samples.length;
        for (let i = 0; i < n; i++) {
          const t = rows[30].samples[i].t;
          const xs = [rows[30].samples[i].x, rows[60].samples[i].x, rows[120].samples[i].x];
          // when the animation duration differs? t is same requested time; sampling clamps t to dur
          maxCross = Math.max(maxCross, Math.max(...xs) - Math.min(...xs));
          // analytic value at min(t, endT)
          const teff = Math.min(t, rows[30].endT);
          const xa = (() => {
            // reconstruct from the recorded shot via PH using current scene truth
            return null;
          })();
          for (const x of xs) { maxX = Math.max(maxX, x); minX = Math.min(minX, x); }
        }
        // drift after stop: positions for t >= tStop (or endT) must be constant
        const s0 = rows[60].samples;
        const tStop = Math.min(rows[60].shot.tStop, rows[60].endT, rows[60].dur);
        const late = s0.filter(s => s.t >= tStop - 1e-12);
        if (late.length > 1) { for (let i = 1; i < late.length; i++) driftAfterStop = Math.max(driftAfterStop, Math.abs(late[i].x - late[0].x)); }
        out[stage] = {ok:true, kind: rows[30].kind, shot: rows[30].shot, xAtHit: rows[30].xAtHit, endT: rows[30].endT, dur: rows[30].dur,
          maxCross, maxX, minX, driftAfterStop,
          samples: {30: rows[30].samples, 60: rows[60].samples, 120: rows[120].samples}};
      }
      return out;
    }""")
    s.ok('%s_traj_helpers_ok' % tag, all(traj[str(st)]['ok'] for st in (3, 4, 6)), list(traj.keys()))
    for stage, name, wall in ((3, 'probe', None), (4, 'regular', 0.55), (6, 'terminal', 0.90)):
        tr = traj[str(stage)]
        if not tr.get('ok'):
            s.ok('%s_traj_%s_ok' % (tag, name), False, tr); continue
        s.ok('%s_traj_%s_30_60_120_consistent' % (tag, name), tr['maxCross'] < 1e-9, 'max_cross=%.3e' % tr['maxCross'])
        s.ok('%s_traj_%s_no_drift_after_stop' % (tag, name), tr['driftAfterStop'] < 1e-9, 'drift=%.3e' % tr['driftAfterStop'])
        if wall is not None:
            s.ok('%s_traj_%s_no_wall_penetration' % (tag, name), tr['maxX'] <= wall + 1e-9, 'maxX=%.9f wall=%.3f' % (tr['maxX'], wall))
            s.ok('%s_traj_%s_bounces_off_wall' % (tag, name), tr['shot']['bounced'] and tr['xAtHit'] is not None and abs(tr['xAtHit'] - wall) < 1e-9,
                 {'xAtHit': tr['xAtHit'], 'wall': wall, 'tHit': tr['shot']['tHit']})
        else:
            s.ok('%s_traj_%s_never_past_stop' % (tag, name), tr['maxX'] <= tr['shot']['xStop'] + 1e-9, {'maxX': tr['maxX'], 'xStop': tr['shot']['xStop']})
        s.note('%s_traj_%s' % (tag, name), {'kind': tr['kind'], 'endT': tr['endT'], 'xStop': tr['shot']['xStop'], 'tHit': tr['shot']['tHit'],
                                            'maxCross': tr['maxCross'], 'drift': tr['driftAfterStop'], 'maxX': tr['maxX'], 'xAtHit': tr['xAtHit']})
    # analytic check from Python? compare JS sim sample at t=endT to PH.shot? Already same function; cross-Hz is the key.

    # ---- fixture mode via real clicks
    page.locator('.tab[data-mode="fixture"]').click(); page.wait_for_timeout(80)
    st = snap(page)
    s.ok('%s_fixture_enter' % tag, st['mode'] == 'fixture')
    s.ok('%s_fixture_banner_text' % tag, ('HW-06' in page.locator('#leftBody').inner_text()) and ('512' not in page.locator('#modeBadge').inner_text()))
    fx_res = {}
    for world, shot, keyf, keyr in (('F', 'free', 'free_reading_F', 'regular_reading_F'), ('B', 'free', 'free_reading_B', 'regular_reading_B'),
                                    ('F', 'regular', 'free_reading_F', 'regular_reading_F'), ('B', 'regular', 'free_reading_B', 'regular_reading_B')):
        page.locator('#fixW' + world).click(); page.wait_for_timeout(40)
        page.locator('#fix' + ('Free' if shot == 'free' else 'Reg')).click(); page.wait_for_timeout(40)
        st = snap(page)
        s.ok('%s_fixture_%s_%s_anim' % (tag, world, shot), st['fixture']['shot'] == shot and st['anim'] and not st['anim']['done'])
        page.evaluate("window.__hw08.finishAnim()"); page.wait_for_timeout(40)
        st = snap(page)
        r = st['fixture']['result']
        expv = fixture['FB'][keyf if shot == 'free' else keyr]
        okv = r is not None and abs(r['y'] - expv) <= 1e-3 and r['err'] <= 1e-3
        s.ok('%s_fixture_%s_%s_y_le_1e-3' % (tag, world, shot), okv, {'result': r, 'expected': expv})
        fx_res['%s_%s' % (world, shot)] = r['y'] if r else None
    s.ok('%s_fixture_free_F_eq_B' % tag, abs(fx_res['F_free'] - fx_res['B_free']) < 1e-6, fx_res)
    page.screenshot(path=str(shots_dir / ('%s_fixture.png' % tag)))

    # ---- manual teaching mode
    page.locator('.tab[data-mode="manual"]').click(); page.wait_for_timeout(80)
    st = snap(page)
    s.ok('%s_manual_enter' % tag, st['mode'] == 'manual' and ('不计入样本' in page.locator('#modeBadge').inner_text()))
    man = {}
    for cause in ('W', 'S', 'B', 'F'):
        for xi in (0, 3):
            page.locator('#manC' + cause).click(); page.wait_for_timeout(15)
            page.locator('#manX' + str(xi)).click(); page.wait_for_timeout(15)
            page.locator('#manFire').click(); page.wait_for_timeout(30)
            st = snap(page)
            s.ok('%s_manual_%s_%d_anim' % (tag, cause, xi), st['manual']['cause'] == cause and st['anim'] and not st['anim']['done'])
            page.evaluate("window.__hw08.finishAnim()"); page.wait_for_timeout(30)
            st = snap(page)
            r = st['manual']['result']
            pred = fixture['four']['probe_pred'][cause][xi]
            okv = r is not None and abs(r['y'] - pred) <= 1e-3 and r['err'] <= 1e-3
            s.ok('%s_manual_%s_%d_y_le_1e-3' % (tag, cause, xi), okv, {'result': r, 'pred': pred})
            man['%s_%d' % (cause, xi)] = r['y'] if r else None
    # x=0 W and F coincide; x=0 B differs
    s.ok('%s_manual_x0_W_F_equal' % tag, abs(man['W_0'] - man['F_0']) < 1e-6, {'W0': man['W_0'], 'F0': man['F_0']})
    s.ok('%s_manual_B_offsets' % tag, abs((man['B_0'] - man['W_0']) - (fixture['four']['probe_pred']['B'][0] - fixture['four']['probe_pred']['W'][0])) <= 1e-3, man)
    page.screenshot(path=str(shots_dir / ('%s_manual.png' % tag)))

    # back to episodes for remaining tests
    page.locator('.tab[data-mode="episodes"]').click(); page.wait_for_timeout(80)

    # ---- corrupted scene data handling
    for kind in ('nan', 'range', 'xstar', 'missing', 'kind'):
        r = page.evaluate("(k) => window.__hw08.loadCorrupt(k)", kind)
        page.wait_for_timeout(60)
        st = snap(page)
        banner = page.locator('#banner').inner_text()
        left = page.locator('#leftBody').inner_text()
        okc = (len(r['errors']) > 0 and st['error'] and len(st['error']) > 0 and ('场景数据无效' in banner or '无效' in banner) and
               ('场景数据无效' in left or '已停用' in left) and page.locator('#btnNext').is_disabled())
        s.ok('%s_corrupt_%s_handled' % (tag, kind), okc, {'errors': r['errors'], 'banner': banner[:80], 'error': st['error']})
    page.evaluate("window.__hw08.select('E10811-194')"); page.wait_for_timeout(80)
    s.ok('%s_recovers_after_corrupt' % tag, snap(page)['stage'] == 0 and snap(page)['error'] is None and not page.locator('#btnNext').is_disabled())

    # ---- real-time auto-play (no finishAnim) at least one stable scene + one probe case
    if do_full_clicks:
        for sid, timeout in (('E10811-1', 16000), ('E10811-194', 24000)):
            page.evaluate("(id) => window.__hw08.select(id)", sid)
            page.wait_for_timeout(80)
            t0 = time.time()
            page.locator('#btnAuto').click()
            try:
                page.wait_for_function("window.__hw08.snapshot().stage === 6 && window.__hw08.snapshot().stageDone && !window.__hw08.snapshot().auto", timeout=timeout)
                page.wait_for_timeout(150)
                st = snap(page)
                s.ok('%s_autoplay_%s' % (tag, sid), st['stage'] == 6 and st['stageDone'] and st['lastHit'] == bool(next(x for x in scenes if x['id'] == sid)['public']['hit']),
                     {'elapsed': round(time.time() - t0, 2), 'lastHit': st['lastHit']})
            except Exception as e:
                s.ok('%s_autoplay_%s' % (tag, sid), False, str(e)[:200])

    # ---- errors / requests
    ext = ext_requests(reqs)
    s.ok('%s_zero_external_requests' % tag, len(ext) == 0, ext[:5])
    s.ok('%s_zero_page_errors' % tag, len(errors) == 0, errors[:5])
    s.note(tag + '_env', {'browser': browser_name, 'version': browser.version, 'ua': info['ua'], 'webgl': info['gl'], 'ui': info['ui'],
                          'init_retries': init_retries,
                          'requests_total': len(reqs), 'requests_external': len(ext), 'errors': errors[:5]})
    page.screenshot(path=str(shots_dir / ('%s_final.png' % tag)))
    ctx.close()
    return {'tag': tag, 'version': browser.version, 'webgl': info['gl'], 'renderer': info['ui']['renderer'],
            'init_retries': init_retries,
            'requests_total': len(reqs), 'external_requests': len(ext), 'errors': errors[:5], 'layout': lay}


def webgl_off_suite(s, browser, url, shots_dir):
    errors, reqs = [], []
    init = """
      (() => {
        const orig = HTMLCanvasElement.prototype.getContext;
        HTMLCanvasElement.prototype.getContext = function(type, ...args) {
          if (type === 'webgl2' || type === 'webgl' || type === 'experimental-webgl') return null;
          return orig.call(this, type, ...args);
        };
      })();
    """
    ctx = browser.new_context(viewport={'width': 1366, 'height': 768}, offline=True, device_scale_factor=1)
    page = open_page(ctx, url, errors, reqs, init_script=init)
    st = snap(page)
    banner = page.locator('#banner').inner_text()
    s.ok('webgl_off_fallback_renderer', st['renderer'] == 'canvas2d', st['renderer'])
    s.ok('webgl_off_banner_explains', ('WebGL2 不可用' in banner or '降级' in banner), banner)
    page.evaluate("window.__hw08.select('E10811-194'); window.__hw08.quickTo(6)")
    page.wait_for_timeout(180)
    st = snap(page)
    s.ok('webgl_off_replay_works', st['stage'] == 6 and st['revealed'] and st['lastHit'] == True and st['renderer'] == 'canvas2d', {'stage': st['stage'], 'renderer': st['renderer']})
    page.screenshot(path=str(shots_dir / 'chrome_1366_webgl_off_reveal.png'))
    # dual fallback is still interactive: rotate works, scene switch works
    page.evaluate("window.__hw08.select('E10811-775'); window.__hw08.quickTo(6)")
    page.wait_for_timeout(120)
    page.screenshot(path=str(shots_dir / 'chrome_1366_webgl_off_paused.png'))
    s.ok('webgl_off_no_external', len(ext_requests(reqs)) == 0)
    s.ok('webgl_off_no_errors', len(errors) == 0, errors[:3])
    s.note('webgl_off', {'banner': banner, 'renderer': st['renderer'], 'errors': errors[:3]})
    ctx.close()


def context_loss_fallback_test(s, browser, url):
    """Runtime fallback: force switching from WebGL to Canvas2D without errors."""
    errors, reqs = [], []
    ctx = browser.new_context(viewport={'width': 1366, 'height': 768}, offline=True)
    page = open_page(ctx, url, errors, reqs)
    # start case 02 stage-3 probe animation paused at t=0, then force the Canvas2D fallback
    page.evaluate("window.__hw08.select('E10811-775'); window.__hw08.quickTo(2); window.__hw08.forceCanvasFallback(); window.__hw08.gotoStageAnim(3)")
    page.wait_for_timeout(150)
    st = snap(page)
    banner = page.locator('#banner').inner_text()
    s.ok('forced_canvas_fallback_works', st['renderer'] == 'canvas2d' and ('降级' in banner or 'WebGL' in banner) and st['stage'] == 3 and bool(st['anim']) and not st['anim']['done'], {'renderer': st['renderer'], 'banner': banner[:80], 'stage': st['stage']})
    f1 = page.evaluate("window.__hw08.ui().frames")
    t1 = snap(page)['anim']['t']
    page.evaluate("window.__hw08.pause(false)")
    page.wait_for_timeout(300)
    f2 = page.evaluate("window.__hw08.ui().frames")
    st = snap(page)
    s.ok('forced_canvas_fallback_keeps_rendering', f2 > f1 and st['anim']['t'] > t1, {'f1': f1, 'f2': f2, 't1': t1, 't2': st['anim']['t']})
    s.ok('forced_canvas_fallback_no_errors', len(errors) == 0, errors[:3])
    ctx.close()


def record_demo(s, browser, url, out_webm, tmpdir):
    """Real-time 30-45 s interaction video: frozen replay + fixture + manual (precomputed)."""
    t_start = time.time()
    vid_ctx = tmpdir / 'video'
    vid_ctx.mkdir(parents=True, exist_ok=True)
    errors, reqs = [], []
    ctx = browser.new_context(viewport={'width': 1366, 'height': 768}, offline=True, device_scale_factor=1,
                              record_video_dir=str(vid_ctx), record_video_size={'width': 1366, 'height': 768})
    page = open_page(ctx, url, errors, reqs)
    page.wait_for_timeout(900)
    # 1) case 01 auto play (real-time)
    page.locator('#btnAuto').click()
    page.wait_for_function("window.__hw08.snapshot().stage===6 && window.__hw08.snapshot().stageDone && !window.__hw08.snapshot().auto", timeout=25000)
    page.wait_for_timeout(1400)
    # rotate/zoom gently on the revealed world
    box = page.locator('#stageWrap').bounding_box()
    cx, cy = box['x'] + box['width'] * 0.5, box['y'] + box['height'] * 0.55
    page.mouse.move(cx, cy); page.mouse.down(); page.mouse.move(cx + 70, cy - 18, steps=12); page.mouse.up()
    page.mouse.move(cx, cy); page.mouse.wheel(0, -260); page.wait_for_timeout(700)
    page.locator('#btnViewReset').click(); page.wait_for_timeout(400)
    # 2) case 04 auto play (error case, real-time)
    page.locator('.pick[data-id="E10811-768"]').click(); page.wait_for_timeout(300)
    page.locator('#btnAuto').click()
    page.wait_for_function("window.__hw08.snapshot().stage===6 && window.__hw08.snapshot().stageDone && !window.__hw08.snapshot().auto", timeout=25000)
    page.wait_for_timeout(1300)
    # 3) fixture tab: world B, free then regular (real-time)
    page.locator('.tab[data-mode="fixture"]').click(); page.wait_for_timeout(350)
    page.locator('#fixWB').click(); page.wait_for_timeout(250)
    page.locator('#fixFree').click()
    page.wait_for_function("window.__hw08.snapshot().anim && window.__hw08.snapshot().anim.done", timeout=6000)
    page.wait_for_timeout(800)
    page.locator('#fixReg').click()
    page.wait_for_function("window.__hw08.snapshot().anim && window.__hw08.snapshot().anim.done", timeout=6000)
    page.wait_for_timeout(900)
    # 4) manual tab: cause S, x=0.4125, fire (real-time)
    page.locator('.tab[data-mode="manual"]').click(); page.wait_for_timeout(350)
    page.locator('#manCS').click(); page.wait_for_timeout(200)
    page.locator('#manX3').click(); page.wait_for_timeout(200)
    page.locator('#manFire').click()
    page.wait_for_function("window.__hw08.snapshot().anim && window.__hw08.snapshot().anim.done", timeout=6000)
    page.wait_for_timeout(1200)
    # 5) back to episodes, case 02 auto play (alarm pause, real-time) if time budget allows
    elapsed = time.time() - t_start
    if elapsed < 26:
        page.locator('.tab[data-mode="episodes"]').click(); page.wait_for_timeout(400)
        page.locator('.pick[data-id="E10811-775"]').click(); page.wait_for_timeout(300)
        page.locator('#btnAuto').click()
        try:
            page.wait_for_function("window.__hw08.snapshot().stage===6 && window.__hw08.snapshot().stageDone && !window.__hw08.snapshot().auto", timeout=22000)
            page.wait_for_timeout(1300)
        except Exception:
            pass
    # pad to at least 30.5 s with a slow orbit
    while time.time() - t_start < 30.5:
        page.mouse.move(cx, cy); page.mouse.down(); page.mouse.move(cx - 18, cy + 4, steps=4); page.mouse.up()
        page.wait_for_timeout(600)
    elapsed = time.time() - t_start
    ctx.close()
    vids = sorted(vid_ctx.glob('*.webm'), key=lambda p: p.stat().st_size, reverse=True)
    ok = False
    if vids:
        shutil.move(str(vids[0]), str(out_webm)); ok = True
    s.ok('video_recorded', ok and 28 <= elapsed <= 50, {'elapsed': round(elapsed, 1), 'file': rel(out_webm) if ok else None})
    s.ok('video_no_errors', len(errors) == 0, errors[:3])
    s.note('video', {'elapsed_s': round(elapsed, 1), 'bytes': out_webm.stat().st_size if ok else 0,
                     'file': rel(out_webm) if ok else '未录制',
                     'label': '冻结策略回放（预计算分支）+ 教学夹具 + 手动试探（闭合形式物理）；非实时推断；WebM（容器编码 VP8，未转码）',
                     'resolution': '1366x768', 'errors': errors[:3]})
    return round(elapsed, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--no-video', action='store_true')
    args = ap.parse_args()
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    shots_dir = OUT
    s = Suite()
    report = {'task': 'HW08-04 offline UI acceptance', 'time_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
              'cwd': '.', 'python': sys.version.split()[0], 'numpy': np.__version__, 'html': rel(HTML), 'preview': rel(PREVIEW)}
    if not HTML.is_file():
        print('missing HTML: run build.py first', file=sys.stderr)
        raise SystemExit(2)
    html_text = HTML.read_text('utf8')
    report['html_sha256'] = sha256_file(HTML)
    report['html_bytes'] = len(html_text.encode('utf8'))
    # static checks
    ext_hits = EXT_PAT.findall(html_text)
    priv_hits = PRIVATE_PAT.findall(html_text)
    s.ok('static_zero_external_urls', len(ext_hits) == 0, len(ext_hits))
    s.ok('static_zero_private_paths', len(priv_hits) == 0, len(priv_hits))
    s.ok('static_no_placeholders', all(p not in html_text for p in PLACEHOLDERS))
    s.ok('static_no_network_apis', all(x not in html_text for x in ('fetch(', 'XMLHttpRequest', 'import(', 'WebSocket')))
    s.ok('static_has_frozen_replay_label', '冻结策略回放' in html_text and '手动试探 · 教学演示，不计入样本' in html_text and '事后反事实' in html_text)
    s.ok('static_has_no_webgl_fallback_text', 'WebGL2 不可用' in html_text and '降级为双轴二维回放' in html_text)
    s.ok('static_preview_exists', PREVIEW.is_file() and PREVIEW.stat().st_size > 20000, PREVIEW.stat().st_size if PREVIEW.is_file() else 0)
    doc = json.loads((VIEW / 'scenes.json').read_text('utf8'))
    scenes = doc['scenes']
    report['static'] = {'html_bytes': report['html_bytes'], 'external_url_hits': len(ext_hits), 'private_path_hits': len(priv_hits),
                        'scenes': len(scenes), 'preview_bytes': PREVIEW.stat().st_size if PREVIEW.is_file() else 0}
    # expectations
    fixture, cases, expected = fixture_and_dev_expectations()
    s.ok('dev20_seed_count_20_distinct', len(set(c['seed'] for c in cases)) == 20, sorted(set(c['seed'] for c in cases)))
    report['physics_expect'] = {'fixture': fixture['FB'], 'dev20': {'n': len(expected), 'seeds': [c['seed'] for c in cases]}}

    from playwright.sync_api import sync_playwright
    import importlib.metadata as md
    report['playwright'] = md.version('playwright')
    url = HTML.resolve().as_uri()
    matrix = []
    with sync_playwright() as pw:
        launch_args = ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist']
        br_chrome = pw.chromium.launch(channel='chrome', headless=True, args=launch_args)
        br_edge = pw.chromium.launch(channel='msedge', headless=True, args=launch_args)
        try:
            # Chrome 1366 full
            matrix.append(full_browser_suite(s, 'chrome', br_chrome, url, {'width': 1366, 'height': 768}, scenes, fixture, cases, expected, shots_dir, True, True))
            # Chrome 1920 full clicks + branch + screenshots
            matrix.append(full_browser_suite(s, 'chrome', br_chrome, url, {'width': 1920, 'height': 1080}, scenes, fixture, cases, expected, shots_dir, True, True))
            # Edge 1366 full clicks + 1920 subset (no click-flow duplication but layout, physics, fixture, manual)
            matrix.append(full_browser_suite(s, 'edge', br_edge, url, {'width': 1366, 'height': 768}, scenes, fixture, cases, expected, shots_dir, True, True))
            matrix.append(full_browser_suite(s, 'edge', br_edge, url, {'width': 1920, 'height': 1080}, scenes, fixture, cases, expected, shots_dir, False, False))
            # WebGL off + runtime fallback on Chrome
            webgl_off_suite(s, br_chrome, url, shots_dir)
            context_loss_fallback_test(s, br_chrome, url)
            # video recording (real-time interaction)
            if not args.no_video:
                out_webm = OUT / 'demo_frozen_replay_35s.webm'
                if out_webm.exists():
                    out_webm.unlink()
                el = record_demo(s, br_chrome, url, out_webm, OUT / '_video_tmp')
                report['video'] = s.details.get('video', {})
                shutil.rmtree(OUT / '_video_tmp', ignore_errors=True)
        finally:
            br_chrome.close(); br_edge.close()

    report['matrix'] = [{k: v for k, v in m.items() if k != 'layout'} | {'layout': {'wrap': [round(m['layout']['wrap']['w']), round(m['layout']['wrap']['h'])],
                                                                                 'doc': [m['layout']['docW'], m['layout']['docH']]}} for m in matrix]
    report['checks_total'] = len(s.checks)
    report['checks_passed'] = sum(1 for v in s.checks.values() if v)
    report['checks_failed'] = [k for k, v in s.checks.items() if not v]
    report['failures'] = s.failures
    report['selected_details'] = {k: v for k, v in s.details.items() if k in (
        'fixed_pair', 'dev20', 'webgl_off', 'video', 'forced_canvas_fallback_works') or k.endswith('_view') or '_traj_' in k or k.endswith('_layout')}
    report['elapsed_s'] = round(time.time() - t0, 1)
    report['verdict'] = 'PASS' if not s.failures else 'FAIL'
    (OUT / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=1) + '\n', encoding='utf8')
    # summary.md
    lines = []
    lines.append('# HW-08 三维交互离线验收报告（自动生成）')
    lines.append('')
    lines.append('- 时间（UTC）：%s' % report['time_utc'])
    lines.append('- 结论：**%s**（%d / %d 项检查通过，耗时 %.1f s）' % (report['verdict'], report['checks_passed'], report['checks_total'], report['elapsed_s']))
    lines.append('- 页面：`%s`（%d bytes，SHA-256 `%s`）' % (report['html'], report['html_bytes'], report['html_sha256']))
    lines.append('- 预览图：`%s`；录屏：`%s`（%s s，WebM，预计算回放+教学演示，非实时推断）' % (
        report['preview'], report.get('video', {}).get('file', '未录制'), report.get('video', {}).get('elapsed_s', '—')))
    lines.append('- 环境：Python %s，NumPy %s，Playwright %s' % (report['python'], report['numpy'], report['playwright']))
    lines.append('')
    lines.append('## 浏览器矩阵')
    lines.append('')
    lines.append('| 浏览器 | 版本 | 视口 | WebGL2 渲染器 | 引擎 | 请求数（外部） | 错误数 |')
    lines.append('|---|---|---|---|---|---|---|')
    for m in matrix:
        gl = m['webgl']['renderer'] if m['webgl'] else '无'
        lines.append('| %s | %s | %s | %s | %s | %d (%d) | %d |' % (m['tag'].split('_')[0], m['version'], m['tag'].split('_')[1], gl,
                                                                       m['renderer'], m['requests_total'], m['external_requests'], len(m['errors'])))
    lines.append('')
    lines.append('## 关键实测')
    lines.append('')
    d = report['selected_details']
    fp = d.get('fixed_pair', {})
    lines.append('- 固定配对：JS 自由读数 F=%.6f、B=%.6f；常规读数 F=%.6f、B=%.6f；最大误差 %.2e m（门槛 1e-3）。' % (
        fp.get('freeF', float('nan')), fp.get('freeB', float('nan')), fp.get('regF', float('nan')), fp.get('regB', float('nan')), fp.get('max_err', float('nan'))))
    dv = d.get('dev20', {})
    lines.append('- 20 个不同种子开发样本：位置最大误差 %.2e m，读数最大误差 %.2e m，决策不一致 %d 个，终局不一致 %d 个（均 ≤1e-3 门槛）。' % (
        dv.get('max_pos_err', float('nan')), dv.get('max_read_err', float('nan')), len(dv.get('decision_mismatch', [])), len(dv.get('terminal_mismatch', []))))
    lines.append('- 静止漂移 / 30-60-120 Hz 一致性 / 撞墙无穿透：见 report.json 的 `selected_details`。')
    lines.append('- WebGL 关闭：渲染引擎 `canvas2d`，降级说明见 `%s`。' % 'chrome_1366_webgl_off_reveal.png')
    lines.append('')
    lines.append('## 失败项')
    lines.append('')
    if s.failures:
        for f in s.failures:
            lines.append('- `%s`：%s' % (f['check'], f['detail']))
    else:
        lines.append('- 无。')
    lines.append('')
    lines.append('## 产物')
    lines.append('')
    lines.append('- 截图：`chrome_1366x768_*` / `chrome_1920x1080_*` / `edge_1366x768_*` / `edge_1920x1080_*`、`chrome_1366_webgl_off_*.png`')
    if report.get('video', {}).get('file'):
        lines.append('- 录屏：`%s`（%s s，%s bytes，1366x768）' % (report['video']['file'], report['video'].get('elapsed_s'), report['video'].get('bytes')))
    lines.append('- 完整检查明细：`report.json`（%d 项检查）' % report['checks_total'])
    (OUT / 'summary.md').write_text('\n'.join(lines) + '\n', encoding='utf8')
    print('UI CHECK %s: %d/%d checks passed, %.1f s' % (report['verdict'], report['checks_passed'], report['checks_total'], report['elapsed_s']))
    if s.failures:
        for f in s.failures[:30]:
            print('  FAIL %s :: %s' % (f['check'], f['detail'][:220]))
        raise SystemExit(1)


if __name__ == '__main__':
    main()
