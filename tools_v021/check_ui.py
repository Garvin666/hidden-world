"""Offline Playwright acceptance checker for demo_v021/index.html (v0.2.1).

Static scan + real Chromium (offline, file://) checks of all three acts:
  - zero external URLs / private paths / leftover template placeholders
  - Act 1: frozen-weight neural prediction locks, twin toggle changes prediction
  - Act 2: single probe per seal, changing probe category invalidates & forces restart
  - Act 3 mechanism: paired presets F (mu=0.35) and B (camera shift b=0.55*(0.25/0.35-1))
      * identical sealed prediction 0.550 +/- 0.099 m and identical first free observation (diff < 1e-9)
      * displayed values match analytic values within 0.001 m
      * F -> revised (pass), B -> unresolved_abstain (reject friction attribution, abstain)
      * mu=0.30 / no noise -> 0.458333 m within interval, missed detection kept
      * invalidation after parameter change, single-budget double click, reset sync, same-seed replay
      * normal world, six formal replay cases, tab switching, narrow viewport
  - Records network requests (must all be file://) and console/page errors (must be 0).

Usage (from the project root):
  python -B -X utf8 tools_v021/check_ui.py --html demo_v021/index.html --offline
Exit code 0 only if every check passes; writes ui_check.json + screenshots to --out-dir.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRIVATE_PAT = re.compile(r'(?:C:\\Users\\|D:\\Github\\|E:\\WBHomes|E:\\ChatGPT|C:/Users/|D:/Github/|E:/WBHomes|E:/ChatGPT)')
EXT_URL_PAT = re.compile(r'https?://')
PLACEHOLDERS = ('__NN_WEIGHTS__', '__HW03_DATA__', '__HW05R_METRICS__', '__HW05R_REPLAY__',
                '__HW06_METRICS__', '__HW06_REPLAY__', '__AUDIT_DATA__')
TARGET_CASES = ('512', '515', '519', '640', '143', '190')
YFREE_F = 0.39285714285714296
YFREE_B = 0.3928571428571429
YREG_F = 0.11235534076015741
YREG_B = -0.31279538007863683
VBOUND = 0.22241867110587177
YFREE_MU030 = 0.4583333333333334


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--html', default='demo_v021/index.html')
    ap.add_argument('--offline', action='store_true', default=True)
    ap.add_argument('--out-dir', default='results/v021_01/ui_check')
    args = ap.parse_args()

    html_path = Path(args.html)
    if not html_path.is_absolute():
        html_path = Path.cwd() / html_path
    if not html_path.is_file():
        raise FileNotFoundError('missing html: %s' % html_path)
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = Path.cwd() / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    text = html_path.read_text(encoding='utf8')
    checks = {}
    details = {}

    # ---------- static checks ----------
    ext_hits = EXT_URL_PAT.findall(text)
    priv_hits = PRIVATE_PAT.findall(text)
    checks['zero_external_urls'] = (len(ext_hits) == 0)
    checks['zero_private_paths'] = (len(priv_hits) == 0)
    checks['no_leftover_placeholders'] = all(p not in text for p in PLACEHOLDERS)
    checks['labels_mechanism_vs_replay'] = all(s in text for s in ('机制演示', '正式记录回放', '未接入神经网络'))
    checks['has_paired_preset_labels'] = ('配对 F：摩擦 μ=0.35' in text and '配对 B：相机平移' in text)
    details['static'] = {
        'html': str(html_path.name), 'html_bytes': len(text.encode('utf8')),
        'external_url_hits': len(ext_hits), 'private_path_hits': len(priv_hits),
    }

    from playwright.sync_api import sync_playwright
    import importlib.metadata as md

    info = {'python': sys.version.split()[0], 'playwright': md.version('playwright')}
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        info['chromium'] = browser.version
        ctx = browser.new_context(offline=True, viewport={'width': 1360, 'height': 920})
        page = ctx.new_page()
        console_errors = []
        page_errors = []
        requests = []
        page.on('pageerror', lambda e: page_errors.append(str(e)))
        page.on('console', lambda m: console_errors.append(m.text) if m.type == 'error' else None)
        page.on('request', lambda r: requests.append(r.url))
        page.goto(html_path.resolve().as_uri(), wait_until='load')

        def st():
            return page.evaluate('window.__a3State()')

        def setup_run(grp, mu=None, bias=None, seed=None, noise=None, goal=None):
            page.click('#a3-preset-c')
            page.select_option('#a3-group', grp)
            if mu is not None:
                page.fill('#a3-mu', str(mu)); page.dispatch_event('#a3-mu', 'input')
            if bias is not None:
                page.fill('#a3-bias', str(bias)); page.dispatch_event('#a3-bias', 'input')
            if seed is not None:
                page.fill('#a3-seed', str(seed)); page.dispatch_event('#a3-seed', 'input')
            if noise is not None:
                page.select_option('#a3-noise', '1' if noise else '0')
            if goal is not None:
                page.fill('#a3-goal', str(goal)); page.dispatch_event('#a3-goal', 'input')

        # ---------- Act 1 ----------
        page.click('#a1-lock')
        a1_msg_locked = page.text_content('#a1-msg')
        page.click('#a1-go')
        page.wait_for_timeout(1700)
        a1_msg_after = page.text_content('#a1-msg')
        page.click('#a1-twin')
        a1_msg_twin = page.text_content('#a1-msg')
        checks['act1_locks_neural_prediction'] = ('公共停距' in a1_msg_locked and 'N·s' in a1_msg_locked)
        checks['act1_twin_changes_prediction'] = (a1_msg_locked != a1_msg_twin and '公共停距' in a1_msg_twin)
        checks['act1_reveal_runs'] = ('命中' in a1_msg_after or '未命中' in a1_msg_after)
        details['act1'] = {
            'neural_inputs_from_locked_message': a1_msg_locked,
            'after_reveal': a1_msg_after,
            'after_twin': a1_msg_twin,
            'path': 'frozen HW-02 NumPy MLP weights (results/nn01/*.npz) embedded',
        }
        page.screenshot(path=str(out_dir / 'act1.png'), full_page=False)

        # ---------- Act 2 ----------
        page.click('.tab[data-act="2"]')
        page.click('#a2-lock')
        a2_locked = page.text_content('#a2-msg')
        page.click('#a2-probe-btn')
        a2_probe1 = page.text_content('#a2-msg')
        probe_disabled_after = page.is_disabled('#a2-probe-btn')
        page.evaluate("document.getElementById('a2-probe-btn').click()")  # must be a no-op (already exhausted)
        a2_probe_again = page.text_content('#a2-msg')
        checks['act2_probe_runs_once'] = ('retest' in a2_probe1 and '无法分辨' in a2_probe1
                                          and probe_disabled_after and a2_probe1 == a2_probe_again)
        page.select_option('#a2-probe', 'move_low')
        a2_invalidated = page.text_content('#a2-msg')
        a2_probe_disabled_after_change = page.is_disabled('#a2-probe-btn')
        a2_comp_empty = (page.inner_html('#a2-comp-wrap').strip() == '')
        checks['act2_probe_change_forces_restart'] = ('作废' in a2_invalidated and a2_probe_disabled_after_change
                                                      and a2_comp_empty)
        page.click('#a2-lock')
        page.click('#a2-probe-btn')
        a2_probe2 = page.text_content('#a2-msg')
        checks['act2_new_control_runs_after_relock'] = ('move_low' in a2_probe2 and '打破' in a2_probe2)
        page.click('#a2-reset')
        checks['act2_reset_restores'] = (page.is_disabled('#a2-probe-btn') and page.input_value('#a2-probe') == 'retest')
        details['act2'] = {
            'locked': a2_locked, 'probe_retest': a2_probe1, 'after_change': a2_invalidated,
            'probe_move_low_after_relock': a2_probe2,
        }
        page.screenshot(path=str(out_dir / 'act2.png'), full_page=False)

        # ---------- Act 3: tab + paired presets ----------
        page.click('.tab[data-act="3"]')
        checks['act3_subtabs_visible'] = (page.is_visible('#a3-sub-demo') and page.is_visible('#a3-sub-replay'))
        page.click('#a3-preset-f')
        f_params = page.evaluate("""() => ({
            mu_o: document.getElementById('a3-mu-o').textContent,
            bias_wrap_visible: document.getElementById('a3-bias-wrap').style.display !== 'none',
            preset_info: document.getElementById('a3-preset-info').textContent })""")
        page.click('#a3-seal')
        f_sealed_msg = page.text_content('#a3-msg')
        f_sealed_state = st()
        page.screenshot(path=str(out_dir / 'pairF_sealed.png'), full_page=True)
        page.click('#a3-reveal')
        f_reveal_state = st()
        f_reveal_msg = page.text_content('#a3-msg')
        f_before_next = page.is_enabled('#a3-next')
        page.click('#a3-next')
        f_done_state = st()
        f_done_msg = page.text_content('#a3-msg')
        f_truth_txt = page.text_content('#a3-truth')
        f_detail_txt = page.text_content('#a3-detail')
        page.screenshot(path=str(out_dir / 'pairF_done.png'), full_page=True)

        page.click('#a3-preset-b')
        b_preset_ui = page.evaluate("""() => ({
            bias_o: document.getElementById('a3-bias-o').textContent,
            mu_wrap_visible: document.getElementById('a3-mu-wrap').style.display !== 'none',
            state_is_null: window.__a3State() === null,
            detail_cleared: document.getElementById('a3-detail').textContent === '',
            truth_cleared: document.getElementById('a3-truth').textContent === '',
            reveal_disabled: document.getElementById('a3-reveal').disabled })""")
        page.click('#a3-seal')
        b_sealed_msg = page.text_content('#a3-msg')
        page.click('#a3-reveal')
        b_reveal_state = st()
        b_reveal_msg = page.text_content('#a3-msg')
        page.click('#a3-next')
        b_done_state = st()
        b_done_msg = page.text_content('#a3-msg')
        b_truth_txt = page.text_content('#a3-truth')
        page.screenshot(path=str(out_dir / 'pairB_done.png'), full_page=True)

        checks['paired_sealed_prediction_identical'] = (
            '0.550 m ± 0.099 m（区间 [0.451, 0.649] m）' in f_sealed_msg
            and '0.550 m ± 0.099 m（区间 [0.451, 0.649] m）' in b_sealed_msg)
        f_yfree = f_reveal_state['yFree']
        b_yfree = b_reveal_state['yFree']
        checks['paired_free_readings_identical_internal'] = (abs(f_yfree - b_yfree) < 1e-9)
        checks['paired_free_readings_analytic'] = (abs(f_yfree - YFREE_F) < 1e-9 and abs(b_yfree - YFREE_B) < 1e-9)
        f_disp_free = float(re.search(r'([0-9.]+) m', f_reveal_msg).group(1))
        b_disp_free = float(re.search(r'([0-9.]+) m', b_reveal_msg).group(1))
        f_disp_reg = float(re.search(r'常规读数 (-?[0-9.]+) m', f_done_msg).group(1))
        b_disp_reg = float(re.search(r'常规读数 (-?[0-9.]+) m', b_done_msg).group(1))
        checks['paired_display_error_le_1mm'] = (
            abs(f_disp_free - YFREE_F) <= 0.001 and abs(b_disp_free - YFREE_B) <= 0.001
            and abs(f_disp_reg - YREG_F) <= 0.001 and abs(b_disp_reg - YREG_B) <= 0.001)
        checks['pairF_verify_passes'] = (f_done_state['decision']['status'] == 'revised'
                                         and abs(f_done_state['yReg'] - YREG_F) < 1e-9
                                         and abs(f_done_state['decision']['verifyBound'] - VBOUND) < 1e-6
                                         and '独立复验通过' in f_done_msg
                                         and 'task_mu=0.24 保持不变' in f_done_msg)
        checks['pairB_verify_rejects_attribution'] = (
            b_done_state['decision']['status'] == 'unresolved_abstain'
            and b_done_state['decision'].get('reason') == 'verify_failed'
            and abs(b_done_state['yReg'] - YREG_B) < 1e-9
            and abs(b_done_state['decision']['verifyResid'] - 0.42515072083879424) < 1e-6
            and b_done_state['scores']['active']['abstain'] is True
            and '拒答' in b_done_msg and '拒答' in f_done_msg + b_done_msg
            and '并未唯一识别' in b_done_msg)
        checks['truth_only_after_decision'] = ('真值揭晓' in f_truth_txt and '真值揭晓' in b_truth_txt
                                               and '真值揭晓' not in f_sealed_msg
                                               and '真值揭晓' not in f_reveal_msg)
        checks['unused_fields_hidden'] = (not f_params['bias_wrap_visible']
                                          and 'μ_ref' in f_truth_txt and '相机 a / s' not in f_truth_txt
                                          and not b_preset_ui['mu_wrap_visible']
                                          and '相机 a / s' in b_truth_txt and 'μ_ref' in b_truth_txt)
        checks['bias_exact_not_slider_rounded'] = ('-0.157143' in b_preset_ui['bias_o']
                                                   and abs(b_done_state['params']['bias'] - (-0.15714285714285714)) < 1e-15
                                                   and abs(b_done_state['truth']['a'] - (-0.15714285714285714)) < 1e-15)
        checks['preset_switch_invalidates_clears'] = all(v for k, v in b_preset_ui.items()
                                                         if k != 'bias_o' and k != 'mu_wrap_visible')
        checks['b_seal_has_no_previous_state'] = (b_sealed_msg.startswith('第 2 轮已封存') and b_reveal_state['id'] == 2)
        details['act3_mechanism'] = {
            'pairF': {'sealed_msg': f_sealed_msg, 'yFree': f_yfree, 'yReg': f_done_state['yReg'],
                      'anchor': f_reveal_state['anchor'], 'decision': f_done_state['decision'],
                      'scores': f_done_state['scores'], 'truth': f_done_state['truth'],
                      'display_free': f_reveal_msg[:200], 'display_done': f_done_msg,
                      'display_free_m': f_disp_free, 'display_reg_m': f_disp_reg},
            'pairB': {'sealed_msg': b_sealed_msg, 'yFree': b_yfree, 'yReg': b_done_state['yReg'],
                      'anchor': b_reveal_state['anchor'], 'decision': b_done_state['decision'],
                      'scores': b_done_state['scores'], 'truth': b_done_state['truth'],
                      'display_done': b_done_msg, 'display_free_m': b_disp_free, 'display_reg_m': b_disp_reg},
            'f_done_before_next_enabled': f_before_next,
        }

        # ---------- invalidation on parameter change ----------
        page.click('#a3-reset')
        page.click('#a3-seal')
        page.evaluate("""() => { const el = document.getElementById('a3-mu'); el.value = '0.33'; el.dispatchEvent(new Event('input', {bubbles:true})); }""")
        inv = page.evaluate("""() => ({state: window.__a3State(), reveal: document.getElementById('a3-reveal').disabled,
            next: document.getElementById('a3-next').disabled, detail: document.getElementById('a3-detail').textContent,
            truth: document.getElementById('a3-truth').textContent, msg: document.getElementById('a3-msg').textContent})""")
        checks['param_change_after_seal_invalidates'] = (inv['state'] is None and inv['reveal'] and inv['next']
                                                         and inv['detail'] == '' and inv['truth'] == ''
                                                         and '作废' in inv['msg'])
        # reset button state after invalidation
        page.click('#a3-reset')
        rst = page.evaluate("""() => ({
            state: window.__a3State(), reveal: document.getElementById('a3-reveal').disabled,
            next: document.getElementById('a3-next').disabled, detail: document.getElementById('a3-detail').textContent,
            truth: document.getElementById('a3-truth').textContent, stage: document.getElementById('a3-stage').textContent,
            msg: document.getElementById('a3-msg').textContent, mu_o: document.getElementById('a3-mu-o').textContent,
            goal_o: document.getElementById('a3-goal-o').textContent, seed: document.getElementById('a3-seed').value,
            noise: document.getElementById('a3-noise').value, group: document.getElementById('a3-group').value,
            demo_visible: document.getElementById('a3-panel-demo').style.display !== 'none',
            replay_hidden: document.getElementById('a3-panel-replay').style.display === 'none',
            f_active: document.getElementById('a3-preset-f').classList.contains('cta') })""")
        checks['reset_syncs_labels_canvas_hints_buttons'] = (
            rst['state'] is None and rst['reveal'] and rst['next'] and rst['detail'] == '' and rst['truth'] == ''
            and rst['stage'] == '01 / SETUP' and '配对 F' in rst['msg'] and rst['mu_o'] == '0.350'
            and rst['goal_o'] == '0.460' and rst['seed'] == '1' and rst['noise'] == '0'
            and rst['group'] == 'ref_friction' and rst['demo_visible'] and rst['replay_hidden'] and rst['f_active'])
        details['invalidation'] = inv
        details['reset'] = rst

        # ---------- rapid double click spends one probe only ----------
        page.click('#a3-seal')
        page.evaluate("""() => { const b = document.getElementById('a3-reveal'); b.click(); b.click(); b.click(); }""")
        dbl = st()
        dbl_ui = page.evaluate("""() => ({reveal_disabled: document.getElementById('a3-reveal').disabled,
            next_enabled: !document.getElementById('a3-next').disabled })""")
        checks['double_click_single_budget'] = (dbl is not None and dbl['phase'] == 'free'
                                                and dbl['budgetUsed'] is True and dbl_ui['reveal_disabled']
                                                and dbl_ui['next_enabled'] and abs(dbl['yFree'] - YFREE_F) < 1e-9)
        page.click('#a3-next')
        page.click('#a3-seal')
        reseal = st()
        checks['reseal_only_starts_next_round'] = (reseal['phase'] == 'sealed' and reseal['budgetUsed'] is False
                                                   and reseal['id'] == dbl['id'] + 1)
        page.click('#a3-reveal')
        checks['reseal_reallows_one_probe'] = (st()['phase'] == 'free')

        # ---------- same-seed replay (noisy custom world) ----------
        def noisy_run():
            page.click('#a3-reset')
            setup_run('ref_friction', mu=0.35, seed=4242, noise=True)
            page.click('#a3-seal'); page.click('#a3-reveal'); a = st()
            page.click('#a3-next'); b = st()
            return a, b

        a1, b1 = noisy_run()
        a2, b2 = noisy_run()
        checks['same_seed_replays_identically'] = (a1['yFree'] == a2['yFree'] and b1['yReg'] == b2['yReg']
                                                   and a1['yFree'] != YFREE_F)
        details['same_seed'] = {'yFree': a1['yFree'], 'yReg': b1['yReg']}

        # ---------- mu=0.30, no noise -> within interval, missed detection kept ----------
        page.click('#a3-reset')
        setup_run('ref_friction', mu=0.30, seed=1, noise=False)
        page.click('#a3-seal'); page.click('#a3-reveal')
        m30_free = st()
        m30_msg = page.text_content('#a3-msg')
        page.click('#a3-next')
        m30_done = st()
        checks['mu030_within_interval_missed_detection'] = (
            abs(m30_free['yFree'] - YFREE_MU030) < 1e-9
            and m30_free['anchor']['kind'] == 'within'
            and m30_done['decision']['status'] == 'within_old'
            and '未触发假设外' in m30_msg and '保留漏检' in page.text_content('#a3-msg')
            and '0.458333' in m30_msg)
        details['mu030'] = {'yFree': m30_free['yFree'], 'anchor': m30_free['anchor'],
                            'decision': m30_done['decision'], 'msg': m30_msg[:220]}

        # ---------- normal world ----------
        page.click('#a3-reset')
        setup_run('normal', seed=1, noise=False)
        page.click('#a3-seal'); page.click('#a3-reveal')
        n_rev = st()
        page.click('#a3-next')
        n_done = st()
        checks['normal_world_within_no_trigger'] = (
            n_rev['anchor']['kind'] == 'within' and n_done['decision']['status'] == 'within_old'
            and n_done['truth']['group'] == 'normal'
            and abs(n_rev['yFree'] - 0.55) < 1e-9)
        details['normal'] = {'yFree': n_rev['yFree'], 'yReg': n_done['yReg'],
                             'decision': n_done['decision'], 'scores': n_done['scores']}

        # ---------- replay sub-panel: six cases ----------
        page.click('#a3-sub-replay')
        rp_vis = page.is_visible('#a3-panel-replay') and not page.is_visible('#a3-panel-demo')
        case_info = {}
        case_ok = True
        for key in TARGET_CASES:
            page.click('.a3-rp-btn[data-case="%s"]' % key)
            inf = page.text_content('#a3-rp-info')
            rows = page.locator('#a3-rp-table tbody tr').count()
            case_info[key] = {'info': inf[:260], 'rows': rows}
            if ('#' + key) not in inf or rows != 68:
                case_ok = False
        checks['replay_visible'] = rp_vis
        checks['replay_six_cases_68_rows'] = case_ok
        checks['replay_case_190_and_640_text'] = (
            '25/68' in case_info['190']['info'] and '68/68' in case_info['190']['info']
            and '拒答' in case_info['640']['info'] and '误写' in case_info['143']['info']
            and '漏检' in case_info['515']['info'])
        page.select_option('#a3-rp-method', 'old_bma')
        old_info = page.text_content('#a3-rp-info')
        old_rows = page.locator('#a3-rp-table tbody tr').count()
        checks['replay_method_toggle'] = ('old_bma' in old_info and old_rows == 68)
        page.click('.a3-rp-btn[data-case="640"]')
        page.screenshot(path=str(out_dir / 'replay_640.png'), full_page=True)
        details['replay'] = {'cases': case_info, 'old_bma_info': old_info[:260],
                             'formal_table_rows': page.locator('#a3-table-wrap tbody tr').count()}
        checks['formal_results_table_5_methods'] = (page.locator('#a3-table-wrap tbody tr').count() == 5)

        # ---------- tab switching ----------
        page.click('.tab[data-act="1"]'); v1 = page.is_visible('#act1')
        page.click('.tab[data-act="2"]'); v2 = page.is_visible('#act2')
        page.click('.tab[data-act="3"]'); v3 = page.is_visible('#act3')
        checks['tab_switching'] = (v1 and v2 and v3)

        # ---------- narrow screen ----------
        page.set_viewport_size({'width': 390, 'height': 844})
        page.click('#a3-sub-demo')
        page.wait_for_timeout(150)
        narrow = page.evaluate("""() => ({inner: window.innerWidth, scroll: document.documentElement.scrollWidth,
            body: document.body.scrollWidth})""")
        checks['narrow_screen_no_horizontal_overflow'] = (narrow['scroll'] <= narrow['inner'] + 2)
        page.screenshot(path=str(out_dir / 'narrow_390.png'), full_page=False)
        details['narrow'] = narrow
        page.set_viewport_size({'width': 1360, 'height': 920})

        # ---------- network & console ----------
        non_file = [u for u in requests if not u.startswith('file://')]
        checks['zero_network_requests'] = (len(non_file) == 0)
        checks['zero_console_errors'] = (len(console_errors) == 0 and len(page_errors) == 0)
        details['network'] = {'requests_total': len(requests), 'non_file_requests': non_file[:5]}
        details['console'] = {'console_errors': console_errors[:5], 'page_errors': page_errors[:5]}
        details['versions'] = info
        browser.close()

    passed = all(checks.values())
    report = {
        'schema': 'demo-v021-ui-check-01',
        'checked_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        'html': str(html_path.name),
        'html_sha256': __import__('hashlib').sha256(text.encode('utf8')).hexdigest(),
        'offline': True,
        'passed': passed,
        'checks': checks,
        'details': details,
    }
    (out_dir / 'ui_check.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf8')
    print('CHECK_UI:', 'PASS' if passed else 'FAIL',
          '| checks=%d/%d' % (sum(1 for v in checks.values() if v), len(checks)),
          '| html_bytes=%d' % len(text.encode('utf8')))
    for k, v in checks.items():
        if not v:
            print('  FAIL:', k)
    failed = [k for k, v in checks.items() if not v]
    if failed:
        print('details keys:', list(details.keys()))
        sys.exit(1)


if __name__ == '__main__':
    main()
