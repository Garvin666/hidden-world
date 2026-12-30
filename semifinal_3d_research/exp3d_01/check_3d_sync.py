"""Verify 3D-linked experimental page (index_3d.html).

1. Runs RC1's original check_ui.py (must pass 41/41 with zero regression).
2. Runs 12 dedicated 3D linkage checks via offline Playwright.
3. Exports web_3d_snapshots.json for Blender sync verification.
"""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
C_DIR = EXP_DIR.parent
PROJ = C_DIR.parents[2]
HTML = EXP_DIR / 'index_3d.html'
CHECK_UI = C_DIR / 'src01/tools_v021/check_ui.py'
COMPAT_DIR = EXP_DIR / 'ui_rc1_compat'
UI3D_DIR = EXP_DIR / 'ui_3d'


def main():
    UI3D_DIR.mkdir(parents=True, exist_ok=True)
    # 1. Run RC1 41-item compatibility check
    proc = subprocess.run(
        [
            sys.executable, '-B', '-X', 'utf8', str(CHECK_UI),
            '--html', str(HTML),
            '--offline',
            '--out-dir', str(COMPAT_DIR),
        ],
        cwd=str(PROJ),
        capture_output=True,
        text=True,
        encoding='utf-8',
    )
    compat_json = json.loads((COMPAT_DIR / 'ui_check.json').read_text(encoding='utf-8')) if (COMPAT_DIR / 'ui_check.json').exists() else {}
    rc1_ok = (proc.returncode == 0 and compat_json.get('passed') is True and len(compat_json.get('checks', {})) == 41)
    print('RC1 COMPAT:', proc.stdout.strip() or proc.stderr.strip()[:240])

    # 2. Dedicated 3D linkage assertions (12 checks)
    from playwright.sync_api import sync_playwright
    checks = {}
    snapshots = {}
    console_errors = []
    page_errors = []
    requests = []

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True, channel=os.environ.get('LATENT_BROWSER') or None)
        ctx = browser.new_context(offline=True, viewport={'width': 1360, 'height': 920})
        page = ctx.new_page()
        page.on('pageerror', lambda e: page_errors.append(str(e)))
        page.on('console', lambda m: console_errors.append(m.text) if m.type == 'error' else None)
        page.on('request', lambda r: requests.append(r.url))
        page.goto(HTML.resolve().as_uri(), wait_until='load')
        page.click('.tab[data-act="3"]')
        page.click('#a3-sub-demo')
        page.wait_for_timeout(150)

        def sync():
            return page.evaluate('window.__a33dSync()')

        # Check 1: canvas visible and non-empty painted pixels
        cv_visible = page.is_visible('#a3-3d-canvas')
        non_empty_px = page.evaluate("""() => {
            const c = document.getElementById('a3-3d-canvas');
            const g = c.getContext('2d');
            const d = g.getImageData(0, 0, c.width, c.height).data;
            let distinct = 0;
            for (let i = 0; i < d.length; i += 400) {
                if (d[i] > 25 || d[i+1] > 25 || d[i+2] > 25) distinct++;
            }
            return distinct;
        }""")
        checks['canvas_visible_and_painted'] = bool(cv_visible and non_empty_px > 10)

        # Check 2: Sealed stage hides truth and keeps budget=1
        page.click('#a3-preset-f')
        page.click('#a3-seal')
        page.wait_for_timeout(100)
        s_seal = sync()
        checks['sealed_hides_truth_budget_1'] = (
            s_seal['phase'] == 'sealed' and s_seal['truthRevealed'] is False and s_seal['budgetRemaining'] == 1
        )

        # Check 3: Pair F free observation hides truth, budget=0, sync diff < 1e-9
        page.click('#a3-reveal')
        page.wait_for_timeout(1100)
        s_f_free = sync()
        page.locator('#a3-3d-section').scroll_into_view_if_needed()
        page.screenshot(path=str(UI3D_DIR / 'pairF_free_3d.png'))
        checks['pairF_free_no_truth_exact_sync'] = (
            s_f_free['phase'] == 'free'
            and s_f_free['truthRevealed'] is False
            and s_f_free['budgetRemaining'] == 0
            and s_f_free['diffFree'] is not None
            and s_f_free['diffFree'] < 1e-9
        )

        # Check 5: Pair F done reveals truth and exact sync
        page.click('#a3-next')
        page.wait_for_timeout(1100)
        s_f_done = sync()
        page.locator('#a3-3d-section').scroll_into_view_if_needed()
        page.screenshot(path=str(UI3D_DIR / 'pairF_done_3d.png'))
        checks['pairF_done_truth_and_exact_sync'] = (
            s_f_done['phase'] == 'done'
            and s_f_done['truthRevealed'] is True
            and s_f_done['syncOk'] is True
            and s_f_done['diffReg'] < 1e-9
            and abs(s_f_done['trueFree'] - 0.39285714285714296) < 1e-9
            and abs(s_f_done['trueReg'] - 0.11235534076015741) < 1e-9
        )
        snapshots['pairF'] = s_f_done

        # Check 4: Pair B free matches Pair F identically and hides truth
        page.click('#a3-preset-b')
        page.click('#a3-seal')
        page.click('#a3-reveal')
        page.wait_for_timeout(1100)
        s_b_free = sync()
        checks['pairB_free_matches_F_no_leak'] = (
            s_b_free['phase'] == 'free'
            and s_b_free['truthRevealed'] is False
            and abs(s_b_free['scene3dSensorYFree'] - s_f_free['scene3dSensorYFree']) < 1e-9
        )

        # Check 6: Pair B done reveals true physical track + camera shift delta_a
        page.click('#a3-next')
        page.wait_for_timeout(1100)
        s_b_done = sync()
        page.locator('#a3-3d-section').scroll_into_view_if_needed()
        page.screenshot(path=str(UI3D_DIR / 'pairB_done_3d.png'))
        checks['pairB_done_truth_and_shift_sync'] = (
            s_b_done['phase'] == 'done'
            and s_b_done['truthRevealed'] is True
            and s_b_done['syncOk'] is True
            and s_b_done['diffReg'] < 1e-9
            and abs(s_b_done['trueFree'] - 0.55) < 1e-9
            and abs(s_b_done['scene3dSensorYReg'] - (-0.31279538007863683)) < 1e-9
            and abs(s_b_done['aTrue'] - (-0.15714285714285714)) < 1e-12
            and abs(s_b_done['trueReg'] - (s_b_done['scene3dSensorYReg'] - s_b_done['aTrue'])) < 1e-9
        )
        snapshots['pairB'] = s_b_done

        # Check 7: View preset switching (iso / top / cam)
        page.click('#a3-3d-view-top')
        s_top = sync()
        page.click('#a3-3d-view-cam')
        s_cam = sync()
        page.click('#a3-3d-view-iso')
        s_iso = sync()
        checks['view_presets_switch'] = (
            s_top['viewMode'] == 'top' and s_top['pitch'] > 1.4
            and s_cam['viewMode'] == 'cam'
            and s_iso['viewMode'] == 'iso' and s_iso['yaw'] != s_top['yaw']
        )

        # Check 8: Parameter change invalidates 3D scene immediately
        page.click('#a3-preset-f')
        page.click('#a3-seal')
        page.evaluate("""() => { const el = document.getElementById('a3-mu'); el.value = '0.33'; el.dispatchEvent(new Event('input', {bubbles:true})); }""")
        page.wait_for_timeout(100)
        s_inv = sync()
        checks['param_change_resets_3d_scene'] = (
            s_inv['phase'] == 'setup' and s_inv['truthRevealed'] is False and s_inv['stateYFree'] is None
        )

        # Check 9: HUD text includes required fields and PASS badge
        hud_txt = page.text_content('#a3-3d-section') or ''
        checks['hud_shows_reason_budget_action_sync'] = all(
            k in hud_txt for k in ('选择原因', '探针预算', '行动变化', '三维同步 PASS', '独立于 RC1 正式包')
        )

        # Check 10: zero external requests & zero errors
        non_file = [u for u in requests if not u.startswith('file://')]
        checks['zero_network_and_console_errors'] = (
            len(non_file) == 0 and len(console_errors) == 0 and len(page_errors) == 0
        )

        # Check 11: 3D timeline scrubbing updates animT
        page.click('#a3-preset-b')
        page.click('#a3-seal')
        page.click('#a3-reveal')
        page.fill('#a3-3d-t', '45')
        page.dispatch_event('#a3-3d-t', 'input')
        s_scrub = sync()
        checks['timeline_scrub_updates_animT'] = abs(s_scrub['animT'] - 0.45) < 0.02

        # Check 12: Snapshot data ready for Blender export
        checks['snapshot_pair_ready_for_blender'] = (
            'pairF' in snapshots and 'pairB' in snapshots
            and abs(snapshots['pairF']['scene3dSensorYFree'] - snapshots['pairB']['scene3dSensorYFree']) < 1e-9
        )

        ver = browser.version
        browser.close()

    # Save snapshots for Blender script
    snap_out = {
        'schema': 'latent-3d-web-snapshots-01',
        'exported_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        'html_sha256': hashlib.sha256(HTML.read_bytes()).hexdigest(),
        'pairF': snapshots['pairF'],
        'pairB': snapshots['pairB'],
    }
    (EXP_DIR / 'web_3d_snapshots.json').write_text(json.dumps(snap_out, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

    all_3d_ok = all(checks.values())
    passed = rc1_ok and all_3d_ok
    report = {
        'schema': 'latent-3d-sync-check-01',
        'checked_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        'browser_version': ver,
        'rc1_compat_passed': rc1_ok,
        'rc1_compat_checks': f"{sum(1 for v in compat_json.get('checks', {}).values() if v)}/{len(compat_json.get('checks', {}))}",
        'checks_3d_passed': sum(1 for v in checks.values() if v),
        'checks_3d_total': len(checks),
        'passed': passed,
        'checks_3d': checks,
    }
    (UI3D_DIR / 'check_3d_sync.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f"CHECK_3D: {'PASS' if passed else 'FAIL'} | rc1={report['rc1_compat_checks']} | 3d={report['checks_3d_passed']}/{report['checks_3d_total']}")
    for k, v in checks.items():
        if not v:
            print('  FAIL:', k)
    if not passed:
        sys.exit(1)


if __name__ == '__main__':
    main()
