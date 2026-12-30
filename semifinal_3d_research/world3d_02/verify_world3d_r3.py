"""Offline Playwright verification for robot_workstation_r3_3d.html.

Checks zero external URLs / private paths / console errors / network requests,
horizontal overflow at 1360x920 and 1280x720, embedded table parity with
bench_results_r3.json, interactive presets & 3-stage switch, and saves screenshots.
"""
import json
import os
import re
import sys
import time
from pathlib import Path

W3D_DIR = Path(__file__).resolve().parent
HTML = W3D_DIR / 'robot_workstation_r3_3d.html'
BENCH_JSON = W3D_DIR / 'semifinal_bench_r3' / 'bench_results_r3.json'
UI_DIR = W3D_DIR / 'ui_check_r3'
PRIV_RE = re.compile(r'(?i)(?:[A-Z]:\\Users\\|[A-Z]:/Users/|[A-Z]:\\Github\\|[A-Z]:/Github/)')


def main():
    UI_DIR.mkdir(parents=True, exist_ok=True)
    raw = HTML.read_text(encoding='utf-8')
    bench = json.loads(BENCH_JSON.read_text(encoding='utf-8'))
    checks = {
        'zero_external_urls': len(re.findall(r'https?://', raw)) == 0,
        'zero_private_paths': len(PRIV_RE.findall(raw)) == 0,
    }

    from playwright.sync_api import sync_playwright
    console_errors, page_errors, requests = [], [], []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True, channel=os.environ.get('LATENT_BROWSER') or None)
        ctx = browser.new_context(offline=True, viewport={'width': 1360, 'height': 920})
        page = ctx.new_page()
        page.on('pageerror', lambda e: page_errors.append(str(e)))
        page.on('console', lambda m: console_errors.append(m.text) if m.type == 'error' else None)
        page.on('request', lambda r: requests.append(r.url))

        page.goto(HTML.resolve().as_uri(), wait_until='load')
        page.wait_for_timeout(300)

        emb = page.evaluate('window.__w3r3Embedded()')
        checks['embedded_matches_json'] = (
            emb['seed'] == bench['seed']
            and emb['total_worlds'] == bench['total_worlds']
            and emb['gates_1p'] == bench['gates_equal_budget_1p']['gates_passed']
            and emb['gates_b2'] == bench['gates_secondary_budget2']['gates_passed']
            and abs(emb['p7_b2_hit'] - bench['results']['P7_tilt_transfer']['methods']['tilt_asym_cal_rev_b2']['hit_rate']) < 1e-6
        )

        checks['no_overflow_1360'] = bool(page.evaluate('() => document.documentElement.scrollWidth <= window.innerWidth + 2'))

        # Capture P7 Stage 2 (reverse asymmetric probe)
        page.evaluate('window.__w3r3SelectPreset("P7_tilt_transfer"); window.__w3r3SetStage(1, 0.88);')
        page.wait_for_timeout(120)
        non_bg = page.evaluate("""() => {
            const c = document.getElementById('ws3-canvas');
            const ctx = c.getContext('2d');
            const d = ctx.getImageData(0, 0, c.width, c.height).data;
            let cnt = 0;
            for (let i = 0; i < d.length; i += 400) { if (d[i+3] > 20 && (d[i]+d[i+1]+d[i+2]) > 60) cnt++; }
            return cnt;
        }""")
        checks['canvas_non_blank'] = (non_bg >= 50)
        page.screenshot(path=str(UI_DIR / 'world3d_r3_tilt.png'), full_page=False)

        # Capture P7 Stage 3 (wall-less transfer outcome)
        page.evaluate('window.__w3r3SetStage(2, 0.92);')
        page.wait_for_timeout(120)
        page.screenshot(path=str(UI_DIR / 'world3d_r3_transfer.png'), full_page=False)

        # Test preset switching
        page.click('#pre-P4')
        page.wait_for_timeout(80)
        s_p4 = page.evaluate('window.__w3r3State()')
        checks['preset_switch_p4'] = (s_p4['curKey'] == 'P4_cancel_tilt')

        page.click('#pre-P2')
        page.wait_for_timeout(80)
        s_p2 = page.evaluate('window.__w3r3State()')
        checks['preset_switch_p2'] = (s_p2['curKey'] == 'P2_cam_shift')

        # Check 720p overflow
        page.set_viewport_size({'width': 1280, 'height': 720})
        page.click('#v-side')
        page.wait_for_timeout(100)
        checks['no_overflow_720p'] = bool(page.evaluate('() => document.documentElement.scrollWidth <= window.innerWidth + 2'))

        non_file = [u for u in requests if not u.startswith('file://')]
        checks['zero_network_requests'] = len(non_file) == 0
        checks['zero_console_errors'] = (len(console_errors) == 0 and len(page_errors) == 0)
        ver = browser.version
        browser.close()

    passed = all(checks.values())
    report = {
        'schema': 'latent-world3d-r3-verify-01',
        'checked_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        'browser_version': ver,
        'passed': passed,
        'checks': checks,
        'embedded_summary': emb,
        'console_errors': console_errors,
        'page_errors': page_errors,
    }
    (UI_DIR / 'world3d_r3_verify.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f"WORLD3D_R3_VERIFY: {'PASS' if passed else 'FAIL'} | checks={sum(1 for v in checks.values() if v)}/{len(checks)}")
    for k, v in checks.items():
        if not v:
            print('  FAIL:', k)
    if not passed:
        sys.exit(1)


if __name__ == '__main__':
    main()
