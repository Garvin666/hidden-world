"""Offline Playwright verification for robot_workstation_3d.html.

Verifies zero external URLs / private paths / console errors, horizontal overflow on
1360x920 and 1280x720, runs all 6 presets + 24-step stream + 6x100 stress benchmark,
saves world3d_stress_report.json and screenshots for visual review.
"""
import json
import os
import re
import sys
import time
from pathlib import Path

W3D_DIR = Path(__file__).resolve().parent
HTML = W3D_DIR / 'robot_workstation_3d.html'
UI_DIR = W3D_DIR / 'ui_check'
PRIV_RE = re.compile(r'(?i)(?:[A-Z]:\\Users\\|[A-Z]:/Users/|[A-Z]:\\Github\\|[A-Z]:/Github/)')


def main():
    UI_DIR.mkdir(parents=True, exist_ok=True)
    raw = HTML.read_text(encoding='utf-8')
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
        page.wait_for_timeout(1250)
        ov1360 = page.evaluate('() => document.documentElement.scrollWidth <= window.innerWidth + 2')
        checks['no_overflow_1360'] = bool(ov1360)

        # Capture P3 compound workstation hero screenshot
        page.screenshot(path=str(UI_DIR / 'world3d_compound.png'), full_page=False)

        # Run 24-step stream + 6x100 benchmark
        page.evaluate('window.__w3dSelectPreset("p4")')
        page.wait_for_timeout(200)
        s_p4 = page.evaluate('window.__w3dState()')
        checks['p4_tilt_offset_runs'] = bool(s_p4['hasTrial'] and s_p4['params']['tilt'] == 5.2)

        page.evaluate('window.__w3dRunStream()')
        page.wait_for_timeout(150)
        s_stream = page.evaluate('window.__w3dState()')
        checks['stream_24_steps'] = (s_stream['streamCount'] == 24)

        bench = page.evaluate('window.__w3dRunBench()')
        checks['bench_6_cases_100_each'] = (len(bench['rows']) == 6 and bench['n_per_case'] == 100)

        # Check honest outcomes in benchmark
        by_key = {r['key']: r for r in bench['rows']}
        checks['p1_active_beats_old'] = by_key['p1']['actHit'] >= by_key['p1']['oldHit']
        checks['p2_active_mostly_abstains'] = by_key['p2']['actAbs'] >= 60
        checks['p4_exposes_cancel_blindspot'] = by_key['p4']['missed'] >= 20

        # Capture full benchmark + stream screenshot
        page.locator('#bench-wrap').scroll_into_view_if_needed()
        page.screenshot(path=str(UI_DIR / 'world3d_bench.png'), full_page=False)

        # Switch views & check 720p overflow
        page.set_viewport_size({'width': 1280, 'height': 720})
        page.click('#v-side')
        page.wait_for_timeout(100)
        ov720 = page.evaluate('() => document.documentElement.scrollWidth <= window.innerWidth + 2')
        checks['no_overflow_720p'] = bool(ov720)

        non_file = [u for u in requests if not u.startswith('file://')]
        checks['zero_network_requests'] = len(non_file) == 0
        checks['zero_console_errors'] = (len(console_errors) == 0 and len(page_errors) == 0)
        ver = browser.version
        browser.close()

    passed = all(checks.values())
    report = {
        'schema': 'latent-world3d-stress-01',
        'checked_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        'browser_version': ver,
        'passed': passed,
        'checks': checks,
        'benchmark': bench,
        'console_errors': console_errors,
        'page_errors': page_errors,
    }
    (W3D_DIR / 'world3d_stress_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f"WORLD3D_VERIFY: {'PASS' if passed else 'FAIL'} | checks={sum(1 for v in checks.values() if v)}/{len(checks)}")
    for r in bench['rows']:
        print(f"  {r['key']} {r['label']}: old={r['oldHit']}% (hc={r['oldHC']}%) | act={r['actHit']}% abs={r['actAbs']}% hc={r['actHC']}% miss={r['missed']} -> {r['verdict']}")
    for k, v in checks.items():
        if not v:
            print('  FAIL:', k)
    if not passed:
        sys.exit(1)


if __name__ == '__main__':
    main()
