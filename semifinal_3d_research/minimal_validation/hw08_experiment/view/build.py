#!/usr/bin/env python
"""Bundle the offline HW-08 3D preview into 交付/HW08研究预览_01/index.html.

- reads R/view/style.css, physics.js, bridge.js, render.js, app.js, scenes.json
- embeds everything into one self-contained HTML file (no external requests,
  no async data loading, works from file://)
- takes P/preview.png with the locally installed Chrome (headless, offline)
- writes R/results/ui/build_report.json

Run from the project root:
  python -B -X utf8 tasks/HW08_01/view/build.py
"""
import json
import re
import sys
from pathlib import Path

VIEW = Path(__file__).resolve().parent
R = VIEW.parent
ROOT = R.parents[1]
P = ROOT / '交付' / 'HW08研究预览_01'
UI_OUT = R / 'results' / 'ui'
MARKER = '<!-- hw08-preview-build: generated from tasks/HW08_01/view by build.py -->'
EXT_PAT = re.compile(r'https?://', re.I)


def read(p):
    return Path(p).read_text(encoding='utf8')


def fail(msg):
    print('BUILD FAILED: ' + msg, file=sys.stderr)
    raise SystemExit(1)


def bundle():
    doc = json.loads(read(VIEW / 'scenes.json'))
    data_js = json.dumps(doc, ensure_ascii=False, separators=(',', ':'))
    data_js = data_js.replace('<', '\\u003c').replace('>', '\\u003e').replace('&', '\\u0026')
    parts = {
        '/*__CSS__*/': read(VIEW / 'style.css'),
        '/*__DATA__*/': data_js,
        '/*__PHYSICS__*/': read(VIEW / 'physics.js'),
        '/*__BRIDGE__*/': read(VIEW / 'bridge.js'),
        '/*__RENDER__*/': read(VIEW / 'render.js'),
        '/*__APP__*/': read(VIEW / 'app.js'),
    }
    html = read(VIEW / 'index.template.html')
    for k in ('/*__CSS__*/', '/*__DATA__*/', '/*__PHYSICS__*/', '/*__BRIDGE__*/', '/*__RENDER__*/', '/*__APP__*/'):
        if html.count(k) != 1:
            fail('template placeholder count != 1: ' + k)
        html = html.replace(k, parts[k])
    html = html.replace('<!doctype html>', '<!doctype html>\n' + MARKER, 1)
    # sanity: no external URLs, no leftover markers, no async loading
    if EXT_PAT.search(html):
        fail('external URL found in bundled html')
    if any(k in html for k in parts):
        fail('leftover placeholder in bundled html')
    for bad in ('fetch(', 'XMLHttpRequest', 'import(', 'WebSocket', 'localStorage', 'sessionStorage'):
        if bad in html:
            fail('forbidden browser API in bundle: ' + bad)
    return html, len(data_js), len(doc.get('scenes', []))


def take_preview(html_path, png_path):
    from playwright.sync_api import sync_playwright
    url = html_path.resolve().as_uri()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel='chrome', headless=True, args=[
            '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'])
        ctx = browser.new_context(viewport={'width': 1920, 'height': 1080}, device_scale_factor=1, offline=True)
        page = ctx.new_page()
        errs = []
        page.on('pageerror', lambda e: errs.append(str(e)))
        page.on('console', lambda m: errs.append(m.text) if m.type == 'error' else None)
        page.goto(url, wait_until='load')
        page.wait_for_function('window.__hw08 && window.__hw08.ui().frames > 2', timeout=15000)
        page.evaluate("window.__hw08.select('E10811-194')")
        page.evaluate("window.__hw08.quickTo(6)")
        page.wait_for_timeout(450)
        page.evaluate("window.__hw08.pause(true)")
        page.wait_for_timeout(200)
        info = page.evaluate("({ui: window.__hw08.ui(), snap: window.__hw08.snapshot()})")
        page.screenshot(path=str(png_path), full_page=False)
        ctx.close(); browser.close()
        return info, errs


def main():
    P.mkdir(parents=True, exist_ok=True)
    UI_OUT.mkdir(parents=True, exist_ok=True)
    html, data_bytes, n_scenes = bundle()
    idx = P / 'index.html'
    if idx.exists():
        old = idx.read_text('utf8', errors='ignore')
        if MARKER not in old:
            fail('refuse to overwrite existing P/index.html not produced by build.py')
    idx.write_text(html, encoding='utf8', newline='\n')
    info, errs = take_preview(idx, P / 'preview.png')
    rep = {
        'html': str(idx.relative_to(ROOT)).replace('\\', '/'),
        'html_bytes': len(html.encode('utf8')),
        'data_json_bytes': data_bytes,
        'n_scenes': n_scenes,
        'preview_png': str((P / 'preview.png').relative_to(ROOT)).replace('\\', '/'),
        'renderer': info['ui']['renderer'],
        'gl_error': info['ui'].get('glError', ''),
        'snapshot': {k: info['snap'].get(k) for k in ('sceneId', 'stage', 'sealed', 'revealed', 'budgetUsed', 'cf', 'lastHit', 'renderer')},
        'page_errors': errs,
        'checks': {'zero_external_url': True, 'single_file': True},
    }
    (UI_OUT / 'build_report.json').write_text(json.dumps(rep, ensure_ascii=False, indent=1) + '\n', encoding='utf8')
    print('built %s (%d bytes, %d scenes), preview %s (%s)'
          % (rep['html'], rep['html_bytes'], n_scenes, rep['preview_png'], rep['renderer']))
    if errs:
        print('page errors:', errs)
        raise SystemExit(2)
    if info['ui']['renderer'] != 'webgl2':
        print('WARNING: preview captured with canvas2d fallback:', info['ui'].get('glError'))


if __name__ == '__main__':
    main()
