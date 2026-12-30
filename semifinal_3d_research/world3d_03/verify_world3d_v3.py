"""Offline Playwright verification for Dev 3 world3d_03 prototype page."""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

W3D_DIR = Path(__file__).resolve().parent
HTML = W3D_DIR / "robot_workstation_v3_3d.html"
UI_DIR = W3D_DIR / "ui_check_v3"
PRIV_RE = re.compile(r"(?i)(?:[A-Z]:\\Users\\|[A-Z]:/Users/|[A-Z]:\\Github\\|[A-Z]:/Github/)")


def main() -> None:
    UI_DIR.mkdir(parents=True, exist_ok=True)
    raw = HTML.read_text(encoding="utf-8")
    checks = {
        "zero_external_urls": len(re.findall(r"https?://", raw)) == 0,
        "zero_private_paths": len(PRIV_RE.findall(raw)) == 0,
    }

    from playwright.sync_api import sync_playwright

    console_errors, page_errors, requests = [], [], []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True, channel=os.environ.get("LATENT_BROWSER") or None)
        ctx = browser.new_context(offline=True, viewport={"width": 1360, "height": 920})
        page = ctx.new_page()
        page.on("pageerror", lambda e: page_errors.append(str(e)))
        page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
        page.on("request", lambda r: requests.append(r.url))

        page.goto(HTML.resolve().as_uri(), wait_until="load")
        page.wait_for_timeout(250)

        checks["no_overflow_1360"] = bool(
            page.evaluate("() => document.documentElement.scrollWidth <= window.innerWidth + 2")
        )

        # Verify all 4 scenarios switch cleanly and canvases render non-blank pixels
        seen_types = []
        for idx, shot_name in ((0, "v3_execute.png"), (1, "v3_probe.png"), (2, "v3_transfer.png"), (3, "v3_abstain.png")):
            page.evaluate(f"window.__w3v3Select({idx})")
            page.wait_for_timeout(120)
            st = page.evaluate("window.__w3v3State()")
            seen_types.append(st["decision_type"])
            if idx in (1, 3):
                page.screenshot(path=str(UI_DIR / shot_name), full_page=False)

        checks["all_three_decision_states_rendered"] = set(seen_types) == {"execute", "probe", "abstain"}
        checks["ws3_canvas_non_blank"] = bool(
            page.evaluate("""() => {
                const c = document.getElementById('ws3-canvas');
                const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
                let n = 0;
                for (let i = 0; i < d.length; i += 400) {
                    if (d[i] > 22 || d[i+1] > 26 || d[i+2] > 32) n++;
                }
                return n >= 50;
            }""")
        )
        checks["act_canvas_non_blank"] = bool(
            page.evaluate("""() => {
                window.__w3v3Select(1);
                const c = document.getElementById('act-canvas');
                const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
                let n = 0;
                for (let i = 0; i < d.length; i += 200) {
                    if (d[i] > 25 || d[i+1] > 30 || d[i+2] > 35) n++;
                }
                return n >= 30;
            }""")
        )

        page.set_viewport_size({"width": 1280, "height": 720})
        page.wait_for_timeout(100)
        checks["no_overflow_720p"] = bool(
            page.evaluate("() => document.documentElement.scrollWidth <= window.innerWidth + 2")
        )

        # Verify zoom-in / zoom-out buttons & wheel zoom & anaglyph toggle
        z0 = page.evaluate("window.__w3v3State().zoom")
        page.click("#btn-zoom-in")
        z_in = page.evaluate("window.__w3v3State().zoom")
        page.click("#btn-zoom-out")
        page.click("#btn-zoom-out")
        z_out = page.evaluate("window.__w3v3State().zoom")
        page.click("#btn-zoom-reset")
        z_reset = page.evaluate("window.__w3v3State().zoom")
        checks["zoom_in_out_reset_works"] = (z_in > z0) and (z_out < z0) and (abs(z_reset - z0) < 0.02)

        page.click("#btn-anaglyph")
        page.wait_for_timeout(80)
        ana_on = page.evaluate("window.__w3v3State().anaglyph")
        page.click("#btn-anaglyph")
        checks["anaglyph_stereo_toggle_works"] = bool(ana_on)

        browser.close()

    checks["zero_network_requests"] = all(u.startswith("file://") for u in requests)
    checks["zero_console_errors"] = len(console_errors) == 0 and len(page_errors) == 0

    all_ok = all(checks.values())
    report = {
        "status": "PASS" if all_ok else "FAIL",
        "checks_passed": sum(1 for v in checks.values() if v),
        "checks_total": len(checks),
        "checks": checks,
        "console_errors": console_errors,
        "page_errors": page_errors,
    }
    (UI_DIR / "world3d_v3_verify.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"WORLD3D_V3_VERIFY: {report['status']} | checks={report['checks_passed']}/{report['checks_total']}")
    if not all_ok:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        sys.exit(1)


if __name__ == "__main__":
    main()
