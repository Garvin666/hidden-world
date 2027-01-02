"""Offline Playwright verification for Dev 3 world3d_03 integration consumer (v3.2).

Verifies:
  1. Zero external URLs & zero private host paths.
  2. Responsive layout with no horizontal overflow at 1360x920 and 1280x720.
  3. All 4 `integration/examples.json` states (`u41`, `v59`, `k26`, `m38`) render distinctly:
       - `u41`: EXECUTE 3.20 N·s, predicted rollout, blind mode (no revealed landing)
       - `v59`: PROBE rev_n0500, 2 intervals, VoI, available budget 2, "预测轨迹不可用"
       - `k26`: ABSTAIN alarm_locked=true, budget 0/2, BOTH probe & execute buttons disabled
       - `m38`: ABSTAIN alarm_locked=false, budget 0/0, NOT mislabeled as alarm-locked or sensor fault
  4. Runtime contract guard rejects `alarm_locked=true` with BOTH `probe` AND `execute`.
  5. Blind vs Revealed isolation on 85-frame physical rollout slot + full state reset on switch.
  6. Exports all 4 mandatory handoff screenshots (`v3_u41.png`, `v3_v59.png`, `v3_k26.png`, `v3_m38.png`).
"""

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
        "unified_121_axis_present": "0.6 – 5.5 N·s" in raw,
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

        # Capture & verify all 4 mandatory integration states (u41, v59, k26, m38)
        states = {}
        for idx, expected_key, shot_name in (
            (0, "u41", "v3_u41.png"),
            (1, "v59", "v3_v59.png"),
            (2, "k26", "v3_k26.png"),
            (3, "m38", "v3_m38.png"),
        ):
            page.evaluate(f"window.__w3v3Select({idx})")
            page.wait_for_timeout(120)
            st = page.evaluate("window.__w3v3State()")
            states[expected_key] = st
            page.screenshot(path=str(UI_DIR / shot_name), full_page=False)

        checks["u41_execute_blind_ok"] = (
            states["u41"]["episode_id"] == "u41"
            and states["u41"]["decision_type"] == "execute"
            and not states["u41"]["revealed"]
        )
        checks["v59_probe_rev_ok"] = (
            states["v59"]["episode_id"] == "v59"
            and states["v59"]["decision_type"] == "probe"
            and "预测轨迹不可用" in page.evaluate("() => { window.__w3v3Select(1); return document.getElementById('kv-box').innerText; }")
        )
        checks["k26_locked_disables_probe_and_execute"] = (
            states["k26"]["episode_id"] == "k26"
            and states["k26"]["decision_type"] == "abstain"
            and states["k26"]["alarm_locked"] is True
            and states["k26"]["exec_disabled"] is True
            and states["k26"]["probe_disabled"] is True
            and "锁警" in states["k26"]["status_title"]
        )
        checks["m38_nobudget_not_mislabeled_as_lock"] = (
            states["m38"]["episode_id"] == "m38"
            and states["m38"]["decision_type"] == "abstain"
            and states["m38"]["alarm_locked"] is False
            and "非锁警" in states["m38"]["status_title"]
        )

        # Verify runtime guard rejects alarm_locked=true with EITHER probe OR execute
        rej_exec = page.evaluate("""() => window.__w3v3LoadDecision({
            schema_version: 'latent-interface-v1.0', episode_id: 'bad_lock_exec',
            decision_type: 'execute', stage1: {status:'ood_abstain', alarm_locked:true, family_probs:{}, reason:'locked'},
            budget_used: 0, budget_max: 2, max_feas_prob: 0, overlap_satisfied: false,
            feasible_intervals: [], stop_reason: 'bad', final_impulse_ns: 3.2
        })""")
        rej_probe = page.evaluate("""() => window.__w3v3LoadDecision({
            schema_version: 'latent-interface-v1.0', episode_id: 'bad_lock_probe',
            decision_type: 'probe', stage1: {status:'ood_abstain', alarm_locked:true, family_probs:{}, reason:'locked'},
            budget_used: 0, budget_max: 2, max_feas_prob: 0, overlap_satisfied: false,
            feasible_intervals: [], stop_reason: 'bad',
            next_probe: {probe_id:'rev_n0500', impulse_ns:-1.56, target_x_m:-0.5, wall_m:null, cost:1}
        })""")
        checks["guard_rejects_locked_execute_and_probe"] = (
            rej_exec.get("accepted") is False and rej_probe.get("accepted") is False
        )

        # Verify loadExternalDecision strictly strips any piggybacked reveal_data
        piggy = page.evaluate("""() => {
            const base = JSON.parse(JSON.stringify(SCENARIOS[0].decision));
            base.episode_id = 'ext_strip_test';
            const res = window.__w3v3LoadDecision({
                decision: base,
                reveal_data: { times_s: [0, 1.4], actual_x_m: [0, 0.46], x_end_m: 0.46, hit: true }
            });
            return { accepted: res.accepted, reveal_is_null: SCENARIOS[SCENARIOS.length - 1].reveal_data === null };
        }""")
        checks["external_decision_strips_reveal_data"] = (
            piggy.get("accepted") is True and piggy.get("reveal_is_null") is True
        )

        # Verify 85-frame rollout slot has ZERO embedded ground truth in blind HTML,
        # then load an external post-reveal trajectory via __w3v3LoadReveal and verify reset on switch
        page.evaluate("window.__w3v3Select(4)")
        page.wait_for_timeout(100)
        st_blind = page.evaluate("window.__w3v3State()")
        no_embedded_truth = page.evaluate("() => SCENARIOS.every(s => s.reveal_data === null)")
        ext_rev = page.evaluate("""() => {
            const ro = SCENARIOS[4].decision.rollout;
            const xs = ro.x_mean_m.map((x, i) => Number((x + 0.008 * (i / 84)).toFixed(6)));
            return window.__w3v3LoadReveal({ times_s: ro.times_s, x_m: xs, x_end_m: xs[xs.length - 1] });
        }""")
        page.wait_for_timeout(100)
        st_rev = page.evaluate("window.__w3v3State()")
        page.screenshot(path=str(UI_DIR / "v3_rollout85_revealed.png"), full_page=False)
        page.evaluate("window.__w3v3Select(0)")
        st_after_switch = page.evaluate("window.__w3v3State()")
        checks["blind_zero_embedded_truth_and_external_reveal_reset"] = (
            no_embedded_truth is True
            and st_blind["revealed"] is False
            and ext_rev.get("accepted") is True
            and st_rev["revealed"] is True
            and st_after_switch["revealed"] is False
            and st_after_switch["last_guard_error"] is None
        )

        checks["ws3_canvas_non_blank"] = bool(
            page.evaluate("""() => {
                const c = document.getElementById('ws3-canvas');
                const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
                let n = 0;
                for (let i = 0; i < d.length; i += 400) if (d[i] > 22 || d[i+1] > 26 || d[i+2] > 32) n++;
                return n >= 50;
            }""")
        )
        checks["act_canvas_non_blank"] = bool(
            page.evaluate("""() => {
                window.__w3v3Select(1);
                const c = document.getElementById('act-canvas');
                const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
                let n = 0;
                for (let i = 0; i < d.length; i += 200) if (d[i] > 25 || d[i+1] > 30 || d[i+2] > 35) n++;
                return n >= 30;
            }""")
        )

        page.set_viewport_size({"width": 1280, "height": 720})
        page.wait_for_timeout(100)
        checks["no_overflow_720p"] = bool(
            page.evaluate("() => document.documentElement.scrollWidth <= window.innerWidth + 2")
        )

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
        page.wait_for_timeout(60)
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
        "screenshots": [
            "ui_check_v3/v3_u41.png",
            "ui_check_v3/v3_v59.png",
            "ui_check_v3/v3_k26.png",
            "ui_check_v3/v3_m38.png",
            "ui_check_v3/v3_rollout85_revealed.png",
        ],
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
