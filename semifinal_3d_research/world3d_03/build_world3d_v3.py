"""Build offline Dev 3 High-Detail 3D Workstation Integration Consumer (v3.2).

Upgrades for Team Integration (`integration/DEV3.md` & `contracts/interface_v1.py`):
  - Directly consumes `integration/examples.json` decisions (`u41`, `v59`, `k26`, `m38`)
    plus an optional 85-frame physical-coordinate `RolloutResult` slot (Dev 2 T4) and
    live JSON loading (`<input type="file">` / `window.__w3v3LoadDecision`).
  - Strictly distinguishes all 4 decision/abstain states:
      * `u41`: EXECUTE (3.2 N·s, predicted trajectory + uncertainty band, target band)
      * `v59`: PROBE (2 conflicting intervals, reverse probe `rev_n0500`, VoI, budget 0/2)
      * `k26`: ABSTAIN (alarm_locked=true, budget 0/2, probe & execute buttons disabled)
      * `m38`: ABSTAIN (alarm_locked=false, budget 0/0, insufficient evidence — NOT alarm/sensor fault)
  - Runtime guard rejects anomalous `alarm_locked=true` messages with `probe` OR `execute`,
    and distinguishes source-conflict `unresolved` from locked-alarm abstention.
  - Team-unified 121-point impulse axis (`0.6 – 5.5 N·s`) on feasible action chart.
  - Strict Blind vs Revealed isolation:
      * Blind mode (default) hides true `tilt_deg`, true `cam_bias_m` (no red ghost camera),
        true landing point, hit verdict, and hidden group labels.
      * Clicking "揭示实测" (only when post-reveal data is attached) overlays the ground-truth
        physical trajectory & landing marker with distinct legend styling.
      * Switching episodes completely clears previous rollout, budget, lock, and reveal state.
  - Explicitly displays "预测轨迹不可用" when `rollout` is null/empty.
  - Separates camera-frame CV observations (`y_hat_m`) from physical-frame trajectories (`x_m`).

Outputs: `world3d_03/robot_workstation_v3_3d.html` (zero external URLs, zero WebGL, zero paths).
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

_SEMIFINAL_DIR = Path(__file__).resolve().parent.parent
for _p in (str(_SEMIFINAL_DIR), str(_SEMIFINAL_DIR / "contracts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from contracts.interface_v1 import (  # noqa: E402
    SCHEMA_VERSION,
    ActionInterval,
    AgentDecision,
    CVObservation,
    ProbeAction,
    RolloutResult,
    Stage1Diagnosis,
    to_json_dict,
    validate_cv_observation,
    validate_decision,
)

W3D_V3_DIR = Path(__file__).resolve().parent
CV_DIR = _SEMIFINAL_DIR / "cv_pipeline" / "baseline_frames"
INTEG_EXAMPLES = _SEMIFINAL_DIR / "integration" / "examples.json"
OUT_HTML = W3D_V3_DIR / "robot_workstation_v3_3d.html"


def _dict_to_decision(d: Dict[str, Any]) -> AgentDecision:
    """Reconstruct and contract-validate an `AgentDecision` from JSON dict."""
    s1 = d["stage1"]
    stage1 = Stage1Diagnosis(
        status=s1["status"],
        alarm_locked=bool(s1["alarm_locked"]),
        chi2_min=s1.get("chi2_min"),
        chi2_thresh=s1.get("chi2_thresh"),
        family_probs=dict(s1.get("family_probs") or {}),
        theta_hat_deg=s1.get("theta_hat_deg"),
        reason=str(s1.get("reason", "")),
    )
    ivs = tuple(
        ActionInterval(
            label=str(iv["label"]),
            j_min_ns=float(iv["j_min_ns"]),
            j_max_ns=float(iv["j_max_ns"]),
            posterior_weight=float(iv["posterior_weight"]),
        )
        for iv in (d.get("feasible_intervals") or [])
    )
    np_raw = d.get("next_probe")
    next_probe = (
        ProbeAction(
            probe_id=str(np_raw["probe_id"]),
            impulse_ns=float(np_raw["impulse_ns"]),
            target_x_m=float(np_raw["target_x_m"]),
            wall_m=np_raw.get("wall_m"),
            cost=float(np_raw.get("cost", 1.0)),
            description=str(np_raw.get("description", "")),
        )
        if np_raw is not None
        else None
    )
    ro_raw = d.get("rollout")
    rollout = (
        RolloutResult(
            times_s=tuple(float(v) for v in ro_raw["times_s"]),
            x_mean_m=tuple(float(v) for v in ro_raw["x_mean_m"]),
            x_std_m=tuple(float(v) for v in ro_raw["x_std_m"]),
            hit_wall_prob=float(ro_raw.get("hit_wall_prob", 0.0)),
        )
        if ro_raw is not None
        else None
    )
    dec = AgentDecision(
        schema_version=str(d["schema_version"]),
        episode_id=str(d["episode_id"]),
        decision_type=d["decision_type"],
        stage1=stage1,
        budget_used=int(d["budget_used"]),
        budget_max=int(d["budget_max"]),
        max_feas_prob=float(d["max_feas_prob"]),
        overlap_satisfied=bool(d["overlap_satisfied"]),
        feasible_intervals=ivs,
        stop_reason=str(d["stop_reason"]),
        next_probe=next_probe,
        final_impulse_ns=d.get("final_impulse_ns"),
        abstain_reason=d.get("abstain_reason"),
        expected_voi=d.get("expected_voi"),
        candidate_voi=d.get("candidate_voi"),
        rollout=rollout,
    )
    validate_decision(dec)
    return dec


def _build_85f_demo_rollout() -> RolloutResult:
    """Deterministic 85-frame physical rollout (0.0 -> 1.4 s, wall rebound at 0.90 m)
    matching Dev 2 T4 trajectory schema (`len == 85`, `times_s[-1] == 1.40`)."""
    n = 85
    times = [round(1.40 * i / (n - 1), 6) for i in range(n)]
    # Smooth 1D analytical wall-rebound trajectory (m=1.05, mu=0.24, e=0.65, J=3.2, wall=0.90)
    m, mu, e, j, wall, g = 1.05, 0.24, 0.65, 3.20, 0.90, 9.81
    v0 = j / m
    a = mu * g
    d_free = v0 * v0 / (2.0 * a)
    xs: List[float] = []
    stds: List[float] = []
    if d_free > wall:
        u = (2.0 * a * (d_free - wall)) ** 0.5
        t_hit = 2.0 * wall / (v0 + u)
    else:
        u, t_hit = 0.0, 99.0
    for idx, t in enumerate(times):
        if t < t_hit:
            dt = min(t, v0 / a)
            x = v0 * dt - 0.5 * a * dt * dt
        else:
            dt2 = min(t - t_hit, (u * e) / a)
            x = wall - (u * e * dt2 - 0.5 * a * dt2 * dt2)
        xs.append(round(float(x), 6))
        stds.append(round(0.004 + 0.028 * (idx / (n - 1)), 6))
    return RolloutResult(
        times_s=tuple(times),
        x_mean_m=tuple(xs),
        x_std_m=tuple(stds),
        hit_wall_prob=0.98,
    )


def _build_validated_scenarios(
    external_85f: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Build integration-compliant episodes directly from `integration/examples.json`
    (`u41`, `v59`, `k26`, `m38`) plus an 85-frame physical rollout consumer demo."""
    ex = json.loads(INTEG_EXAMPLES.read_text(encoding="utf-8"))
    cv_cases = {c["frame"]["frame_id"]: c for c in ex["cv_cases"]}
    task = ex["world_model"]["task"]
    decisions_by_id = {d["episode_id"]: d for d in ex["decisions"]}

    def _obs_from_case(fid: str) -> Dict[str, Any]:
        o = cv_cases[fid]["observation"]
        obs = CVObservation(
            frame_id=str(o["frame_id"]),
            y_hat_m=None if o["y_hat_m"] is None else float(o["y_hat_m"]),
            sigma_cv_m=float(o["sigma_cv_m"]),
            valid=bool(o["valid"]),
            wall_detected=bool(o["wall_detected"]),
            confidence=float(o["confidence"]),
            reason=str(o["reason"]),
        )
        validate_cv_observation(obs)
        return to_json_dict(obs)

    scenarios: List[Dict[str, Any]] = []

    # 1. u41: EXECUTE 3.2 N·s (blind by default; optional post-reveal demo overlay)
    dec_u41 = _dict_to_decision(decisions_by_id["u41"])
    scenarios.append(
        {
            "key": "u41",
            "source_tag": "integration/examples.json (手工联调样例)",
            "title": "u41 · 执行 3.20 N·s（盲态预测）",
            "subtitle": "可行冲量区间满足交集（P_feas=93%），执行 3.20 N·s；揭示前仅显示预测轨迹与目标区间，不显示实测落点",
            "wall_m": task["wall_m"],
            "goal_cam_m": task["goal_cam_m"],
            "tol_m": task["tol_m"],
            "cv_obs": _obs_from_case("f84"),
            "decision": to_json_dict(dec_u41),
            "reveal_data": None,  # examples.json u41 has no revealed ground truth
        }
    )

    # 2. v59: PROBE rev_n0500 (two conflicting intervals, budget 0/2, rollout=null)
    dec_v59 = _dict_to_decision(decisions_by_id["v59"])
    scenarios.append(
        {
            "key": "v59",
            "source_tag": "integration/examples.json (手工联调样例)",
            "title": "v59 · 冲突触发反向探针 rev_n0500",
            "subtitle": "两段冲量区间 F [3.40,3.60] 与 T [2.70,2.85] 冲突，触发反向试探 -0.50 m（VoI=+0.12），发出前可用预算 2",
            "wall_m": None,
            "goal_cam_m": task["goal_cam_m"],
            "tol_m": task["tol_m"],
            "cv_obs": _obs_from_case("f84"),
            "decision": to_json_dict(dec_v59),
            "reveal_data": None,
        }
    )

    # 3. k26: ABSTAIN (alarm_locked=true, budget 0/2 -> probe & execute disabled)
    dec_k26 = _dict_to_decision(decisions_by_id["k26"])
    scenarios.append(
        {
            "key": "k26",
            "source_tag": "integration/examples.json (手工联调样例)",
            "title": "k26 · 锁警拒答（已用预算 0）",
            "subtitle": "阶段一锁警（alarm_locked=true），已用预算 0 / 2；探针与执行按钮全部禁用，同时拒收锁警后试探/执行异常消息",
            "wall_m": task["wall_m"],
            "goal_cam_m": task["goal_cam_m"],
            "tol_m": task["tol_m"],
            "cv_obs": _obs_from_case("f86"),
            "decision": to_json_dict(dec_k26),
            "reveal_data": None,
        }
    )

    # 4. m38: ABSTAIN (alarm_locked=false, budget_max=0 -> insufficient evidence, NOT alarm/sensor fault)
    dec_m38 = _dict_to_decision(decisions_by_id["m38"])
    scenarios.append(
        {
            "key": "m38",
            "source_tag": "integration/examples.json (手工联调样例)",
            "title": "m38 · 无预算证据不足拒答（非锁警）",
            "subtitle": "无可用试探预算（0 / 0）且 F/T 区间冲突导致证据不足拒答；alarm_locked=false，绝不误报为锁警或传感器故障",
            "wall_m": task["wall_m"],
            "goal_cam_m": task["goal_cam_m"],
            "tol_m": task["tol_m"],
            "cv_obs": _obs_from_case("f85"),
            "decision": to_json_dict(dec_m38),
            "reveal_data": None,
        }
    )

    # 5. 85-frame physical rollout + blind-to-reveal showcase
    if external_85f is not None:
        scenarios.append(external_85f)
    else:
        ro85 = _build_85f_demo_rollout()
        obs85 = CVObservation("f_85f_reg", 0.112, 0.0044, True, True, 0.97, "ok")
        dec85 = AgentDecision(
            schema_version=SCHEMA_VERSION,
            episode_id="ep_85f_demo",
            decision_type="execute",
            stage1=Stage1Diagnosis(
                status="normal",
                alarm_locked=False,
                chi2_min=0.92,
                chi2_thresh=12.838,
                family_probs={"N": 0.91, "W": 0.06, "S": 0.01, "F": 0.01, "T": 0.01},
                theta_hat_deg=None,
                reason="action_overlap",
            ),
            budget_used=0,
            budget_max=2,
            max_feas_prob=0.95,
            overlap_satisfied=True,
            feasible_intervals=(
                ActionInterval("N_cluster", 3.05, 3.36, 0.91),
                ActionInterval("W_cluster", 3.12, 3.44, 0.06),
            ),
            stop_reason="action_overlap",
            final_impulse_ns=3.20,
            rollout=ro85,
        )
        validate_cv_observation(obs85)
        validate_decision(dec85)
        # Strictly ZERO embedded ground truth in blind HTML! Post-reveal trajectories
        # must be loaded externally via `#reveal-loader` / `window.__w3v3LoadReveal(...)`.
        scenarios.append(
            {
                "key": "rollout85_demo",
                "source_tag": "85 帧物理轨迹合成消费示例（盲态零内嵌真值；支持外部加载揭示 JSON）",
                "title": "85 帧轨迹 · 物理预测消费示例",
                "subtitle": "消费 85 帧物理坐标预测轨迹（0→1.40 s）；盲态 HTML 不内嵌任何实测真值，可点击「加载揭示真值 JSON」在揭示后叠加外部实测轨迹",
                "wall_m": 0.90,
                "goal_cam_m": 0.46,
                "tol_m": 0.085,
                "cv_obs": to_json_dict(obs85),
                "decision": to_json_dict(dec85),
                "reveal_data": None,
            }
        )

    return scenarios


def _load_cv_summary() -> Dict[str, Any]:
    """Load read-only CV audit & MAE summary if available."""
    out: Dict[str, Any] = {"available": False}
    leak_p = CV_DIR / "no_leak_audit.json"
    mae_p = CV_DIR / "cv_mae_report.json"
    if leak_p.exists() and mae_p.exists():
        leak = json.loads(leak_p.read_text(encoding="utf-8"))
        mae = json.loads(mae_p.read_text(encoding="utf-8"))
        out = {
            "available": True,
            "audit_status": leak["audit_status"],
            "max_abs_pixel_diff": leak["max_abs_pixel_diff"],
            "fov_m": mae.get("calibration_fov_m", [-0.85, 1.20]),
            "clean_mae_mm": mae["subsets"]["clean"]["mae_mm"],
            "noisy_mae_mm": mae["subsets"]["noisy"]["mae_mm"],
            "left_rev_mae_mm": mae["subsets"].get("left_negative_rev", {}).get("mae_mm", 0.0),
            "occlusion_rejection_rate": mae["occlusion_rejection_rate"],
            "oov_rejection_rate": mae.get("out_of_view_rejection_rate", 1.0),
            "false_accept_invalid_count": mae.get("false_accept_invalid_count", 0),
        }
    return out


TEMPLATE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LATENT · 隐界｜开发 3 联调消费端 3D 立体工位（v3.2）</title>
<style>
:root{
  --bg:#080e12;--card:#101a20;--line:#253842;--text:#e8f0ed;--muted:#96adb2;
  --lime:#b6f18e;--cyan:#78dcff;--amber:#ffad60;--coral:#ff7262;--purple:#c4a7ff;--dark:#050a0e;
}
*{box-sizing:border-box}
body{margin:0;background:radial-gradient(circle at 14% 0%,#152832 0%,var(--bg) 56%);color:var(--text);font:13.5px/1.5 'Segoe UI','Microsoft YaHei',system-ui,sans-serif}
main{max-width:1380px;margin:0 auto;padding:15px 2.6vw 32px}
header{display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;padding-bottom:10px;border-bottom:1px solid var(--line)}
.brand{font:700 14.5px Consolas,monospace;letter-spacing:1.6px}.brand em{font-style:normal;color:var(--lime)}
.badges{display:flex;gap:7px;flex-wrap:wrap}
.badge{font:11.3px Consolas,'Microsoft YaHei',monospace;padding:4px 9px;border-radius:999px;border:1px solid var(--line);background:var(--card);color:var(--muted)}
.badge.ok{border-color:#3a6b37;color:var(--lime);background:rgba(182,241,142,0.09)}
.badge.warn{border-color:#7a5832;color:#ffd29d;background:rgba(255,173,96,0.12)}
.badge.blind{border-color:#2a5c72;color:var(--cyan);background:rgba(120,220,255,0.10)}
h1{font-size:clamp(20px,2.4vw,26px);margin:11px 0 4px;font-weight:600}
h1 em{font-style:normal;color:var(--lime)}
.lead{color:var(--muted);margin:0 0 12px;font-size:12.5px;max-width:1180px}
.grid{display:grid;grid-template-columns:minmax(0,1.50fr) minmax(340px,1fr);gap:14px;align-items:start}
.panel{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:13px;min-width:0}
.panel h2{margin:0 0 8px;font-size:14px;display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap}
.toolbar{display:flex;gap:5px;flex-wrap:wrap;align-items:center;margin-bottom:8px}
button,.file-btn{border:1px solid #38505a;background:#18272e;color:var(--text);padding:5px 9px;border-radius:8px;cursor:pointer;font-size:11.8px;transition:.12s;white-space:nowrap;display:inline-flex;align-items:center;gap:4px}
button:hover:not(:disabled),.file-btn:hover{border-color:var(--lime)}
button:disabled{opacity:0.38;cursor:not-allowed;border-color:#2a3940;color:#6c8288}
button.active{border-color:var(--lime);background:#1f3830;color:#fff;font-weight:600}
button.active-v{border-color:var(--cyan);background:#11313d;color:var(--cyan);font-weight:600}
button.active-s{border-color:var(--amber);background:#342617;color:#ffd29d;font-weight:600}
button.cta{background:var(--lime);color:#0f200b;border:0;font-weight:700}
button.reveal-btn{border-color:#5a4d8a;background:#221b38;color:#dfd0ff;font-weight:600}
button.reveal-btn.revealed{border-color:var(--lime);background:#1d352a;color:var(--lime)}
.canvas-wrap{position:relative;border-radius:12px;overflow:hidden;border:1px solid #2b424c;background:radial-gradient(circle at 50% 30%,#10202a 0%,var(--dark) 75%)}
#ws3-canvas{display:block;width:100%;height:440px;cursor:grab;touch-action:none}
#ws3-canvas:active{cursor:grabbing}
.zoom-hud{position:absolute;right:10px;bottom:10px;display:flex;gap:5px;align-items:center;background:rgba(8,14,19,0.86);border:1px solid #2f4754;border-radius:9px;padding:5px 7px}
.zoom-hud button{padding:3px 8px;font:700 12px Consolas,monospace;border-radius:6px}
.zoom-pill{font:700 11.5px Consolas,monospace;color:var(--cyan);min-width:44px;text-align:center}
.hint-hud{position:absolute;left:10px;bottom:10px;font:11px Consolas,'Microsoft YaHei',monospace;color:#8ba7ae;background:rgba(8,14,19,0.78);border:1px solid #233742;border-radius:7px;padding:4px 8px;pointer-events:none}
#act-canvas{display:block;width:100%;height:184px;background:#091116;border:1px solid #263943;border-radius:10px;margin-top:6px}
.status-banner{display:flex;justify-content:space-between;align-items:center;gap:8px;padding:10px 12px;border-radius:10px;border:1px solid var(--line);margin-bottom:8px;font-weight:700}
.status-banner.execute{border-color:#3a6b37;background:rgba(182,241,142,0.12);color:var(--lime)}
.status-banner.probe{border-color:#7a5832;background:rgba(255,173,96,0.13);color:var(--amber)}
.status-banner.abstain-lock{border-color:#8a352c;background:rgba(255,114,98,0.16);color:var(--coral)}
.status-banner.abstain-nobudget{border-color:#7a6032;background:rgba(255,196,96,0.13);color:#ffd580}
.status-banner.abstain-unresolved{border-color:#5a4d8a;background:rgba(196,167,255,0.14);color:var(--purple)}
.guard-alert{display:none;padding:8px 10px;border-radius:9px;border:1px solid #a83c32;background:rgba(255,90,78,0.18);color:#ffb4ac;font:11.8px Consolas,'Microsoft YaHei',monospace;margin-bottom:8px}
.guard-alert.show{display:block}
.action-controls{display:flex;gap:6px;flex-wrap:wrap;margin-bottom:8px}
.kv{display:grid;grid-template-columns:auto 1fr;gap:5px 8px;font:11.5px Consolas,'Microsoft YaHei',monospace;margin-top:8px;background:#0d161b;border:1px solid #243640;border-radius:9px;padding:9px 10px}
.kv span{color:var(--muted)}.kv b{color:var(--text);text-align:right;word-break:break-word}
.post-grid{display:grid;grid-template-columns:repeat(5,1fr);gap:5px;margin-top:8px}
.pbar{background:#0b1216;border:1px solid #20313a;border-radius:6px;padding:4px 5px;font:10.5px Consolas,monospace}
.pbar .fill{height:5px;border-radius:2px;margin-top:3px;background:var(--cyan)}
.voi-box{margin-top:8px;background:#0d161b;border:1px solid #243640;border-radius:9px;padding:8px 10px;font:11.5px Consolas,'Microsoft YaHei',monospace}
.legend-strip{display:flex;gap:12px;flex-wrap:wrap;font:11px Consolas,'Microsoft YaHei',monospace;color:var(--muted);margin-top:6px}
.legend-strip i{display:inline-block;width:12px;height:3px;vertical-align:middle;margin-right:4px;border-radius:2px}
.cv-strip{display:grid;grid-template-columns:repeat(auto-fit,minmax(168px,1fr));gap:8px;margin-top:12px}
.cv-card{background:#0d161b;border:1px solid #253842;border-radius:9px;padding:8px 10px;font:11.5px Consolas,'Microsoft YaHei',monospace}
.cv-card small{display:block;color:var(--muted);font-size:10.8px}
.cv-card b{font-size:13.2px;color:var(--lime)}
footer{margin-top:14px;padding-top:10px;border-top:1px solid var(--line);font-size:11.3px;color:var(--muted);display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px}
@media(max-width:1040px){.grid{grid-template-columns:1fr}#ws3-canvas{height:360px}}
</style>
</head>
<body>
<main>
<header>
  <div class="brand"><em>◒</em> LATENT &nbsp;·&nbsp; DEV 3 <em>3D INTEGRATION CONSUMER</em> v3.2</div>
  <div class="badges">
    <span class="badge ok">● 契约：latent-interface-v1.0（121 档轴 0.6–5.5 N·s）</span>
    <span class="badge blind" id="blind-badge">● 盲态隔离中（揭示前隐藏真实物理参数与落点）</span>
  </div>
</header>

<h1>3D 机械臂联调工位：<em>四态决策消费端</em>、121 档动作轴与盲态/揭示隔离</h1>
<p class="lead">
  严格消费 <code>integration/examples.json</code>（<code>u41 / v59 / k26 / m38</code>）与真实 <code>AgentDecision</code> / 85 帧物理 <code>RolloutResult</code>。
  盲态禁止显示真实倾角、相机偏移虚影、真实落点与组别标识；对 <code>alarm_locked=true</code> 同时拒收 <code>probe</code> 与 <code>execute</code> 异常消息。
</p>

<div class="grid">
  <section class="panel">
    <h2>
      <span>3D 光学实验台与机械臂实体视图（宽视野 −0.85 ~ +1.20 m）</span>
      <span class="toolbar" style="margin:0">
        <button type="button" id="v-iso" class="active-v">3/4 立体</button>
        <button type="button" id="v-close">机械臂特写</button>
        <button type="button" id="v-side">正侧视</button>
        <button type="button" id="v-top">顶置 CV 俯视</button>
        <button type="button" id="btn-fov" class="active-s">强立体 FOV</button>
        <button type="button" id="btn-wobble">视差微摆</button>
        <button type="button" id="btn-anaglyph">红青 3D</button>
      </span>
    </h2>
    <div class="toolbar" id="preset-bar"></div>

    <div class="canvas-wrap">
      <canvas id="ws3-canvas"></canvas>
      <div class="hint-hud">左键旋转 · 滚轮缩放 · 右键/Shift平移 · 双击复位</div>
      <div class="zoom-hud">
        <button type="button" id="btn-zoom-out" title="缩小">−</button>
        <span class="zoom-pill" id="zoom-val">100%</span>
        <button type="button" id="btn-zoom-in" title="放大">＋</button>
        <button type="button" id="btn-zoom-reset" title="重置视角与缩放">复位</button>
      </div>
    </div>

    <div class="legend-strip">
      <span><i style="background:#78dcff"></i>估计/预测轨迹线（物理坐标）</span>
      <span><i style="background:rgba(182,241,142,0.55);height:8px"></i>目标公差区间（相机坐标）</span>
      <span id="legend-actual" style="display:none"><i style="background:#3dff9e"></i>揭示后实测物理轨迹与落点</span>
      <span id="legend-source" style="margin-left:auto;color:#78dcff"></span>
    </div>

    <div class="toolbar" style="margin-top:8px;justify-content:space-between">
      <span id="sc-sub" style="font-size:12px;color:var(--muted)"></span>
      <span class="toolbar" style="margin:0">
        <label class="file-btn" title="加载任意符合 interface_v1 的 AgentDecision 或 85 帧轨迹 JSON">
          加载决策 JSON
          <input type="file" id="json-loader" accept=".json" style="display:none">
        </label>
        <label class="file-btn" title="仅在揭示阶段加载独立导出的实测物理轨迹 JSON（含 times_s / x_m 或 actual_x_m）">
          加载揭示真值 JSON
          <input type="file" id="reveal-loader" accept=".json" style="display:none">
        </label>
        <button type="button" id="btn-reveal" class="reveal-btn" disabled>盲态（未加载揭示真值）</button>
        <button type="button" id="btn-play" class="cta">暂停动画</button>
      </span>
    </div>
  </section>

  <section class="panel">
    <h2><span>AgentDecision 实时决策与可行动作集面板</span></h2>
    <div id="guard-alert" class="guard-alert"></div>
    <div id="status-banner" class="status-banner execute">
      <span id="status-title">EXECUTE · 可靠执行</span>
      <span id="status-budget">已用预算 0 / 2</span>
    </div>

    <div class="action-controls">
      <button type="button" id="btn-exec-act">触发终局执行（execute）</button>
      <button type="button" id="btn-probe-act">触发主动探针（probe）</button>
      <button type="button" id="btn-abstain-act">确认安全拒答（abstain）</button>
    </div>

    <div style="font-size:12px;color:#d6e7e5;font-weight:600">可行动作集区间（全队统一 121 档冲量轴 0.6 – 5.5 N·s）</div>
    <canvas id="act-canvas" width="520" height="190"></canvas>

    <div class="kv" id="kv-box"></div>

    <div style="font-size:11.8px;color:#d6e7e5;margin-top:9px;font-weight:600">阶段一假设族后验（Stage1Diagnosis.family_probs）</div>
    <div class="post-grid" id="post-grid"></div>

    <div class="voi-box" id="voi-box"></div>
  </section>
</div>

<div class="cv-strip" id="cv-strip"></div>

<footer>
  <span>HIDDEN WORLD · 隐界｜开发 3（宽视野 CV + 合规 3D 联调消费端 v3.2）｜零外链离线单文件</span>
  <span>严守 main 分支 v0.2.1 冻结边界 · 冲量轴：0.6–5.5 N·s (121档) · 接口：contracts/interface_v1.py</span>
</footer>
</main>

<script>
const SCENARIOS = __SCENARIOS_JSON__;
const CV_SUMMARY = __CV_SUMMARY_JSON__;

const view = {
  yaw: -0.62, pitch: 0.42, zoom: 1.05, panX: 0, panY: 0,
  strongFov: true, wobble: false, anaglyph: false,
  dragMode: null, lx: 0, ly: 0
};
let curIdx = 0;
let animT = 0.0;
let playing = true;
let revealed = false;
let lastGuardError = null;
let lastTs = 0;
let wallClock = 0;

const wsCanvas = document.getElementById('ws3-canvas');
const wsCtx = wsCanvas.getContext('2d');
const actCanvas = document.getElementById('act-canvas');
const actCtx = actCanvas.getContext('2d');
const zoomValEl = document.getElementById('zoom-val');

function clampZoom(z) { return Math.max(0.45, Math.min(3.50, z)); }
function updateZoomLabel() { zoomValEl.textContent = Math.round(view.zoom * 100) + '%'; }

// Runtime contract guard: rejects alarm_locked=true with EITHER probe OR execute!
function validateUiDecision(dec) {
  if (!dec || typeof dec !== 'object') return '无效决策对象';
  if (dec.schema_version !== 'latent-interface-v1.0') return `契约版本不匹配: ${dec.schema_version}`;
  const s1 = dec.stage1 || {};
  if (s1.alarm_locked === true && (dec.decision_type === 'probe' || dec.decision_type === 'execute')) {
    return `安全拦截：alarm_locked=true 时严禁 ${dec.decision_type}（已拒收异常消息）`;
  }
  if (dec.budget_used > dec.budget_max) {
    return `预算超限：budget_used(${dec.budget_used}) > budget_max(${dec.budget_max})`;
  }
  if (dec.decision_type === 'probe' && dec.budget_used >= dec.budget_max) {
    return `无可用预算时禁止 probe（${dec.budget_used}/${dec.budget_max}）`;
  }
  return null;
}

function classifyAbstain(dec) {
  const s1 = dec.stage1 || {};
  if (s1.alarm_locked === true) {
    return {
      cls: 'abstain-lock',
      title: 'ABSTAIN · 锁警安全拒答（alarm_locked=true）',
      note: '阶段一锁警已锁定：禁止一切探针与执行操作'
    };
  }
  const r = String(dec.abstain_reason || dec.stop_reason || s1.reason || '').toLowerCase();
  if (r.includes('no_budget') || (dec.budget_max === 0) || (dec.budget_used >= dec.budget_max)) {
    return {
      cls: 'abstain-nobudget',
      title: 'ABSTAIN · 无预算/证据不足拒答（非锁警）',
      note: '无可用预算且候选动作集冲突（alarm_locked=false，非传感器故障）'
    };
  }
  if (r.includes('unresolved') || s1.status === 'suspect') {
    return {
      cls: 'abstain-unresolved',
      title: 'ABSTAIN · 来源冲突未决拒答（unresolved，非锁警）',
      note: '候选来源存在冲突且未达到可靠执行门槛（alarm_locked=false）'
    };
  }
  return {
    cls: 'abstain-nobudget',
    title: 'ABSTAIN · 风险受控拒答（非锁警）',
    note: dec.abstain_reason || '证据不足以安全执行'
  };
}

function setView(name) {
  ['v-iso', 'v-close', 'v-side', 'v-top'].forEach(id => document.getElementById(id).classList.remove('active-v'));
  if (document.getElementById('v-' + name)) document.getElementById('v-' + name).classList.add('active-v');
  view.panX = 0; view.panY = 0;
  if (name === 'iso')   { view.yaw = -0.62; view.pitch = 0.42; view.zoom = 1.05; }
  if (name === 'close') { view.yaw = -0.45; view.pitch = 0.30; view.zoom = 1.75; view.panX = 110; view.panY = 25; }
  if (name === 'side')  { view.yaw = 0.0;   view.pitch = 0.12; view.zoom = 1.15; }
  if (name === 'top')   { view.yaw = 0.0;   view.pitch = 1.48; view.zoom = 1.12; }
  updateZoomLabel();
}
document.getElementById('v-iso').onclick = () => setView('iso');
document.getElementById('v-close').onclick = () => setView('close');
document.getElementById('v-side').onclick = () => setView('side');
document.getElementById('v-top').onclick = () => setView('top');
document.getElementById('btn-zoom-in').onclick = () => { view.zoom = clampZoom(view.zoom * 1.18); updateZoomLabel(); };
document.getElementById('btn-zoom-out').onclick = () => { view.zoom = clampZoom(view.zoom / 1.18); updateZoomLabel(); };
document.getElementById('btn-zoom-reset').onclick = () => setView('iso');
document.getElementById('btn-fov').onclick = function() { view.strongFov = !view.strongFov; this.classList.toggle('active-s', view.strongFov); };
document.getElementById('btn-wobble').onclick = function() { view.wobble = !view.wobble; this.classList.toggle('active-s', view.wobble); };
document.getElementById('btn-anaglyph').onclick = function() { view.anaglyph = !view.anaglyph; this.classList.toggle('active-s', view.anaglyph); };

wsCanvas.addEventListener('contextmenu', e => e.preventDefault());
wsCanvas.addEventListener('pointerdown', e => {
  view.dragMode = (e.button === 2 || e.shiftKey) ? 'pan' : 'orbit';
  view.lx = e.clientX; view.ly = e.clientY;
  wsCanvas.setPointerCapture(e.pointerId);
});
wsCanvas.addEventListener('pointermove', e => {
  if (!view.dragMode) return;
  const dx = e.clientX - view.lx, dy = e.clientY - view.ly;
  if (view.dragMode === 'orbit') {
    view.yaw += dx * 0.0075;
    view.pitch = Math.max(0.05, Math.min(1.52, view.pitch + dy * 0.0075));
  } else { view.panX += dx; view.panY += dy; }
  view.lx = e.clientX; view.ly = e.clientY;
});
wsCanvas.addEventListener('pointerup', () => { view.dragMode = null; });
wsCanvas.addEventListener('dblclick', () => setView('iso'));
wsCanvas.addEventListener('wheel', e => {
  e.preventDefault();
  view.zoom = clampZoom(view.zoom * Math.exp(-e.deltaY * 0.0012));
  updateZoomLabel();
}, { passive: false });

document.getElementById('btn-play').onclick = () => {
  playing = !playing;
  document.getElementById('btn-play').textContent = playing ? '暂停动画' : '继续播放';
};

document.getElementById('btn-reveal').onclick = () => {
  const sc = SCENARIOS[curIdx];
  if (!sc.reveal_data) return;
  revealed = !revealed;
  updateRevealUI(sc);
  render3D(sc);
};

function updateRevealUI(sc) {
  const btn = document.getElementById('btn-reveal');
  const badge = document.getElementById('blind-badge');
  const leg = document.getElementById('legend-actual');
  if (!sc.reveal_data) {
    btn.disabled = true;
    btn.classList.remove('revealed');
    btn.textContent = '盲态（本回合无揭示真值）';
    badge.textContent = '● 盲态隔离中（揭示前隐藏真实物理参数与落点）';
    leg.style.display = 'none';
  } else {
    btn.disabled = false;
    btn.classList.toggle('revealed', revealed);
    btn.textContent = revealed ? '已揭示实测（点击恢复盲态）' : '揭示实测真值与落点';
    badge.textContent = revealed
      ? '▲ 已揭示：叠加实测物理轨迹（与预测线区分标注）'
      : '● 盲态隔离中（揭示前隐藏真实物理参数与落点）';
    leg.style.display = revealed ? 'inline' : 'none';
  }
}

// --- 3D Vector & Lighting Utilities ---
function hexToRgb(hex) {
  const n = parseInt(hex.replace('#', ''), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}
function vSub(a, b) { return [a[0]-b[0], a[1]-b[1], a[2]-b[2]]; }
function vCross(a, b) { return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]; }
function vNorm(a) { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0]/l, a[1]/l, a[2]/l]; }
function vDot(a, b) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }

const L_KEY = vNorm([-0.45, -0.58, 0.68]);
const L_RIM = vNorm([0.65, 0.55, 0.52]);

function shadeHex(hex, normal, alpha = 1.0, emissive = 0.0) {
  const [r, g, b] = hexToRgb(hex);
  const lum = Math.min(1.42, 0.36 + 0.72 * Math.max(0, vDot(normal, L_KEY)) + 0.35 * Math.max(0, vDot(normal, L_RIM)) + emissive);
  const rr = Math.min(255, Math.round(r * lum)), gg = Math.min(255, Math.round(g * lum)), bb = Math.min(255, Math.round(b * lum));
  return alpha < 0.999 ? `rgba(${rr},${gg},${bb},${alpha.toFixed(3)})` : `rgb(${rr},${gg},${bb})`;
}

// Wide-FOV physical meters [-0.85..+1.20] -> world units centered at x=0.175 m
function xmToW(xm) { return (xm - 0.175) * 1.48; }

function makeProjector(W, H, eyeOffsetYaw = 0) {
  const wobbleYaw = view.wobble ? Math.sin(wallClock * 1.8) * 0.095 : 0;
  const yaw = view.yaw + wobbleYaw + eyeOffsetYaw;
  const pitch = view.pitch;
  const cy = Math.cos(yaw), sy = Math.sin(yaw);
  const cp = Math.cos(pitch), sp = Math.sin(pitch);
  const camDist = view.strongFov ? 3.25 : 5.20;
  const focal = (view.strongFov ? 0.96 : 1.48) * Math.min(W, H) * view.zoom;
  return function(p) {
    const x1 = p[0] * cy - p[1] * sy;
    const y1 = p[0] * sy + p[1] * cy;
    const y2 = y1 * cp - p[2] * sp;
    const z2 = y1 * sp + p[2] * cp;
    const depth = camDist + y2;
    const s = focal / Math.max(0.35, depth);
    return { sx: W * 0.50 + view.panX + x1 * s, sy: H * 0.56 + view.panY - z2 * s, depth, s };
  };
}

function createMeshCollector(projFn) {
  const items = [];
  function addQuad(p0, p1, p2, p3, hex, opts = {}) {
    const a = projFn(p0), b = projFn(p1), c = projFn(p2), d = projFn(p3);
    if (a.depth < 0.35 && b.depth < 0.35 && c.depth < 0.35 && d.depth < 0.35) return;
    const n = vNorm(vCross(vSub(p1, p0), vSub(p2, p0)));
    items.push({
      kind: 'poly', depth: (a.depth + b.depth + c.depth + d.depth) * 0.25 + (opts.depthBias || 0),
      pts: [a, b, c, d], fill: opts.rawFill || shadeHex(hex, n, opts.alpha ?? 1.0, opts.emissive ?? 0.0),
      stroke: opts.stroke || null, lw: opts.lw || 0.8
    });
  }
  function addBox(cx, cy, cz, sx, sy, sz, hex, opts = {}) {
    const hx = sx * 0.5, hy = sy * 0.5, hz = sz * 0.5;
    const raw = [
      [cx-hx, cy-hy, cz-hz], [cx+hx, cy-hy, cz-hz], [cx+hx, cy+hy, cz-hz], [cx-hx, cy+hy, cz-hz],
      [cx-hx, cy-hy, cz+hz], [cx+hx, cy-hy, cz+hz], [cx+hx, cy+hy, cz+hz], [cx-hx, cy+hy, cz+hz]
    ];
    [[4,5,6,7],[0,3,2,1],[0,1,5,4],[2,3,7,6],[1,2,6,5],[3,0,4,7]].forEach(f =>
      addQuad(raw[f[0]], raw[f[1]], raw[f[2]], raw[f[3]], hex, opts)
    );
  }
  function addCylZ(cx, cy, cz, r, h, hex, segs = 14, opts = {}) {
    const hz = h * 0.5, topPts = [], botPts = [];
    for (let i = 0; i < segs; i++) {
      const a = (i / segs) * Math.PI * 2;
      const x = cx + Math.cos(a) * r, y = cy + Math.sin(a) * r;
      topPts.push([x, y, cz + hz]); botPts.push([x, y, cz - hz]);
    }
    for (let i = 0; i < segs; i++) {
      const j = (i + 1) % segs;
      addQuad(botPts[i], botPts[j], topPts[j], topPts[i], hex, opts);
    }
    const projTop = topPts.map(projFn);
    const avgD = projTop.reduce((s, p) => s + p.depth, 0) / segs + (opts.depthBias || 0) - 0.002;
    items.push({
      kind: 'poly', depth: avgD, pts: projTop,
      fill: shadeHex(opts.topHex || hex, [0, 0, 1], opts.alpha ?? 1.0, (opts.emissive ?? 0) + 0.12),
      stroke: opts.stroke || null, lw: opts.lw || 0.9
    });
  }
  function addRod(pA, pB, radius, hex, opts = {}) {
    const dir = vSub(pB, pA), len = Math.hypot(dir[0], dir[1], dir[2]);
    if (len < 1e-5) return;
    const u = [dir[0]/len, dir[1]/len, dir[2]/len];
    const up = Math.abs(u[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0];
    const s1 = vNorm(vCross(u, up)), s2 = vNorm(vCross(u, s1));
    const aPts = [], bPts = [];
    for (let i = 0; i < 6; i++) {
      const ang = (i / 6) * Math.PI * 2, ca = Math.cos(ang) * radius, sa = Math.sin(ang) * radius;
      const off = [s1[0]*ca + s2[0]*sa, s1[1]*ca + s2[1]*sa, s1[2]*ca + s2[2]*sa];
      aPts.push([pA[0]+off[0], pA[1]+off[1], pA[2]+off[2]]);
      bPts.push([pB[0]+off[0], pB[1]+off[1], pB[2]+off[2]]);
    }
    for (let i = 0; i < 6; i++) { const j = (i + 1) % 6; addQuad(aPts[i], aPts[j], bPts[j], bPts[i], hex, opts); }
  }
  function addLine(pA, pB, stroke, lw = 1.4, dash = null, depthBias = 0) {
    const a = projFn(pA), b = projFn(pB);
    items.push({ kind: 'line', depth: (a.depth + b.depth) * 0.5 + depthBias, a, b, stroke, lw, dash });
  }
  function addLabel(p, text, color, bg = 'rgba(7,13,18,0.88)') {
    items.push({ kind: 'label', depth: -999, p: projFn(p), text, color, bg });
  }
  function flush(ctx, tintMode = null) {
    items.sort((a, b) => b.depth - a.depth);
    for (const it of items) {
      if (it.kind === 'poly') {
        ctx.beginPath();
        it.pts.forEach((p, i) => i === 0 ? ctx.moveTo(p.sx, p.sy) : ctx.lineTo(p.sx, p.sy));
        ctx.closePath(); ctx.fillStyle = it.fill; ctx.fill();
        if (it.stroke) { ctx.strokeStyle = it.stroke; ctx.lineWidth = it.lw; ctx.stroke(); }
      } else if (it.kind === 'line') {
        ctx.save(); if (it.dash) ctx.setLineDash(it.dash);
        ctx.strokeStyle = it.stroke; ctx.lineWidth = it.lw;
        ctx.beginPath(); ctx.moveTo(it.a.sx, it.a.sy); ctx.lineTo(it.b.sx, it.b.sy); ctx.stroke();
        ctx.restore();
      } else if (it.kind === 'label' && !tintMode) {
        ctx.save();
        ctx.font = '700 10.5px Consolas, "Microsoft YaHei", monospace';
        const tw = ctx.measureText(it.text).width + 10;
        ctx.fillStyle = it.bg; ctx.fillRect(it.p.sx - tw * 0.5, it.p.sy - 9, tw, 17);
        ctx.strokeStyle = it.color; ctx.lineWidth = 0.9; ctx.strokeRect(it.p.sx - tw * 0.5, it.p.sy - 9, tw, 17);
        ctx.fillStyle = it.color; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
        ctx.fillText(it.text, it.p.sx, it.p.sy);
        ctx.restore();
      }
    }
  }
  return { addQuad, addBox, addCylZ, addRod, addLine, addLabel, flush };
}

function buildScenePass(ctx, W, H, sc, eyeOffsetYaw = 0, tintMode = null) {
  const proj = makeProjector(W, H, eyeOffsetYaw);
  const M = createMeshCollector(proj);
  const dec = sc.decision;
  const floorZ = -0.68;

  // 1. Studio Floor Grid & Shadow (Strictly 0-deg neutral bench in blind mode; NEVER leaks true tilt_deg!)
  for (let gx = -2.2; gx <= 2.21; gx += 0.36) M.addLine([gx, -1.25, floorZ], [gx, 1.25, floorZ], 'rgba(80,126,148,0.16)', 1.0, null, 0.2);
  for (let gy = -1.2; gy <= 1.21; gy += 0.36) M.addLine([-2.2, gy, floorZ], [2.2, gy, floorZ], 'rgba(80,126,148,0.16)', 1.0, null, 0.2);
  M.addQuad([-1.82, -0.72, floorZ + 0.004], [1.82, -0.72, floorZ + 0.004], [1.82, 0.72, floorZ + 0.004], [-1.82, 0.72, floorZ + 0.004], '#000000', { rawFill: 'rgba(2,5,8,0.58)', depthBias: 0.15 });

  // 2. 4-Legged Anti-Vibration Frame
  [[-1.56, -0.52], [1.56, -0.52], [1.56, 0.52], [-1.56, 0.52]].forEach(([lx, ly]) => {
    M.addBox(lx, ly, -0.38, 0.11, 0.11, 0.56, '#2a3740', { stroke: '#192228' });
    M.addCylZ(lx, ly, floorZ + 0.025, 0.075, 0.05, '#182127', 10);
  });
  M.addBox(0, -0.52, -0.54, 3.12, 0.06, 0.06, '#243139');
  M.addBox(0,  0.52, -0.54, 3.12, 0.06, 0.06, '#243139');

  // 3. Optical Bench + Wide-FOV Track Bed [-0.85 .. +1.20 m] + Twin Titanium Rails
  M.addBox(0.0, 0.0, -0.075, 3.46, 1.24, 0.15, '#1b2933', { stroke: '#354d5c', lw: 0.9 });
  M.addBox(0.0, 0.0, 0.006, 3.32, 1.12, 0.014, '#142028', { stroke: '#293d4a', lw: 0.6 });
  M.addBox(0.0, 0.0, 0.018, 3.20, 0.44, 0.018, '#1d2d37', { stroke: '#344c59', lw: 0.6 });
  M.addBox(0.0, -0.24, 0.044, 3.20, 0.048, 0.052, '#8ca2ac', { stroke: '#556973', lw: 0.7 });
  M.addBox(0.0,  0.24, 0.044, 3.20, 0.048, 0.052, '#8ca2ac', { stroke: '#556973', lw: 0.7 });

  for (let dm = -8; dm <= 12; dm += 2) {
    const wx = xmToW(dm * 0.1);
    if (wx < -1.55 || wx > 1.55) continue;
    const isZero = dm === 0;
    M.addLine([wx, -0.27, 0.072], [wx, isZero ? -0.44 : -0.37, 0.072], isZero ? '#78dcff' : '#9bb3bc', isZero ? 2.2 : 1.1, null, -0.01);
  }

  // 4. Target Tolerance Band (Camera-frame goal_cam_m ± tol_m)
  const gMin = xmToW(sc.goal_cam_m - sc.tol_m), gMax = xmToW(sc.goal_cam_m + sc.tol_m);
  M.addBox((gMin + gMax) * 0.5, 0, 0.045, gMax - gMin, 0.40, 0.042, '#b6f18e', { alpha: 0.22, stroke: '#b6f18e', lw: 1.1, emissive: 0.28 });
  M.addLabel([(gMin + gMax) * 0.5, -0.30, 0.16], `目标区 ${sc.goal_cam_m.toFixed(2)}±${sc.tol_m.toFixed(3)} m`, '#b6f18e');

  // 5. Pneumatic Bumper Gate
  const hasWall = sc.wall_m !== null && sc.wall_m !== undefined;
  const wallX = xmToW(hasWall ? sc.wall_m : 0.90);
  const gateZ = hasWall ? 0.095 : 0.46;
  M.addBox(wallX + 0.04, -0.30, 0.34, 0.06, 0.06, 0.66, '#6e828c', { stroke: '#44555e' });
  M.addBox(wallX + 0.04,  0.30, 0.34, 0.06, 0.06, 0.66, '#6e828c', { stroke: '#44555e' });
  M.addBox(wallX + 0.04,  0.00, 0.66, 0.08, 0.68, 0.07, '#4c5f69', { stroke: '#2c3a42' });
  M.addCylZ(wallX + 0.02, 0, (0.64 + gateZ) * 0.5, 0.022, Math.max(0.06, 0.64 - gateZ), '#b0c4cc', 8);
  M.addBox(wallX, 0, gateZ, 0.085, 0.44, 0.13, hasWall ? '#ff8c42' : '#40545e', { stroke: hasWall ? '#ffd29d' : '#657e8a', emissive: hasWall ? 0.18 : 0 });

  // 6. Overhead Aluminum Gantry + Nominal Cyan Camera ONLY (NEVER draws hidden cam_bias_m ghost in blind mode!)
  const gx = xmToW(0.175);
  M.addBox(gx, -0.56, 0.52, 0.07, 0.07, 1.04, '#3a4b55', { stroke: '#223038' });
  M.addBox(gx,  0.56, 0.52, 0.07, 0.07, 1.04, '#3a4b55', { stroke: '#223038' });
  M.addBox(gx,  0.00, 1.03, 0.08, 1.20, 0.07, '#495d68', { stroke: '#28363f' });
  M.addBox(gx, 0.0, 0.94, 0.18, 0.14, 0.11, '#2a414c', { stroke: '#78dcff', lw: 1.0 });
  M.addCylZ(gx, 0.0, 0.86, 0.045, 0.07, '#78dcff', 12, { emissive: 0.35 });
  const camOrigin = [gx, 0.0, 0.84];
  [[-1.50, -0.22, 0.02], [1.50, -0.22, 0.02], [1.50, 0.22, 0.02], [-1.50, 0.22, 0.02]].forEach(fc =>
    M.addLine(camOrigin, fc, 'rgba(120,220,255,0.20)', 1.0, [4, 4])
  );

  // 7. Predicted Rollout Trajectory (Physical Coords) + Optional Probe Target + Post-Reveal Actual Overlay
  let curPuckX = 0.0;
  const hasRollout = dec.rollout && dec.rollout.x_mean_m && dec.rollout.x_mean_m.length > 1;
  if (hasRollout) {
    const xs = dec.rollout.x_mean_m;
    const ss = dec.rollout.x_std_m;
    const n = xs.length;
    const step = n > 24 ? 2 : 1;
    const trajCol = dec.decision_type === 'probe' ? '#ffad60' : '#78dcff';
    for (let i = 0; i < n - 1; i += step) {
      const nxt = Math.min(n - 1, i + step);
      M.addLine([xmToW(xs[i]), 0, 0.088], [xmToW(xs[nxt]), 0, 0.088], trajCol, 2.4, [6, 4], -0.02);
      const w0 = xmToW(xs[i]), w1 = xmToW(xs[nxt]);
      const e0 = Math.max(0.018, ss[i] * 1.8), e1 = Math.max(0.018, ss[nxt] * 1.8);
      M.addQuad([w0, -e0, 0.056], [w1, -e1, 0.056], [w1, e1, 0.056], [w0, e0, 0.056], trajCol, { alpha: 0.16, depthBias: -0.01 });
    }
    const posF = animT * (n - 1);
    const i0 = Math.min(n - 2, Math.floor(posF));
    curPuckX = xs[i0] * (1 - (posF - i0)) + xs[i0 + 1] * (posF - i0);
  } else if (dec.decision_type === 'probe' && dec.next_probe) {
    const tgt = dec.next_probe.target_x_m;
    M.addLine([xmToW(0.0), 0, 0.09], [xmToW(tgt), 0, 0.09], '#ffad60', 2.4, [5, 4], -0.02);
    M.addCylZ(xmToW(tgt), 0, 0.045, 0.075, 0.02, '#ffad60', 12, { alpha: 0.55, emissive: 0.35 });
    M.addLabel([xmToW(tgt), 0, 0.20], `探针目标 ${dec.next_probe.probe_id} (${tgt.toFixed(2)} m)`, '#ffad60');
    curPuckX = tgt * Math.min(1.0, animT * 1.25);
  }

  // Strictly post-reveal ONLY actual physical trajectory & landing marker
  if (revealed && sc.reveal_data && sc.reveal_data.actual_x_m && sc.reveal_data.actual_x_m.length > 1) {
    const axs = sc.reveal_data.actual_x_m;
    const step = axs.length > 24 ? 2 : 1;
    for (let i = 0; i < axs.length - 1; i += step) {
      const nxt = Math.min(axs.length - 1, i + step);
      M.addLine([xmToW(axs[i]), 0.05, 0.105], [xmToW(axs[nxt]), 0.05, 0.105], '#3dff9e', 2.6, null, -0.03);
    }
    const endX = sc.reveal_data.x_end_m;
    M.addCylZ(xmToW(endX), 0.05, 0.09, 0.045, 0.11, '#3dff9e', 10, { emissive: 0.45 });
    M.addLabel([xmToW(endX), 0.24, 0.24], `实测落点 ${endX.toFixed(3)} m (${sc.reveal_data.hit ? '命中' : '未中'})`, '#3dff9e');
  }

  // 8. 5-Link Industrial Robot Arm (frozen on abstain)
  const isAbstain = dec.decision_type === 'abstain';
  const strikePhase = isAbstain ? 0.0 : Math.min(1.0, animT * 3.8);
  const dirSign = (dec.decision_type === 'probe' && dec.next_probe && dec.next_probe.impulse_ns < 0) ? -1 : 1;
  const paddleX = xmToW(-0.08 + (isAbstain ? 0.0 : 0.08 * dirSign * Math.sin(Math.min(1, strikePhase) * Math.PI)));
  const armBaseX = xmToW(-0.72);
  M.addCylZ(armBaseX, 0, 0.09, 0.15, 0.16, '#32424d', 14, { stroke: '#1d272e' });
  M.addCylZ(armBaseX, 0, 0.22, 0.10, 0.12, '#4b5f6c', 12, { topHex: '#d99546' });
  const midX = (armBaseX + paddleX - 0.10) * 0.5 - 0.06, elZ = 0.52 - Math.abs(paddleX - armBaseX) * 0.08;
  const armCol = isAbstain ? (dec.stage1.alarm_locked ? '#a84740' : '#8a7446') : '#c4d5dc';
  const jointCol = isAbstain ? (dec.stage1.alarm_locked ? '#ff7262' : '#ffd580') : '#d99546';
  M.addRod([armBaseX, -0.055, 0.28], [midX, -0.055, elZ], 0.030, armCol);
  M.addRod([armBaseX,  0.055, 0.28], [midX,  0.055, elZ], 0.030, armCol);
  M.addCylZ(armBaseX, 0, 0.28, 0.062, 0.14, jointCol, 12);
  M.addCylZ(midX, 0, elZ, 0.055, 0.13, jointCol, 12);
  M.addRod([midX, 0, elZ], [paddleX - 0.10, 0, 0.12], 0.034, '#9cb2bc');
  M.addCylZ(paddleX - 0.10, 0, 0.12, 0.040, 0.08, jointCol, 10);
  M.addBox(paddleX - 0.03, 0, 0.082, 0.046, 0.24, 0.10, '#8fa6b0', { stroke: '#d2e4eb' });
  M.addBox(paddleX + 0.002, 0, 0.082, 0.016, 0.22, 0.085, isAbstain ? jointCol : '#ffad60', { emissive: 0.25 });

  // 9. Workpiece Puck
  const pxW = xmToW(curPuckX);
  const puckCol = isAbstain ? jointCol : '#b6f18e';
  M.addCylZ(pxW, 0, 0.029, 0.09, 0.004, '#03070a', 12, { alpha: 0.55 });
  M.addCylZ(pxW, 0, 0.056, 0.078, 0.050, '#445a63', 16, { topHex: puckCol, stroke: '#ffffff', lw: 0.7, emissive: 0.22 });
  M.addLabel([pxW, 0, 0.17], hasRollout ? `预测 x = ${curPuckX.toFixed(3)} m` : (dec.decision_type === 'probe' ? `探针位置 ${curPuckX.toFixed(3)} m` : '待命 x = 0.000 m'), puckCol);

  M.flush(ctx, tintMode);
}

function render3D(sc) {
  const rect = wsCanvas.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const cw = Math.max(320, Math.round(rect.width * dpr));
  const ch = Math.max(240, Math.round(rect.height * dpr));
  if (wsCanvas.width !== cw || wsCanvas.height !== ch) { wsCanvas.width = cw; wsCanvas.height = ch; }
  const W = rect.width, H = rect.height;
  wsCtx.save();
  wsCtx.scale(dpr, dpr);
  wsCtx.clearRect(0, 0, W, H);

  if (view.anaglyph) {
    wsCtx.fillStyle = '#04080c'; wsCtx.fillRect(0, 0, W, H);
    const offL = document.createElement('canvas'); offL.width = W; offL.height = H;
    const offR = document.createElement('canvas'); offR.width = W; offR.height = H;
    buildScenePass(offL.getContext('2d'), W, H, sc, -0.045, 'L');
    buildScenePass(offR.getContext('2d'), W, H, sc,  0.045, 'R');
    const cL = offL.getContext('2d'), cR = offR.getContext('2d');
    cL.globalCompositeOperation = 'multiply'; cL.fillStyle = '#ff2a2a'; cL.fillRect(0, 0, W, H);
    cR.globalCompositeOperation = 'multiply'; cR.fillStyle = '#00f0ff'; cR.fillRect(0, 0, W, H);
    wsCtx.globalCompositeOperation = 'screen'; wsCtx.drawImage(offL, 0, 0); wsCtx.drawImage(offR, 0, 0);
    wsCtx.globalCompositeOperation = 'source-over';
  } else {
    buildScenePass(wsCtx, W, H, sc, 0, null);
  }

  // Strictly blind-safe Top-Left HUD (NO tilt_deg, NO cam_bias_m, NO hidden group label!)
  const dec = sc.decision;
  const hasRollout = dec.rollout && dec.rollout.x_mean_m && dec.rollout.x_mean_m.length > 1;
  wsCtx.fillStyle = 'rgba(7,13,18,0.86)';
  wsCtx.fillRect(12, 12, 372, 88);
  wsCtx.strokeStyle = '#2d4552'; wsCtx.lineWidth = 1; wsCtx.strokeRect(12, 12, 372, 88);
  wsCtx.fillStyle = '#e8f0ed'; wsCtx.font = '700 12px Consolas, "Microsoft YaHei", monospace'; wsCtx.textAlign = 'left';
  wsCtx.fillText(`EPISODE: ${dec.episode_id} | MODE: ${revealed ? 'REVEALED' : 'BLIND'}`, 22, 31);
  wsCtx.fillStyle = sc.cv_obs.valid ? '#78dcff' : '#ffad60';
  const cvTxt = sc.cv_obs.valid && sc.cv_obs.y_hat_m !== null
    ? `CV 相机观测: ${sc.cv_obs.y_hat_m.toFixed(3)} m ± ${(sc.cv_obs.sigma_cv_m*1000).toFixed(1)} mm`
    : `CV 失帧/无效 (${sc.cv_obs.reason}) · 不补零`;
  wsCtx.fillText(cvTxt, 22, 50);
  wsCtx.fillStyle = hasRollout ? '#b6f18e' : '#ffd580';
  wsCtx.fillText(hasRollout ? `物理预测轨迹: ${dec.rollout.times_s.length} 帧 (0→${dec.rollout.times_s[dec.rollout.times_s.length-1].toFixed(2)}s)` : '预测轨迹不可用 (rollout=null)', 22, 69);
  wsCtx.fillStyle = dec.decision_type === 'execute' ? '#b6f18e' : (dec.decision_type === 'probe' ? '#ffad60' : '#ff7262');
  wsCtx.fillText(`DECISION: ${dec.decision_type.toUpperCase()} | BUDGET: ${dec.budget_used}/${dec.budget_max} | LOCK=${dec.stage1.alarm_locked}`, 22, 88);

  wsCtx.restore();
}

function renderActionIntervals(sc) {
  const w = actCanvas.width, h = actCanvas.height;
  actCtx.clearRect(0, 0, w, h);
  actCtx.fillStyle = '#091116'; actCtx.fillRect(0, 0, w, h);

  // Team-unified 121-point impulse axis: [0.6, 5.5] N·s
  const dec = sc.decision;
  const padL = 88, padR = 26, jMin = 0.6, jMax = 5.5;
  const jToX = j => padL + ((Math.max(jMin, Math.min(jMax, j)) - jMin) / (jMax - jMin)) * (w - padL - padR);

  actCtx.strokeStyle = '#2b404b'; actCtx.lineWidth = 1;
  actCtx.beginPath(); actCtx.moveTo(padL, h - 28); actCtx.lineTo(w - padR, h - 28); actCtx.stroke();
  actCtx.fillStyle = '#9ab0b4'; actCtx.font = '10.8px Consolas, monospace';
  [0.6, 1.5, 2.5, 3.5, 4.5, 5.5].forEach(j => {
    const x = jToX(j);
    actCtx.beginPath(); actCtx.moveTo(x, h - 28); actCtx.lineTo(x, h - 22); actCtx.stroke();
    actCtx.fillText(j.toFixed(1), x - 10, h - 9);
  });
  actCtx.fillText('N·s', w - 24, h - 9);

  const ivs = dec.feasible_intervals || [];
  if (ivs.length === 0) {
    const ab = classifyAbstain(dec);
    actCtx.fillStyle = dec.stage1.alarm_locked ? '#ff7262' : '#ffd580';
    actCtx.font = '700 12.5px "Microsoft YaHei", sans-serif';
    actCtx.fillText(ab.title, 28, h * 0.44);
    actCtx.fillStyle = '#9ab0b4'; actCtx.font = '11.5px "Microsoft YaHei", sans-serif';
    actCtx.fillText(ab.note, 28, h * 0.60);
    return;
  }

  if (ivs.length >= 2) {
    const ovL = Math.max(ivs[0].j_min_ns, ivs[1].j_min_ns);
    const ovR = Math.min(ivs[0].j_max_ns, ivs[1].j_max_ns);
    if (ovL <= ovR) {
      actCtx.fillStyle = 'rgba(182,241,142,0.18)';
      actCtx.fillRect(jToX(ovL), 14, Math.max(4, jToX(ovR) - jToX(ovL)), h - 46);
      actCtx.fillStyle = '#b6f18e'; actCtx.font = '700 11px "Microsoft YaHei", sans-serif';
      actCtx.fillText('软交集区', jToX((ovL + ovR) * 0.5) - 22, 26);
    } else {
      const gapL = Math.min(ivs[0].j_max_ns, ivs[1].j_max_ns);
      const gapR = Math.max(ivs[0].j_min_ns, ivs[1].j_min_ns);
      actCtx.fillStyle = 'rgba(255,114,98,0.18)';
      actCtx.fillRect(jToX(gapL), 14, Math.max(4, jToX(gapR) - jToX(gapL)), h - 46);
      actCtx.fillStyle = '#ff7262'; actCtx.font = '700 11px "Microsoft YaHei", sans-serif';
      actCtx.fillText('动作冲突断层!', jToX((gapL + gapR) * 0.5) - 34, 26);
    }
  }

  const colors = ['#78dcff', '#ffad60', '#c4a7ff'];
  ivs.forEach((iv, idx) => {
    const y = 44 + idx * 42;
    const x0 = jToX(iv.j_min_ns), x1 = jToX(iv.j_max_ns);
    actCtx.fillStyle = '#cfe2e4'; actCtx.font = '11px Consolas, monospace';
    actCtx.fillText(iv.label, 8, y + 14);
    actCtx.fillStyle = colors[idx % colors.length];
    actCtx.fillRect(x0, y, Math.max(8, x1 - x0), 20);
    actCtx.fillStyle = '#d8eaec'; actCtx.font = '700 10.5px Consolas, monospace';
    actCtx.fillText(`[${iv.j_min_ns.toFixed(2)},${iv.j_max_ns.toFixed(2)}] w=${iv.posterior_weight.toFixed(2)}`, Math.max(x0 + 10, x1) + 6, y + 14);
  });

  if (dec.final_impulse_ns !== null && dec.final_impulse_ns !== undefined) {
    const xf = jToX(dec.final_impulse_ns);
    actCtx.strokeStyle = '#b6f18e'; actCtx.lineWidth = 2.4;
    actCtx.beginPath(); actCtx.moveTo(xf, 14); actCtx.lineTo(xf, h - 28); actCtx.stroke();
    actCtx.fillStyle = '#b6f18e'; actCtx.font = '700 11px Consolas, monospace';
    actCtx.fillText(`J*=${dec.final_impulse_ns.toFixed(2)}`, xf + 5, h - 34);
  }
}

function showGuardAlert(msg) {
  lastGuardError = msg;
  const el = document.getElementById('guard-alert');
  if (msg) { el.textContent = msg; el.classList.add('show'); }
  else { el.textContent = ''; el.classList.remove('show'); }
}

function selectScenario(idx) {
  // Strictly clear ALL previous episode state on switch (DEV3.md requirement)
  curIdx = idx;
  animT = 0.0;
  revealed = false;
  showGuardAlert(null);

  document.querySelectorAll('#preset-bar button').forEach((b, i) => b.classList.toggle('active', i === idx));
  const sc = SCENARIOS[idx];
  const dec = sc.decision;

  const guardErr = validateUiDecision(dec);
  if (guardErr) showGuardAlert(guardErr);

  document.getElementById('sc-sub').textContent = sc.subtitle;
  document.getElementById('legend-source').textContent = sc.source_tag || '';
  updateRevealUI(sc);

  const banner = document.getElementById('status-banner');
  const titleEl = document.getElementById('status-title');
  const budgetEl = document.getElementById('status-budget');
  const avail = Math.max(0, dec.budget_max - dec.budget_used);
  budgetEl.textContent = `已用预算 ${dec.budget_used} / ${dec.budget_max}（发出前可用 ${avail}）`;

  if (dec.decision_type === 'execute') {
    banner.className = 'status-banner execute';
    titleEl.textContent = `EXECUTE · 可靠执行（J* = ${dec.final_impulse_ns.toFixed(2)} N·s）`;
  } else if (dec.decision_type === 'probe') {
    banner.className = 'status-banner probe';
    titleEl.textContent = `PROBE · 主动探针（${dec.next_probe.probe_id}）`;
  } else {
    const ab = classifyAbstain(dec);
    banner.className = 'status-banner ' + ab.cls;
    titleEl.textContent = ab.title;
  }

  // Enforce button lockouts: when alarm_locked=true, BOTH probe and execute buttons MUST be disabled!
  const btnExec = document.getElementById('btn-exec-act');
  const btnProbe = document.getElementById('btn-probe-act');
  const btnAbst = document.getElementById('btn-abstain-act');
  const locked = dec.stage1.alarm_locked === true;
  btnExec.disabled = locked || dec.decision_type !== 'execute';
  btnProbe.disabled = locked || dec.decision_type !== 'probe' || avail <= 0;
  btnAbst.disabled = dec.decision_type !== 'abstain';

  const hasRollout = dec.rollout && dec.rollout.x_mean_m && dec.rollout.x_mean_m.length > 1;
  const cvText = sc.cv_obs.valid && sc.cv_obs.y_hat_m !== null
    ? `${sc.cv_obs.y_hat_m.toFixed(3)} m（相机坐标，σ=${(sc.cv_obs.sigma_cv_m*1000).toFixed(1)} mm）`
    : `无效/失帧（y_hat_m=null，原因=${sc.cv_obs.reason}，不补零）`;

  const payloadText = dec.decision_type === 'execute'
    ? `终局冲量 J* = ${dec.final_impulse_ns.toFixed(2)} N·s | 目标 ${sc.goal_cam_m.toFixed(2)}±${sc.tol_m.toFixed(3)} m`
    : dec.decision_type === 'probe'
      ? `探针 ${dec.next_probe.probe_id}（J=${dec.next_probe.impulse_ns.toFixed(2)} N·s，目标 ${dec.next_probe.target_x_m.toFixed(2)} m，VoI=${dec.expected_voi !== null ? dec.expected_voi.toFixed(2) : 'N/A'}）`
      : `拒答原因：${dec.abstain_reason}（alarm_locked=${dec.stage1.alarm_locked}）`;

  const kvRows = [
    ['CV 相机观测', cvText],
    ['预测轨迹（物理坐标）', hasRollout ? `可用（${dec.rollout.times_s.length} 帧，末帧 ${dec.rollout.x_mean_m[dec.rollout.x_mean_m.length-1].toFixed(3)} m）` : '预测轨迹不可用'],
    ['最大可行概率 P_feas', `${(dec.max_feas_prob * 100).toFixed(1)}%（交集=${dec.overlap_satisfied ? '满足' : '冲突/不足'}）`],
    ['阶段一诊断', `status=${dec.stage1.status} | alarm_locked=${dec.stage1.alarm_locked} | reason=${dec.stage1.reason}`],
    ['停时出口原因', dec.stop_reason],
    ['本步决策载荷', payloadText]
  ];
  document.getElementById('kv-box').innerHTML = kvRows.map(([k, v]) => `<span>${k}</span><b>${v}</b>`).join('');

  const fams = ['N', 'W', 'S', 'F', 'T'];
  document.getElementById('post-grid').innerHTML = fams.map(f => {
    const p = (dec.stage1.family_probs && dec.stage1.family_probs[f]) || 0;
    return `<div class="pbar">${f}: ${(p*100).toFixed(0)}%<div class="fill" style="width:${(p*100).toFixed(0)}%"></div></div>`;
  }).join('');

  const voiBox = document.getElementById('voi-box');
  if (dec.decision_type === 'probe' && dec.next_probe) {
    voiBox.innerHTML = `<div style="color:#ffd29d;font-weight:700">主动探针详情：${dec.next_probe.probe_id} · ${dec.next_probe.description || ''}</div>` +
      `<div style="margin-top:4px;color:var(--muted)">预计价值 expected_voi = <b style="color:var(--lime)">${dec.expected_voi !== null ? dec.expected_voi.toFixed(2) : 'N/A'}</b> · 发出前可用预算 = <b style="color:var(--cyan)">${avail}</b></div>`;
  } else if (dec.decision_type === 'execute') {
    voiBox.innerHTML = `<span style="color:var(--lime)">当前出口：可靠执行（动作集交集达标，未触发额外试探）</span>`;
  } else {
    const ab = classifyAbstain(dec);
    voiBox.innerHTML = `<span style="color:${locked ? 'var(--coral)' : '#ffd580'}">${ab.note}</span>`;
  }

  renderActionIntervals(sc);
  render3D(sc);
}

function rebuildPresetBar() {
  const bar = document.getElementById('preset-bar');
  bar.innerHTML = '';
  SCENARIOS.forEach((sc, idx) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.id = 'pre-' + sc.key;
    b.textContent = sc.title.split('·')[0].trim();
    b.onclick = () => selectScenario(idx);
    bar.appendChild(b);
  });
}

// Live loader for arbitrary real AgentDecision (+ optional 85-frame rollout) JSON
function loadExternalDecision(payload) {
  const dec = payload.decision || payload;
  const err = validateUiDecision(dec);
  if (err) {
    showGuardAlert(err);
    return { accepted: false, error: err };
  }
  const sc = {
    key: dec.episode_id || ('custom_' + SCENARIOS.length),
    source_tag: payload.source_tag || '外部加载真实 AgentDecision JSON',
    title: `${dec.episode_id} · ${dec.decision_type.toUpperCase()}`,
    subtitle: payload.subtitle || `已加载外部决策（stop_reason=${dec.stop_reason}）`,
    wall_m: payload.wall_m !== undefined ? payload.wall_m : 0.90,
    goal_cam_m: payload.goal_cam_m !== undefined ? payload.goal_cam_m : 0.46,
    tol_m: payload.tol_m !== undefined ? payload.tol_m : 0.085,
    cv_obs: payload.cv_obs || { frame_id: 'ext', y_hat_m: null, sigma_cv_m: 0.018, valid: false, wall_detected: false, confidence: 0.0, reason: 'not_provided' },
    decision: dec,
    // Strictly ignore any reveal_data piggybacked inside a decision JSON;
    // post-reveal ground truth may ONLY enter via #reveal-loader / __w3v3LoadReveal.
    reveal_data: null
  };
  SCENARIOS.push(sc);
  rebuildPresetBar();
  selectScenario(SCENARIOS.length - 1);
  return { accepted: true, idx: SCENARIOS.length - 1, episode_id: dec.episode_id };
}

// Load post-reveal physical trajectory strictly from an independent external file/object
function loadExternalReveal(payload) {
  const sc = SCENARIOS[curIdx];
  const xs = payload.actual_x_m || payload.x_m;
  const ts = payload.times_s;
  if (!Array.isArray(xs) || xs.length < 2) {
    showGuardAlert('揭示 JSON 缺少有效物理轨迹数组（actual_x_m 或 x_m）');
    return { accepted: false, error: 'missing_trajectory' };
  }
  const endX = payload.x_end_m !== undefined ? Number(payload.x_end_m) : Number(xs[xs.length - 1]);
  const hit = payload.hit !== undefined ? Boolean(payload.hit) : (Math.abs(endX - sc.goal_cam_m) <= sc.tol_m);
  sc.reveal_data = {
    times_s: Array.isArray(ts) ? ts : xs.map((_, i) => i / Math.max(1, xs.length - 1)),
    actual_x_m: xs.map(Number),
    x_end_m: endX,
    hit,
    note: payload.note || '外部加载揭示后物理轨迹'
  };
  revealed = true;
  updateRevealUI(sc);
  render3D(sc);
  return { accepted: true, n_frames: xs.length, x_end_m: endX, hit };
}

document.getElementById('reveal-loader').addEventListener('change', e => {
  const file = e.target.files && e.target.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => {
    try { loadExternalReveal(JSON.parse(String(reader.result))); }
    catch (ex) { showGuardAlert('揭示 JSON 解析失败：' + ex.message); }
  };
  reader.readAsText(file, 'utf-8');
});

document.getElementById('json-loader').addEventListener('change', e => {
  const file = e.target.files && e.target.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => {
    try {
      const obj = JSON.parse(String(reader.result));
      loadExternalDecision(obj);
    } catch (ex) {
      showGuardAlert('JSON 解析失败：' + ex.message);
    }
  };
  reader.readAsText(file, 'utf-8');
});

const cvStrip = document.getElementById('cv-strip');
if (CV_SUMMARY.available) {
  cvStrip.innerHTML = `
    <div class="cv-card"><small>宽视野标定 FOV</small><b>[${CV_SUMMARY.fov_m[0]}, +${CV_SUMMARY.fov_m[1]}] m</b></div>
    <div class="cv-card"><small>无接触防泄漏审计</small><b>${CV_SUMMARY.audit_status} (像素差=${CV_SUMMARY.max_abs_pixel_diff})</b></div>
    <div class="cv-card"><small>模糊+加噪 MAE / 左边缘反推</small><b>${CV_SUMMARY.noisy_mae_mm.toFixed(3)} / ${CV_SUMMARY.left_rev_mae_mm.toFixed(3)} mm</b></div>
    <div class="cv-card"><small>遮挡 & 出画拒检率（误收=0）</small><b>${(CV_SUMMARY.occlusion_rejection_rate*100).toFixed(0)}% / ${(CV_SUMMARY.oov_rejection_rate*100).toFixed(0)}%</b></div>
  `;
}

function tick(ts) {
  if (!lastTs) lastTs = ts;
  const dt = Math.min(0.05, (ts - lastTs) / 1000);
  lastTs = ts;
  wallClock += dt;
  if (playing) animT = (animT + dt * 0.42) % 1.0;
  render3D(SCENARIOS[curIdx]);
  requestAnimationFrame(tick);
}

window.__w3v3Select = idx => { selectScenario(idx); return SCENARIOS[curIdx].key; };
window.__w3v3LoadDecision = payload => loadExternalDecision(payload);
window.__w3v3LoadReveal = payload => loadExternalReveal(payload);
window.__w3v3SetZoom = z => { view.zoom = clampZoom(z); updateZoomLabel(); return view.zoom; };
window.__w3v3ToggleReveal = () => { document.getElementById('btn-reveal').click(); return revealed; };
window.__w3v3State = () => ({
  curIdx,
  key: SCENARIOS[curIdx].key,
  episode_id: SCENARIOS[curIdx].decision.episode_id,
  decision_type: SCENARIOS[curIdx].decision.decision_type,
  alarm_locked: SCENARIOS[curIdx].decision.stage1.alarm_locked,
  revealed,
  status_title: document.getElementById('status-title').textContent,
  exec_disabled: document.getElementById('btn-exec-act').disabled,
  probe_disabled: document.getElementById('btn-probe-act').disabled,
  last_guard_error: lastGuardError,
  zoom: Number(view.zoom.toFixed(3)),
  anaglyph: view.anaglyph
});

rebuildPresetBar();
updateZoomLabel();
selectScenario(0);
requestAnimationFrame(tick);
</script>
</body>
</html>
"""


def build_html(external_85f: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    scenarios = _build_validated_scenarios(external_85f=external_85f)
    cv_summary = _load_cv_summary()
    html = (
        TEMPLATE.replace("__SCENARIOS_JSON__", json.dumps(scenarios, ensure_ascii=False))
        .replace("__CV_SUMMARY_JSON__", json.dumps(cv_summary, ensure_ascii=False))
    )
    OUT_HTML.write_text(html, encoding="utf-8")
    sha = hashlib.sha256(OUT_HTML.read_bytes()).hexdigest()
    return {"out_html": OUT_HTML.name, "bytes": OUT_HTML.stat().st_size, "sha256": sha}


if __name__ == "__main__":
    print(json.dumps(build_html(), indent=2, ensure_ascii=False))
