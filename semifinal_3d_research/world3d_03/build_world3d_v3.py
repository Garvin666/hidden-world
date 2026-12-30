"""Build offline Dev 3 High-Detail Stereoscopic 3D Workstation Prototype (v3.1).

Upgrades:
  - True depth-sorted 3D solid mesh engine (Painter's algorithm + 3-point directional lighting)
  - High-detail CAD geometry: 4-legged anti-vibration optical bench, floor shadow, twin titanium
    rails, cm ticks, 5-link dual-strut articulated robot arm with servo drums & IK pusher,
    overhead aluminum gantry, nominal/displaced cameras with 3D volumetric FOV frustum,
    pneumatic liftable bumper gate, 3D beveled puck + rollout uncertainty ribbon
  - Stereoscopic depth modes: strong perspective FOV, subtle parallax stereo wobble, and
    optional Red-Cyan Anaglyph 3D stereo mode
  - Full camera controls: mouse-wheel zoom (45% - 350%), +/- zoom buttons, left-drag 3D orbit,
    right-drag / Shift+drag pan, double-click reset, and HiDPI crisp canvas scaling

Strictly consumes contract-validated `AgentDecision` & `CVObservation` (`interface_v1.py`).
Outputs: `world3d_03/robot_workstation_v3_3d.html` (zero external URLs, zero WebGL, zero paths).
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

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
OUT_HTML = W3D_V3_DIR / "robot_workstation_v3_3d.html"


def _build_validated_scenarios() -> List[Dict[str, Any]]:
    """Construct 4 interface_v1-validated scenarios showcasing all 3 decision states."""
    scenarios: List[Dict[str, Any]] = []

    # 1. P0 Normal: Feasible intervals overlap -> Zero-probe EXECUTE
    obs1 = CVObservation("ep_p0_reg", 0.112, 0.0044, True, True, 0.97, "ok")
    dec1 = AgentDecision(
        schema_version=SCHEMA_VERSION,
        episode_id="ep_p0_overlap",
        decision_type="execute",
        stage1=Stage1Diagnosis(
            status="normal",
            alarm_locked=False,
            chi2_min=0.84,
            chi2_thresh=12.838,
            family_probs={"N": 0.82, "W": 0.10, "S": 0.04, "F": 0.02, "T": 0.02},
            theta_hat_deg=0.0,
            reason="consistent_with_nominal_world",
        ),
        budget_used=0,
        budget_max=2,
        max_feas_prob=0.96,
        overlap_satisfied=True,
        feasible_intervals=(
            ActionInterval("N_nominal", 2.95, 3.35, 0.82),
            ActionInterval("W_mild", 3.05, 3.42, 0.10),
        ),
        stop_reason="exit_a_overlap_zero_probe",
        final_impulse_ns=3.15,
        rollout=RolloutResult(
            times_s=(0.0, 0.25, 0.50, 0.75, 1.05, 1.40),
            x_mean_m=(0.0, 0.42, 0.84, 0.76, 0.56, 0.462),
            x_std_m=(0.004, 0.012, 0.018, 0.024, 0.028, 0.031),
            hit_wall_prob=0.99,
        ),
    )
    validate_cv_observation(obs1)
    validate_decision(dec1)
    scenarios.append(
        {
            "key": "P0_overlap",
            "title": "P0 稳态正常 · 软交集免探直达",
            "subtitle": "候选世界可行冲量存在宽绿色交集 [3.05, 3.35] N·s，零试探直接精准命中",
            "tilt_deg": 0.0,
            "cam_bias_m": 0.0,
            "wall_m": 0.90,
            "goal_m": 0.46,
            "tol_m": 0.085,
            "puck_end_m": 0.462,
            "cv_obs": to_json_dict(obs1),
            "decision": to_json_dict(dec1),
        }
    )

    # 2. P7 Tilt Transfer (Before Probe): Disjoint intervals -> Conflict-driven PROBE
    obs2 = CVObservation("ep_p7_reg", 0.220, 0.0043, True, True, 0.96, "ok")
    dec2 = AgentDecision(
        schema_version=SCHEMA_VERSION,
        episode_id="ep_p7_conflict",
        decision_type="probe",
        stage1=Stage1Diagnosis(
            status="suspect",
            alarm_locked=False,
            chi2_min=6.42,
            chi2_thresh=12.838,
            family_probs={"N": 0.08, "W": 0.07, "S": 0.05, "F": 0.40, "T": 0.40},
            theta_hat_deg=4.8,
            reason="action_conflict_F_vs_T",
        ),
        budget_used=0,
        budget_max=2,
        max_feas_prob=0.51,
        overlap_satisfied=False,
        feasible_intervals=(
            ActionInterval("F_high_fric", 1.66, 1.86, 0.40),
            ActionInterval("T_downhill", 1.30, 1.48, 0.40),
        ),
        stop_reason="continue_probe_to_resolve_conflict",
        next_probe=ProbeAction(
            probe_id="fwd_0550",
            impulse_ns=1.6424,
            target_x_m=0.55,
            wall_m=None,
            cost=1.0,
            description="长程正向自由滑行探针（3.40σ 切开 F 与 T）",
        ),
        expected_voi=0.34,
        candidate_voi={"rev_n0275": 0.04, "cal_0000": 0.11, "fwd_0550": 0.34},
        rollout=RolloutResult(
            times_s=(0.0, 0.25, 0.50, 0.80, 1.10, 1.40),
            x_mean_m=(0.0, 0.24, 0.41, 0.51, 0.545, 0.550),
            x_std_m=(0.004, 0.018, 0.036, 0.052, 0.065, 0.072),
            hit_wall_prob=0.0,
        ),
    )
    validate_cv_observation(obs2)
    validate_decision(dec2)
    scenarios.append(
        {
            "key": "P7_conflict",
            "title": "P7 无墙迁移（探测前）· 动作集冲突触发探针",
            "subtitle": "高摩擦簇 F [1.66,1.86] 与下坡倾角簇 T [1.30,1.48] 完全冲突，VoI 选出 +0.55m 长程探针",
            "tilt_deg": 5.2,
            "cam_bias_m": 0.0,
            "wall_m": None,
            "goal_m": 0.60,
            "tol_m": 0.06,
            "puck_end_m": 0.550,
            "cv_obs": to_json_dict(obs2),
            "decision": to_json_dict(dec2),
        }
    )

    # 3. P7 Tilt Transfer (After 1 Probe): Posterior converged -> EXECUTE transfer hit
    obs3 = CVObservation("ep_p7_probe1", 0.533, 0.0045, True, False, 0.96, "ok")
    dec3 = AgentDecision(
        schema_version=SCHEMA_VERSION,
        episode_id="ep_p7_transfer_exec",
        decision_type="execute",
        stage1=Stage1Diagnosis(
            status="t_identified",
            alarm_locked=False,
            chi2_min=1.35,
            chi2_thresh=12.838,
            family_probs={"N": 0.01, "W": 0.02, "S": 0.01, "F": 0.03, "T": 0.93},
            theta_hat_deg=5.15,
            reason="tilt_family_identified_after_probe",
        ),
        budget_used=1,
        budget_max=2,
        max_feas_prob=0.94,
        overlap_satisfied=True,
        feasible_intervals=(ActionInterval("T_downhill", 1.34, 1.46, 0.93),),
        stop_reason="exit_a_converged_after_1_probe",
        final_impulse_ns=1.40,
        rollout=RolloutResult(
            times_s=(0.0, 0.28, 0.56, 0.84, 1.12, 1.40),
            x_mean_m=(0.0, 0.21, 0.39, 0.51, 0.582, 0.604),
            x_std_m=(0.004, 0.010, 0.016, 0.021, 0.024, 0.026),
            hit_wall_prob=0.0,
        ),
    )
    validate_cv_observation(obs3)
    validate_decision(dec3)
    scenarios.append(
        {
            "key": "P7_exec",
            "title": "P7 无墙迁移（探测后）· 停时收敛精准执行",
            "subtitle": "1 次探针后锁定 T(θ≈+5.15°)，立即停止探索并在无墙迁移任务上精准落入 0.60±0.06m",
            "tilt_deg": 5.2,
            "cam_bias_m": 0.0,
            "wall_m": None,
            "goal_m": 0.60,
            "tol_m": 0.06,
            "puck_end_m": 0.604,
            "cv_obs": to_json_dict(obs3),
            "decision": to_json_dict(dec3),
        }
    )

    # 4. P2 Camera Shift OOD: Alarm locked -> Immediate ABSTAIN (0 wasted probes)
    obs4 = CVObservation("ep_p2_ood", -0.260, 0.0043, True, True, 0.95, "ok")
    dec4 = AgentDecision(
        schema_version=SCHEMA_VERSION,
        episode_id="ep_p2_abstain",
        decision_type="abstain",
        stage1=Stage1Diagnosis(
            status="ood_abstain",
            alarm_locked=True,
            chi2_min=24.50,
            chi2_thresh=12.838,
            family_probs={"N": 0.01, "W": 0.02, "S": 0.05, "F": 0.02, "T": 0.02},
            theta_hat_deg=None,
            reason="camera_shift_ood_alarm_locked",
        ),
        budget_used=0,
        budget_max=2,
        max_feas_prob=0.0,
        overlap_satisfied=False,
        feasible_intervals=(),
        stop_reason="exit_b_alarm_locked_no_probe",
        abstain_reason="阶段一失配锁警（χ²=24.50 > 12.84）：触发硬不变量 #2，禁止白探并安全拒答止损",
        rollout=None,
    )
    validate_cv_observation(obs4)
    validate_decision(dec4)
    scenarios.append(
        {
            "key": "P2_abstain",
            "title": "P2 相机平移失配 · 锁警零白探安全拒答",
            "subtitle": "顶置相机平移 -0.157m（红色位移虚影与偏移视锥），立即锁警拒答，机械臂停手止损",
            "tilt_deg": 0.0,
            "cam_bias_m": -0.157143,
            "wall_m": 0.90,
            "goal_m": 0.46,
            "tol_m": 0.085,
            "puck_end_m": 0.0,
            "cv_obs": to_json_dict(obs4),
            "decision": to_json_dict(dec4),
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
            "clean_mae_mm": mae["subsets"]["clean"]["mae_mm"],
            "noisy_mae_mm": mae["subsets"]["noisy"]["mae_mm"],
            "occlusion_rejection_rate": mae["occlusion_rejection_rate"],
            "wall_accuracy_valid": mae["wall_detection_accuracy_valid"],
        }
    return out


TEMPLATE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LATENT · 隐界｜高精 3D 立体工位：可行动作集交集/冲突与三态执行台</title>
<style>
:root{
  --bg:#080e12;--card:#101a20;--line:#253842;--text:#e8f0ed;--muted:#96adb2;
  --lime:#b6f18e;--cyan:#78dcff;--amber:#ffad60;--coral:#ff7262;--dark:#050a0e;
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
h1{font-size:clamp(20px,2.4vw,27px);margin:11px 0 4px;font-weight:600}
h1 em{font-style:normal;color:var(--lime)}
.lead{color:var(--muted);margin:0 0 12px;font-size:12.5px;max-width:1120px}
.grid{display:grid;grid-template-columns:minmax(0,1.52fr) minmax(320px,1fr);gap:14px;align-items:start}
.panel{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:13px;min-width:0}
.panel h2{margin:0 0 8px;font-size:14px;display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap}
.toolbar{display:flex;gap:5px;flex-wrap:wrap;align-items:center;margin-bottom:8px}
button{border:1px solid #38505a;background:#18272e;color:var(--text);padding:5px 9px;border-radius:8px;cursor:pointer;font-size:11.8px;transition:.12s;white-space:nowrap}
button:hover{border-color:var(--lime)}
button.active{border-color:var(--lime);background:#1f3830;color:#fff;font-weight:600}
button.active-v{border-color:var(--cyan);background:#11313d;color:var(--cyan);font-weight:600}
button.active-s{border-color:var(--amber);background:#342617;color:#ffd29d;font-weight:600}
button.cta{background:var(--lime);color:#0f200b;border:0;font-weight:700}
.canvas-wrap{position:relative;border-radius:12px;overflow:hidden;border:1px solid #2b424c;background:radial-gradient(circle at 50% 30%,#10202a 0%,var(--dark) 75%)}
#ws3-canvas{display:block;width:100%;height:440px;cursor:grab;touch-action:none}
#ws3-canvas:active{cursor:grabbing}
.zoom-hud{position:absolute;right:10px;bottom:10px;display:flex;gap:5px;align-items:center;background:rgba(8,14,19,0.86);border:1px solid #2f4754;border-radius:9px;padding:5px 7px;backdrop-filter:blur(4px)}
.zoom-hud button{padding:3px 8px;font:700 12px Consolas,monospace;border-radius:6px}
.zoom-pill{font:700 11.5px Consolas,monospace;color:var(--cyan);min-width:44px;text-align:center}
.hint-hud{position:absolute;left:10px;bottom:10px;font:11px Consolas,'Microsoft YaHei',monospace;color:#8ba7ae;background:rgba(8,14,19,0.78);border:1px solid #233742;border-radius:7px;padding:4px 8px;pointer-events:none}
#act-canvas{display:block;width:100%;height:178px;background:#091116;border:1px solid #263943;border-radius:10px;margin-top:6px}
.status-banner{display:flex;justify-content:space-between;align-items:center;gap:8px;padding:10px 12px;border-radius:10px;border:1px solid var(--line);margin-bottom:10px;font-weight:700}
.status-banner.execute{border-color:#3a6b37;background:rgba(182,241,142,0.12);color:var(--lime)}
.status-banner.probe{border-color:#7a5832;background:rgba(255,173,96,0.13);color:var(--amber)}
.status-banner.abstain{border-color:#8a352c;background:rgba(255,114,98,0.15);color:var(--coral)}
.kv{display:grid;grid-template-columns:auto 1fr;gap:5px 8px;font:11.6px Consolas,'Microsoft YaHei',monospace;margin-top:8px;background:#0d161b;border:1px solid #243640;border-radius:9px;padding:9px 10px}
.kv span{color:var(--muted)}.kv b{color:var(--text);text-align:right}
.post-grid{display:grid;grid-template-columns:repeat(5,1fr);gap:5px;margin-top:8px}
.pbar{background:#0b1216;border:1px solid #20313a;border-radius:6px;padding:4px 5px;font:10.5px Consolas,monospace}
.pbar .fill{height:5px;border-radius:2px;margin-top:3px;background:var(--cyan)}
.voi-box{margin-top:8px;background:#0d161b;border:1px solid #243640;border-radius:9px;padding:8px 10px;font:11.5px Consolas,'Microsoft YaHei',monospace}
.voi-row{display:grid;grid-template-columns:86px 1fr 48px;align-items:center;gap:8px;margin-top:4px}
.voi-track{height:7px;background:#16242c;border-radius:99px;overflow:hidden}
.voi-track i{display:block;height:100%;background:linear-gradient(90deg,var(--amber),var(--lime))}
.cv-strip{display:grid;grid-template-columns:repeat(auto-fit,minmax(175px,1fr));gap:8px;margin-top:12px}
.cv-card{background:#0d161b;border:1px solid #253842;border-radius:9px;padding:8px 10px;font:11.5px Consolas,'Microsoft YaHei',monospace}
.cv-card small{display:block;color:var(--muted);font-size:10.8px}
.cv-card b{font-size:13.5px;color:var(--lime)}
footer{margin-top:14px;padding-top:10px;border-top:1px solid var(--line);font-size:11.3px;color:var(--muted);display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px}
@media(max-width:1040px){.grid{grid-template-columns:1fr}#ws3-canvas{height:360px}}
</style>
</head>
<body>
<main>
<header>
  <div class="brand"><em>◒</em> LATENT &nbsp;·&nbsp; DEV 3 <em>HD STEREO 3D</em> WORKSTATION</div>
  <div class="badges">
    <span class="badge ok">● 契约版本：latent-interface-v1.0（已通过 validate_decision）</span>
    <span class="badge warn">▲ 12/31 首件交付高精 3D 升级版 · 支持无级缩放与立体景深</span>
  </div>
</header>

<h1>高精 3D 立体机械臂工位：<em>可行动作集交集/冲突</em> 与三态执行台</h1>
<p class="lead">
  升级为<strong>深度排序实体网格 + 3 点方向光照阴影 + 双臂 5 关节机械臂 + 顶置龙门架相机视锥 + 气动升降挡板</strong>。支持<strong>鼠标滚轮放大缩小（45%–350%）、左键 360° 旋转、右键/Shift 拖拽平移</strong>，以及<strong>强立体透视 / 视差微摆 / 红青 3D</strong> 模式。
</p>

<div class="grid">
  <section class="panel">
    <h2>
      <span>3D 光学实验台与机械臂实体视图</span>
      <span class="toolbar" style="margin:0">
        <button type="button" id="v-iso" class="active-v">3/4 立体</button>
        <button type="button" id="v-close">机械臂特写</button>
        <button type="button" id="v-side">正侧视</button>
        <button type="button" id="v-top">顶置 CV 俯视</button>
        <button type="button" id="btn-fov" class="active-s" title="切换强立体广角景深">强立体 FOV</button>
        <button type="button" id="btn-wobble" title="轻微左右视差摆动增强裸眼 3D 纵深感">视差微摆</button>
        <button type="button" id="btn-anaglyph" title="红青双目 3D 立体输出（可配红青眼镜）">红青 3D</button>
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

    <div class="toolbar" style="margin-top:8px;justify-content:space-between">
      <span id="sc-sub" style="font-size:12px;color:var(--muted)"></span>
      <button type="button" id="btn-play" class="cta">暂停动画</button>
    </div>
  </section>

  <section class="panel">
    <h2><span>AgentDecision 实时决策与可行动作集面板</span></h2>
    <div id="status-banner" class="status-banner execute">
      <span id="status-title">EXECUTE · 可靠执行</span>
      <span id="status-budget">预算 0 / 2</span>
    </div>

    <div style="font-size:12px;color:#d6e7e5;font-weight:600">可行动作集区间（冲量轴 1.0 – 4.2 N·s）</div>
    <canvas id="act-canvas" width="520" height="190"></canvas>

    <div class="kv" id="kv-box"></div>

    <div style="font-size:11.8px;color:#d6e7e5;margin-top:9px;font-weight:600">阶段一假设族后验（Stage1Diagnosis.family_probs）</div>
    <div class="post-grid" id="post-grid"></div>

    <div class="voi-box" id="voi-box"></div>
  </section>
</div>

<div class="cv-strip" id="cv-strip"></div>

<footer>
  <span>HIDDEN WORLD · 隐界｜开发 3（CV 视觉感知 + 高精 3D 实体工位）｜零外链离线单文件</span>
  <span>严守 main 分支 v0.2.1 冻结边界 · 数据接口：contracts/interface_v1.py</span>
</footer>
</main>

<script>
const SCENARIOS = __SCENARIOS_JSON__;
const CV_SUMMARY = __CV_SUMMARY_JSON__;

const view = {
  yaw: -0.62, pitch: 0.42, zoom: 1.05, panX: 0, panY: 0,
  strongFov: true, wobble: false, anaglyph: false,
  dragMode: null, lx: 0, ly: 0, pinchDist: 0
};
let curIdx = 0;
let animT = 0.0;
let playing = true;
let lastTs = 0;
let wallClock = 0;

const wsCanvas = document.getElementById('ws3-canvas');
const wsCtx = wsCanvas.getContext('2d');
const actCanvas = document.getElementById('act-canvas');
const actCtx = actCanvas.getContext('2d');
const zoomValEl = document.getElementById('zoom-val');

function clampZoom(z) { return Math.max(0.45, Math.min(3.50, z)); }
function updateZoomLabel() { zoomValEl.textContent = Math.round(view.zoom * 100) + '%'; }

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

document.getElementById('btn-fov').onclick = function() {
  view.strongFov = !view.strongFov;
  this.classList.toggle('active-s', view.strongFov);
};
document.getElementById('btn-wobble').onclick = function() {
  view.wobble = !view.wobble;
  this.classList.toggle('active-s', view.wobble);
};
document.getElementById('btn-anaglyph').onclick = function() {
  view.anaglyph = !view.anaglyph;
  this.classList.toggle('active-s', view.anaglyph);
};

// Mouse orbit, pan, wheel zoom, double-click reset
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
  } else {
    view.panX += dx;
    view.panY += dy;
  }
  view.lx = e.clientX; view.ly = e.clientY;
});
wsCanvas.addEventListener('pointerup', () => { view.dragMode = null; });
wsCanvas.addEventListener('dblclick', () => setView('iso'));
wsCanvas.addEventListener('wheel', e => {
  e.preventDefault();
  const factor = Math.exp(-e.deltaY * 0.0012);
  view.zoom = clampZoom(view.zoom * factor);
  updateZoomLabel();
}, { passive: false });

document.getElementById('btn-play').onclick = () => {
  playing = !playing;
  document.getElementById('btn-play').textContent = playing ? '暂停动画' : '继续播放';
};

// --- 3D Vector & Lighting Utilities ---
function hexToRgb(hex) {
  const n = parseInt(hex.replace('#', ''), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}
function vSub(a, b) { return [a[0]-b[0], a[1]-b[1], a[2]-b[2]]; }
function vCross(a, b) { return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]; }
function vNorm(a) {
  const l = Math.hypot(a[0], a[1], a[2]) || 1;
  return [a[0]/l, a[1]/l, a[2]/l];
}
function vDot(a, b) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }

const L_KEY = vNorm([-0.45, -0.58, 0.68]);
const L_RIM = vNorm([0.65, 0.55, 0.52]);

function shadeHex(hex, normal, alpha = 1.0, emissive = 0.0) {
  const [r, g, b] = hexToRgb(hex);
  const diff1 = Math.max(0, vDot(normal, L_KEY));
  const diff2 = Math.max(0, vDot(normal, L_RIM)) * 0.35;
  const lum = Math.min(1.42, 0.36 + 0.72 * diff1 + diff2 + emissive);
  const rr = Math.min(255, Math.round(r * lum));
  const gg = Math.min(255, Math.round(g * lum));
  const bb = Math.min(255, Math.round(b * lum));
  return alpha < 0.999 ? `rgba(${rr},${gg},${bb},${alpha.toFixed(3)})` : `rgb(${rr},${gg},${bb})`;
}

function tiltPt(x, y, z, deg) {
  if (!deg) return [x, y, z];
  const th = deg * Math.PI / 180;
  const c = Math.cos(th), s = Math.sin(th);
  return [x * c + z * s, y, -x * s + z * c];
}

// Physical meters [-0.45..+1.05] -> world units centered at x=0.22 m
function xmToW(xm) { return (xm - 0.22) * 2.10; }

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
    const safeD = Math.max(0.35, depth);
    const s = focal / safeD;
    return {
      sx: W * 0.50 + view.panX + x1 * s,
      sy: H * 0.56 + view.panY - z2 * s,
      depth,
      s
    };
  };
}

// Depth-sorted 3D mesh collector
function createMeshCollector(projFn) {
  const items = [];

  function addQuad(p0, p1, p2, p3, hex, opts = {}) {
    const a = projFn(p0), b = projFn(p1), c = projFn(p2), d = projFn(p3);
    if (a.depth < 0.35 && b.depth < 0.35 && c.depth < 0.35 && d.depth < 0.35) return;
    const n = vNorm(vCross(vSub(p1, p0), vSub(p2, p0)));
    const avgDepth = (a.depth + b.depth + c.depth + d.depth) * 0.25 + (opts.depthBias || 0);
    items.push({
      kind: 'poly',
      depth: avgDepth,
      pts: [a, b, c, d],
      fill: opts.rawFill || shadeHex(hex, n, opts.alpha ?? 1.0, opts.emissive ?? 0.0),
      stroke: opts.stroke || null,
      lw: opts.lw || 0.8
    });
  }

  function addBox(cx, cy, cz, sx, sy, sz, deg, hex, opts = {}) {
    const hx = sx * 0.5, hy = sy * 0.5, hz = sz * 0.5;
    const raw = [
      [cx-hx, cy-hy, cz-hz], [cx+hx, cy-hy, cz-hz], [cx+hx, cy+hy, cz-hz], [cx-hx, cy+hy, cz-hz],
      [cx-hx, cy-hy, cz+hz], [cx+hx, cy-hy, cz+hz], [cx+hx, cy+hy, cz+hz], [cx-hx, cy+hy, cz+hz]
    ].map(p => tiltPt(p[0], p[1], p[2], deg));
    const faces = [
      [4,5,6,7], // +Z top
      [0,3,2,1], // -Z bottom
      [0,1,5,4], // -Y front
      [2,3,7,6], // +Y back
      [1,2,6,5], // +X right
      [3,0,4,7], // -X left
    ];
    faces.forEach(f => addQuad(raw[f[0]], raw[f[1]], raw[f[2]], raw[f[3]], hex, opts));
  }

  function addCylZ(cx, cy, cz, r, h, deg, hex, segs = 14, opts = {}) {
    const hz = h * 0.5;
    const topPts = [], botPts = [];
    for (let i = 0; i < segs; i++) {
      const a = (i / segs) * Math.PI * 2;
      const x = cx + Math.cos(a) * r, y = cy + Math.sin(a) * r;
      topPts.push(tiltPt(x, y, cz + hz, deg));
      botPts.push(tiltPt(x, y, cz - hz, deg));
    }
    for (let i = 0; i < segs; i++) {
      const j = (i + 1) % segs;
      addQuad(botPts[i], botPts[j], topPts[j], topPts[i], hex, opts);
    }
    // Top cap
    const projTop = topPts.map(projFn);
    const avgD = projTop.reduce((s, p) => s + p.depth, 0) / segs + (opts.depthBias || 0) - 0.002;
    const topN = tiltPt(0, 0, 1, deg);
    items.push({
      kind: 'poly',
      depth: avgD,
      pts: projTop,
      fill: shadeHex(opts.topHex || hex, topN, opts.alpha ?? 1.0, (opts.emissive ?? 0) + 0.12),
      stroke: opts.stroke || null,
      lw: opts.lw || 0.9
    });
  }

  function addRod(pA, pB, radius, hex, opts = {}) {
    // 3D shaded hexagonal/square prism rod between two world points
    const dir = vSub(pB, pA);
    const len = Math.hypot(dir[0], dir[1], dir[2]);
    if (len < 1e-5) return;
    const u = [dir[0]/len, dir[1]/len, dir[2]/len];
    const up = Math.abs(u[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0];
    const s1 = vNorm(vCross(u, up));
    const s2 = vNorm(vCross(u, s1));
    const ring = [[1,0],[0,1],[-1,0],[0,-1],[0.7,0.7],[-0.7,0.7],[-0.7,-0.7],[0.7,-0.7]];
    const angles = 6;
    const aPts = [], bPts = [];
    for (let i = 0; i < angles; i++) {
      const ang = (i / angles) * Math.PI * 2;
      const ca = Math.cos(ang) * radius, sa = Math.sin(ang) * radius;
      const off = [s1[0]*ca + s2[0]*sa, s1[1]*ca + s2[1]*sa, s1[2]*ca + s2[2]*sa];
      aPts.push([pA[0]+off[0], pA[1]+off[1], pA[2]+off[2]]);
      bPts.push([pB[0]+off[0], pB[1]+off[1], pB[2]+off[2]]);
    }
    for (let i = 0; i < angles; i++) {
      const j = (i + 1) % angles;
      addQuad(aPts[i], aPts[j], bPts[j], bPts[i], hex, opts);
    }
  }

  function addLine(pA, pB, stroke, lw = 1.4, dash = null, depthBias = 0) {
    const a = projFn(pA), b = projFn(pB);
    items.push({ kind: 'line', depth: (a.depth + b.depth) * 0.5 + depthBias, a, b, stroke, lw, dash });
  }

  function addLabel(p, text, color, bg = 'rgba(7,13,18,0.88)') {
    const pp = projFn(p);
    items.push({ kind: 'label', depth: -999, p: pp, text, color, bg });
  }

  function flush(ctx, tintMode = null) {
    items.sort((a, b) => b.depth - a.depth);
    for (const it of items) {
      if (it.kind === 'poly') {
        ctx.beginPath();
        it.pts.forEach((p, i) => i === 0 ? ctx.moveTo(p.sx, p.sy) : ctx.lineTo(p.sx, p.sy));
        ctx.closePath();
        ctx.fillStyle = it.fill;
        ctx.fill();
        if (it.stroke) {
          ctx.strokeStyle = it.stroke;
          ctx.lineWidth = it.lw;
          ctx.stroke();
        }
      } else if (it.kind === 'line') {
        ctx.save();
        if (it.dash) ctx.setLineDash(it.dash);
        ctx.strokeStyle = it.stroke;
        ctx.lineWidth = it.lw;
        ctx.beginPath();
        ctx.moveTo(it.a.sx, it.a.sy);
        ctx.lineTo(it.b.sx, it.b.sy);
        ctx.stroke();
        ctx.restore();
      } else if (it.kind === 'label' && !tintMode) {
        ctx.save();
        ctx.font = '700 10.5px Consolas, "Microsoft YaHei", monospace';
        const tw = ctx.measureText(it.text).width + 10;
        ctx.fillStyle = it.bg;
        ctx.fillRect(it.p.sx - tw * 0.5, it.p.sy - 9, tw, 17);
        ctx.strokeStyle = it.color; ctx.lineWidth = 0.9;
        ctx.strokeRect(it.p.sx - tw * 0.5, it.p.sy - 9, tw, 17);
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
  const deg = sc.tilt_deg || 0;
  const dec = sc.decision;
  const floorZ = -0.68;

  // 1. Horizontal 0-deg Studio Floor Grid & Cast Table Shadow
  for (let gx = -2.2; gx <= 2.21; gx += 0.36) {
    M.addLine([gx, -1.25, floorZ], [gx, 1.25, floorZ], 'rgba(80,126,148,0.16)', 1.0, null, 0.2);
  }
  for (let gy = -1.2; gy <= 1.21; gy += 0.36) {
    M.addLine([-2.2, gy, floorZ], [2.2, gy, floorZ], 'rgba(80,126,148,0.16)', 1.0, null, 0.2);
  }
  // Soft floor contact shadow under optical bench
  M.addQuad(
    [-1.78, -0.72, floorZ + 0.004], [1.78, -0.72, floorZ + 0.004],
    [1.78, 0.72, floorZ + 0.004], [-1.78, 0.72, floorZ + 0.004],
    '#000000', { rawFill: 'rgba(2,5,8,0.58)', depthBias: 0.15 }
  );

  // Horizontal 0-deg reference datum line (makes tilt angle unmistakably visible!)
  M.addLine([-1.65, -0.68, -0.02], [1.65, -0.68, -0.02], 'rgba(120,220,255,0.50)', 1.4, [6, 4], -0.02);
  if (Math.abs(deg) > 0.1) {
    M.addLabel([1.18, -0.78, 0.14], `0° 水平基准 (倾角 +${deg.toFixed(1)}°)`, '#78dcff');
  }

  // 2. Heavy 4-Legged Anti-Vibration Support Frame (vertical on floor)
  const legPos = [[-1.52, -0.52], [1.52, -0.52], [1.52, 0.52], [-1.52, 0.52]];
  legPos.forEach(([lx, ly]) => {
    M.addBox(lx, ly, -0.38, 0.11, 0.11, 0.56, 0, '#2a3740', { stroke: '#192228' });
    M.addCylZ(lx, ly, floorZ + 0.025, 0.075, 0.05, 0, '#182127', 10);
  });
  // Lower crossbars
  M.addBox(0, -0.52, -0.54, 3.04, 0.06, 0.06, 0, '#243139');
  M.addBox(0,  0.52, -0.54, 3.04, 0.06, 0.06, 0, '#243139');
  M.addBox(-1.52, 0, -0.54, 0.06, 1.04, 0.06, 0, '#243139');
  M.addBox( 1.52, 0, -0.54, 0.06, 1.04, 0.06, 0, '#243139');

  // 3. Tilted Optical Platform Bench + Aluminum Trim + Twin Titanium Rails
  M.addBox(0.0, 0.0, -0.075, 3.38, 1.24, 0.15, deg, '#1b2933', { stroke: '#354d5c', lw: 0.9 });
  M.addBox(0.0, 0.0, 0.006, 3.24, 1.12, 0.014, deg, '#142028', { stroke: '#293d4a', lw: 0.6 });
  // Track recessed bed
  M.addBox(0.0, 0.0, 0.018, 3.12, 0.44, 0.018, deg, '#1d2d37', { stroke: '#344c59', lw: 0.6 });
  // Twin titanium rails
  M.addBox(0.0, -0.24, 0.044, 3.12, 0.048, 0.052, deg, '#8ca2ac', { stroke: '#556973', lw: 0.7 });
  M.addBox(0.0,  0.24, 0.044, 3.12, 0.048, 0.052, deg, '#8ca2ac', { stroke: '#556973', lw: 0.7 });

  // Centimeter ruler ticks on front bezel
  for (let dm = -3; dm <= 9; dm++) {
    const xm = dm * 0.1;
    const wx = xmToW(xm);
    if (wx < -1.50 || wx > 1.50) continue;
    const isZero = dm === 0;
    M.addLine(
      tiltPt(wx, -0.27, 0.072, deg),
      tiltPt(wx, isZero ? -0.44 : -0.37, 0.072, deg),
      isZero ? '#78dcff' : '#9bb3bc',
      isZero ? 2.2 : 1.1,
      null, -0.01
    );
  }

  // 4. 3D Volumetric Target Tolerance Band (Glowing Emerald Prism)
  const gMin = xmToW(sc.goal_m - sc.tol_m), gMax = xmToW(sc.goal_m + sc.tol_m);
  const gMid = (gMin + gMax) * 0.5, gW = gMax - gMin;
  M.addBox(gMid, 0, 0.045, gW, 0.40, 0.042, deg, '#b6f18e', { alpha: 0.24, stroke: '#b6f18e', lw: 1.1, emissive: 0.3 });
  // Target corner posts
  [gMin, gMax].forEach(gx => {
    [-0.20, 0.20].forEach(gy => {
      M.addRod(tiltPt(gx, gy, 0.025, deg), tiltPt(gx, gy, 0.13, deg), 0.012, '#b6f18e', { emissive: 0.25 });
    });
  });

  // 5. Pneumatic Liftable Bumper Gate (3D Arch + Hydraulic Piston + Orange Cushion)
  const hasWall = sc.wall_m !== null && sc.wall_m !== undefined;
  const wallX = xmToW(hasWall ? sc.wall_m : 0.90);
  const gateZ = hasWall ? 0.095 : 0.46;
  // Twin steel columns & top bridge
  M.addBox(wallX + 0.04, -0.30, 0.34, 0.06, 0.06, 0.66, deg, '#6e828c', { stroke: '#44555e' });
  M.addBox(wallX + 0.04,  0.30, 0.34, 0.06, 0.06, 0.66, deg, '#6e828c', { stroke: '#44555e' });
  M.addBox(wallX + 0.04,  0.00, 0.66, 0.08, 0.68, 0.07, deg, '#4c5f69', { stroke: '#2c3a42' });
  // Pneumatic cylinder piston rod
  M.addCylZ(wallX + 0.02, 0, (0.64 + gateZ) * 0.5, 0.022, Math.max(0.06, 0.64 - gateZ), deg, '#b0c4cc', 8);
  // Movable orange bumper block
  M.addBox(
    wallX, 0, gateZ, 0.085, 0.44, 0.13, deg,
    hasWall ? '#ff8c42' : '#40545e',
    { stroke: hasWall ? '#ffd29d' : '#657e8a', emissive: hasWall ? 0.18 : 0 }
  );

  // 6. Overhead Aluminum Gantry + Nominal Cyan Camera + Volumetric FOV Frustum (+ Red Displaced Camera in P2)
  const gx = xmToW(0.22);
  M.addBox(gx, -0.56, 0.52, 0.07, 0.07, 1.04, 0, '#3a4b55', { stroke: '#223038' });
  M.addBox(gx,  0.56, 0.52, 0.07, 0.07, 1.04, 0, '#3a4b55', { stroke: '#223038' });
  M.addBox(gx,  0.00, 1.03, 0.08, 1.20, 0.07, 0, '#495d68', { stroke: '#28363f' });
  // Nominal cyan overhead camera housing & lens
  M.addBox(gx, 0.0, 0.94, 0.18, 0.14, 0.11, 0, '#2a414c', { stroke: '#78dcff', lw: 1.0 });
  M.addCylZ(gx, 0.0, 0.86, 0.045, 0.07, 0, '#78dcff', 12, { emissive: 0.35 });
  // Translucent cyan FOV frustum lines down to track
  const camOrigin = [gx, 0.0, 0.84];
  const fovCorners = [
    tiltPt(-1.25, -0.22, 0.02, deg), tiltPt(1.25, -0.22, 0.02, deg),
    tiltPt(1.25,   0.22, 0.02, deg), tiltPt(-1.25, 0.22, 0.02, deg)
  ];
  fovCorners.forEach(fc => M.addLine(camOrigin, fc, 'rgba(120,220,255,0.22)', 1.0, [4, 4]));

  // If P2 camera shift is active, show red displaced camera & shifted FOV frustum!
  const bias = sc.cam_bias_m || 0;
  if (Math.abs(bias) > 0.01) {
    const gxShift = xmToW(0.22 - bias);
    M.addBox(gxShift, 0.0, 0.94, 0.18, 0.14, 0.11, 0, '#ff6557', { alpha: 0.88, stroke: '#ffb8b0', emissive: 0.22 });
    M.addCylZ(gxShift, 0.0, 0.86, 0.045, 0.07, 0, '#ff7262', 12, { emissive: 0.45 });
    const shiftOrig = [gxShift, 0.0, 0.84];
    fovCorners.forEach(fc => {
      const sfc = [fc[0] + (gxShift - gx), fc[1], fc[2]];
      M.addLine(shiftOrig, sfc, 'rgba(255,101,87,0.38)', 1.2, [3, 3]);
    });
    M.addLabel([gxShift, 0, 1.13], `相机异常平移 ${bias.toFixed(3)} m`, '#ff7262');
  }

  // 7. Rollout Trajectory Arc & 3D Uncertainty Error Ribbons + Animated Puck Position
  let curPuckX = 0.0;
  if (dec.rollout && dec.rollout.x_mean_m && dec.rollout.x_mean_m.length > 1) {
    const xs = dec.rollout.x_mean_m;
    const ss = dec.rollout.x_std_m;
    const n = xs.length;
    const trajCol = dec.decision_type === 'probe' ? '#ffad60' : '#78dcff';
    for (let i = 0; i < n - 1; i++) {
      M.addLine(
        tiltPt(xmToW(xs[i]), 0, 0.085, deg),
        tiltPt(xmToW(xs[i + 1]), 0, 0.085, deg),
        trajCol, 2.5, [6, 4], -0.02
      );
      // 3D ribbon uncertainty patch
      const w0 = xmToW(xs[i]), w1 = xmToW(xs[i + 1]);
      const e0 = Math.max(0.02, ss[i] * 2.1), e1 = Math.max(0.02, ss[i + 1] * 2.1);
      M.addQuad(
        tiltPt(w0, -e0 * 0.9, 0.055, deg), tiltPt(w1, -e1 * 0.9, 0.055, deg),
        tiltPt(w1,  e1 * 0.9, 0.055, deg), tiltPt(w0,  e0 * 0.9, 0.055, deg),
        trajCol, { alpha: 0.16, depthBias: -0.01 }
      );
    }
    const posF = animT * (n - 1);
    const i0 = Math.min(n - 2, Math.floor(posF));
    const frac = posF - i0;
    curPuckX = xs[i0] * (1 - frac) + xs[i0 + 1] * frac;
  }

  // 8. High-Detail 5-Link Articulated Industrial Robot Arm (Analytical 2-Link IK)
  const strikePhase = dec.decision_type === 'abstain' ? 0.0 : Math.min(1.0, animT * 3.8);
  const paddleX = xmToW(-0.08 + (dec.decision_type === 'abstain' ? 0.0 : 0.08 * Math.sin(Math.min(1, strikePhase) * Math.PI)));
  const armBaseX = xmToW(-0.46);

  // Heavy cylindrical pedestal & turret
  M.addCylZ(armBaseX, 0, 0.09, 0.16, 0.16, deg, '#32424d', 14, { stroke: '#1d272e' });
  M.addCylZ(armBaseX, 0, 0.22, 0.11, 0.12, deg, '#4b5f6c', 12, { topHex: '#d99546' });

  const shP = tiltPt(armBaseX, 0, 0.28, deg);
  const wrP = tiltPt(paddleX - 0.10, 0, 0.12, deg);
  // Compute 2-link analytical elbow above the bench
  const midX = (armBaseX + paddleX - 0.10) * 0.5 - 0.06;
  const elZ = 0.52 - Math.abs(paddleX - armBaseX) * 0.10;
  const elP = tiltPt(midX, 0, elZ, deg);

  const armCol = dec.decision_type === 'abstain' ? '#a84740' : '#c4d5dc';
  const jointCol = dec.decision_type === 'abstain' ? '#ff7262' : '#d99546';

  // Dual parallel upper-arm struts (authentic industrial CAD look!)
  M.addRod(tiltPt(armBaseX, -0.055, 0.28, deg), tiltPt(midX, -0.055, elZ, deg), 0.032, armCol);
  M.addRod(tiltPt(armBaseX,  0.055, 0.28, deg), tiltPt(midX,  0.055, elZ, deg), 0.032, armCol);
  // Shoulder & elbow servo drums
  M.addCylZ(armBaseX, 0, 0.28, 0.065, 0.15, deg, jointCol, 12);
  M.addCylZ(midX, 0, elZ, 0.058, 0.14, deg, jointCol, 12);
  // Tapered forearm & wrist actuator
  M.addRod(elP, wrP, 0.036, '#9cb2bc');
  M.addCylZ(paddleX - 0.10, 0, 0.12, 0.042, 0.08, deg, jointCol, 10);
  // Pusher paddle block
  M.addBox(paddleX - 0.03, 0, 0.082, 0.048, 0.24, 0.10, deg, '#8fa6b0', { stroke: '#d2e4eb' });
  M.addBox(paddleX + 0.002, 0, 0.082, 0.016, 0.22, 0.085, deg, dec.decision_type === 'abstain' ? '#ff7262' : '#ffad60', { emissive: 0.25 });

  // 9. 3D Beveled Workpiece Puck + Contact Shadow + Floating Position Tag
  const pxW = xmToW(curPuckX);
  const puckCol = dec.decision_type === 'abstain' ? '#ff7262' : '#b6f18e';
  // Contact shadow disc
  M.addCylZ(pxW, 0, 0.029, 0.095, 0.004, deg, '#03070a', 12, { alpha: 0.55 });
  // Metallic puck body + glowing ion-lime top bezel
  M.addCylZ(pxW, 0, 0.056, 0.082, 0.050, deg, '#445a63', 16, { topHex: puckCol, stroke: '#ffffff', lw: 0.7, emissive: 0.22 });
  M.addLabel(tiltPt(pxW, 0, 0.17, deg), `x = ${curPuckX.toFixed(3)} m`, puckCol);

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
    // True dual-eye Red-Cyan Anaglyph 3D Stereo rendering
    wsCtx.fillStyle = '#04080c';
    wsCtx.fillRect(0, 0, W, H);
    const offL = document.createElement('canvas'); offL.width = W; offL.height = H;
    const offR = document.createElement('canvas'); offR.width = W; offR.height = H;
    buildScenePass(offL.getContext('2d'), W, H, sc, -0.045, 'L');
    buildScenePass(offR.getContext('2d'), W, H, sc,  0.045, 'R');
    const cL = offL.getContext('2d'), cR = offR.getContext('2d');
    cL.globalCompositeOperation = 'multiply'; cL.fillStyle = '#ff2a2a'; cL.fillRect(0, 0, W, H);
    cR.globalCompositeOperation = 'multiply'; cR.fillStyle = '#00f0ff'; cR.fillRect(0, 0, W, H);
    wsCtx.globalCompositeOperation = 'screen';
    wsCtx.drawImage(offL, 0, 0);
    wsCtx.drawImage(offR, 0, 0);
    wsCtx.globalCompositeOperation = 'source-over';
  } else {
    buildScenePass(wsCtx, W, H, sc, 0, null);
  }

  // Crisp Top-Left HUD Overlay
  const dec = sc.decision;
  wsCtx.fillStyle = 'rgba(7,13,18,0.84)';
  wsCtx.fillRect(12, 12, 336, 74);
  wsCtx.strokeStyle = '#2d4552'; wsCtx.lineWidth = 1; wsCtx.strokeRect(12, 12, 336, 74);
  wsCtx.fillStyle = '#e8f0ed'; wsCtx.font = '700 12px Consolas, monospace'; wsCtx.textAlign = 'left';
  wsCtx.fillText(`EPISODE: ${dec.episode_id} | TILT: ${(sc.tilt_deg||0).toFixed(1)}°`, 22, 32);
  wsCtx.fillStyle = '#78dcff';
  wsCtx.fillText(`CV y_hat: ${sc.cv_obs.y_hat_m.toFixed(3)} m ± ${(sc.cv_obs.sigma_cv_m*1000).toFixed(1)} mm`, 22, 51);
  wsCtx.fillStyle = dec.decision_type === 'execute' ? '#b6f18e' : (dec.decision_type === 'probe' ? '#ffad60' : '#ff7262');
  wsCtx.fillText(`STATE: ${dec.decision_type.toUpperCase()} | GOAL: ${sc.goal_m.toFixed(2)}±${sc.tol_m.toFixed(2)} m`, 22, 70);

  wsCtx.restore();
}

function renderActionIntervals(sc) {
  const w = actCanvas.width, h = actCanvas.height;
  actCtx.clearRect(0, 0, w, h);
  actCtx.fillStyle = '#091116';
  actCtx.fillRect(0, 0, w, h);

  const dec = sc.decision;
  const padL = 96, padR = 22, jMin = 1.0, jMax = 4.2;
  const jToX = j => padL + ((j - jMin) / (jMax - jMin)) * (w - padL - padR);

  actCtx.strokeStyle = '#2b404b'; actCtx.lineWidth = 1;
  actCtx.beginPath(); actCtx.moveTo(padL, h - 28); actCtx.lineTo(w - padR, h - 28); actCtx.stroke();
  actCtx.fillStyle = '#9ab0b4'; actCtx.font = '11px Consolas, monospace';
  for (let j = 1.0; j <= 4.21; j += 0.8) {
    const x = jToX(j);
    actCtx.beginPath(); actCtx.moveTo(x, h - 28); actCtx.lineTo(x, h - 22); actCtx.stroke();
    actCtx.fillText(j.toFixed(1) + ' N·s', x - 18, h - 9);
  }

  const ivs = dec.feasible_intervals || [];
  if (ivs.length === 0) {
    actCtx.fillStyle = '#ff7262';
    actCtx.font = '700 13px "Microsoft YaHei", sans-serif';
    actCtx.fillText('无可靠可行动作集：阶段一失配锁警 → 触发安全拒答止损', 46, h * 0.46);
    return;
  }

  if (ivs.length >= 2) {
    const ovL = Math.max(ivs[0].j_min_ns, ivs[1].j_min_ns);
    const ovR = Math.min(ivs[0].j_max_ns, ivs[1].j_max_ns);
    if (ovL <= ovR) {
      actCtx.fillStyle = 'rgba(182,241,142,0.18)';
      actCtx.fillRect(jToX(ovL), 14, jToX(ovR) - jToX(ovL), h - 46);
      actCtx.fillStyle = '#b6f18e'; actCtx.font = '700 11px "Microsoft YaHei", sans-serif';
      actCtx.fillText('软交集区', jToX((ovL + ovR) * 0.5) - 22, 26);
    } else {
      const gapL = Math.min(ivs[0].j_max_ns, ivs[1].j_max_ns);
      const gapR = Math.max(ivs[0].j_min_ns, ivs[1].j_min_ns);
      actCtx.fillStyle = 'rgba(255,114,98,0.18)';
      actCtx.fillRect(jToX(gapL), 14, jToX(gapR) - jToX(gapL), h - 46);
      actCtx.fillStyle = '#ff7262'; actCtx.font = '700 11px "Microsoft YaHei", sans-serif';
      actCtx.fillText('动作冲突断层!', jToX((gapL + gapR) * 0.5) - 34, 26);
    }
  }

  const colors = ['#78dcff', '#ffad60', '#c4a7ff'];
  ivs.forEach((iv, idx) => {
    const y = 44 + idx * 42;
    const x0 = jToX(iv.j_min_ns), x1 = jToX(iv.j_max_ns);
    actCtx.fillStyle = '#cfe2e4'; actCtx.font = '11px Consolas, monospace';
    actCtx.fillText(iv.label, 10, y + 14);
    actCtx.fillStyle = colors[idx % colors.length];
    actCtx.fillRect(x0, y, Math.max(8, x1 - x0), 20);
    actCtx.fillStyle = '#d8eaec'; actCtx.font = '700 10.5px Consolas, monospace';
    actCtx.fillText(`w=${iv.posterior_weight.toFixed(2)}`, Math.max(x0 + 10, x1) + 6, y + 14);
  });

  if (dec.final_impulse_ns !== null && dec.final_impulse_ns !== undefined) {
    const xf = jToX(dec.final_impulse_ns);
    actCtx.strokeStyle = '#b6f18e'; actCtx.lineWidth = 2.4;
    actCtx.beginPath(); actCtx.moveTo(xf, 14); actCtx.lineTo(xf, h - 28); actCtx.stroke();
    actCtx.fillStyle = '#b6f18e'; actCtx.font = '700 11px Consolas, monospace';
    actCtx.fillText(`J*=${dec.final_impulse_ns.toFixed(2)}`, xf + 5, h - 34);
  }
}

function selectScenario(idx) {
  curIdx = idx;
  animT = 0.0;
  document.querySelectorAll('#preset-bar button').forEach((b, i) => b.classList.toggle('active', i === idx));
  const sc = SCENARIOS[idx];
  const dec = sc.decision;
  document.getElementById('sc-sub').textContent = sc.subtitle;

  const banner = document.getElementById('status-banner');
  banner.className = 'status-banner ' + dec.decision_type;
  const labelMap = { execute: 'EXECUTE · 可靠执行', probe: 'PROBE · 冲突触发主动探针', abstain: 'ABSTAIN · 锁警安全拒答' };
  document.getElementById('status-title').textContent = labelMap[dec.decision_type];
  document.getElementById('status-budget').textContent = `探针预算 ${dec.budget_used} / ${dec.budget_max}`;

  const kvRows = [
    ['CV 视觉位置 y_hat', `${sc.cv_obs.y_hat_m.toFixed(3)} m (σ=${(sc.cv_obs.sigma_cv_m*1000).toFixed(1)} mm)`],
    ['最大可行概率 P_feas', `${(dec.max_feas_prob * 100).toFixed(1)}% (交集=${dec.overlap_satisfied ? '满足' : '冲突'})`],
    ['阶段一锁警状态', `${dec.stage1.status} | alarm_locked=${dec.stage1.alarm_locked}`],
    ['停时出口原因', dec.stop_reason],
    ['决策载荷', dec.decision_type === 'execute' ? `终局冲量 J* = ${dec.final_impulse_ns.toFixed(2)} N·s`
      : dec.decision_type === 'probe' ? `选定探针 ${dec.next_probe.probe_id} (${dec.next_probe.target_x_m} m)` : dec.abstain_reason]
  ];
  document.getElementById('kv-box').innerHTML = kvRows.map(([k, v]) => `<span>${k}</span><b>${v}</b>`).join('');

  const fams = ['N', 'W', 'S', 'F', 'T'];
  document.getElementById('post-grid').innerHTML = fams.map(f => {
    const p = (dec.stage1.family_probs && dec.stage1.family_probs[f]) || 0;
    return `<div class="pbar">${f}: ${(p*100).toFixed(0)}%<div class="fill" style="width:${(p*100).toFixed(0)}%"></div></div>`;
  }).join('');

  const voiBox = document.getElementById('voi-box');
  if (dec.candidate_voi) {
    voiBox.innerHTML = `<div style="color:#ffd29d;font-weight:700">冲突导向 VoI 候选探针打分（expected_voi=${dec.expected_voi.toFixed(2)}）</div>` +
      Object.entries(dec.candidate_voi).map(([k, v]) =>
        `<div class="voi-row"><span>${k}</span><div class="voi-track"><i style="width:${Math.min(100, v*260).toFixed(0)}%"></i></div><b>+${v.toFixed(2)}</b></div>`
      ).join('');
  } else {
    voiBox.innerHTML = `<span style="color:var(--muted)">当前出口无需额外探针：${dec.decision_type === 'execute' ? '动作集已满足可靠交集，直接执行' : '告警已锁死，严禁白探耗预算'}</span>`;
  }

  renderActionIntervals(sc);
  render3D(sc);
}

const bar = document.getElementById('preset-bar');
SCENARIOS.forEach((sc, idx) => {
  const b = document.createElement('button');
  b.type = 'button';
  b.id = 'pre-' + sc.key;
  b.textContent = sc.title.split('·')[0].trim();
  b.onclick = () => selectScenario(idx);
  bar.appendChild(b);
});

const cvStrip = document.getElementById('cv-strip');
if (CV_SUMMARY.available) {
  cvStrip.innerHTML = `
    <div class="cv-card"><small>CV 无接触防泄漏审计</small><b>${CV_SUMMARY.audit_status} (像素差=${CV_SUMMARY.max_abs_pixel_diff})</b></div>
    <div class="cv-card"><small>CV 无噪基准帧 MAE</small><b>${CV_SUMMARY.clean_mae_mm.toFixed(3)} mm</b></div>
    <div class="cv-card"><small>CV 模糊+加噪帧 MAE</small><b>${CV_SUMMARY.noisy_mae_mm.toFixed(3)} mm</b></div>
    <div class="cv-card"><small>机械臂遮挡拒检率</small><b>${(CV_SUMMARY.occlusion_rejection_rate*100).toFixed(1)}%</b></div>
    <div class="cv-card"><small>挡板状态视觉识别率（有效帧）</small><b>${(CV_SUMMARY.wall_accuracy_valid*100).toFixed(1)}%</b></div>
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
window.__w3v3SetZoom = z => { view.zoom = clampZoom(z); updateZoomLabel(); return view.zoom; };
window.__w3v3State = () => ({
  curIdx, key: SCENARIOS[curIdx].key, decision_type: SCENARIOS[curIdx].decision.decision_type,
  zoom: Number(view.zoom.toFixed(3)), strongFov: view.strongFov, wobble: view.wobble, anaglyph: view.anaglyph
});

updateZoomLabel();
selectScenario(0);
requestAnimationFrame(tick);
</script>
</body>
</html>
"""


def build_html() -> Dict[str, Any]:
    scenarios = _build_validated_scenarios()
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
