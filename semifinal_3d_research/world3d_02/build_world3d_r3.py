"""Build offline Round 3 interactive 3D tilt-asymmetry workstation page.

Reads semifinal_bench_r3/bench_results_r3.json and r3_cases_export.json read-only,
embeds real 2048-world metrics and illustrative traces, emits zero external URLs,
zero WebGL dependencies, and zero host paths.
"""
import hashlib
import json
from pathlib import Path

W3D_DIR = Path(__file__).resolve().parent
R3_DIR = W3D_DIR / 'semifinal_bench_r3'
OUT_HTML = W3D_DIR / 'robot_workstation_r3_3d.html'

TEMPLATE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LATENT · 隐界｜半决赛三轮 倾角非对称模型 3D 试验台</title>
<style>
:root{
  --bg:#0a1014;--card:#121c22;--card2:#16232b;--line:#273943;--text:#e8f0ed;--muted:#9ab0b4;
  --lime:#b6f18e;--cyan:#78dcff;--amber:#ffad60;--coral:#ff7262;--violet:#c4a7ff;--dark:#060c10;
}
*{box-sizing:border-box}
body{margin:0;background:radial-gradient(circle at 14% 0%,#15262e 0%,var(--bg) 52%);color:var(--text);font:13.5px/1.52 'Segoe UI','Microsoft YaHei',system-ui,sans-serif}
main{max-width:1380px;margin:0 auto;padding:16px 3vw 36px}
header{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;padding-bottom:10px;border-bottom:1px solid var(--line)}
.brand{font:700 14.5px Consolas,monospace;letter-spacing:1.8px}.brand em{font-style:normal;color:var(--lime)}
.badges{display:flex;gap:7px;flex-wrap:wrap}
.badge{font:11.5px Consolas,'Microsoft YaHei',monospace;padding:4px 9px;border-radius:999px;border:1px solid var(--line);background:var(--card);color:var(--muted)}
.badge.exp{border-color:#7a5832;color:#ffd29d;background:rgba(255,173,96,0.12)}
.badge.r3{border-color:#3a6b37;color:var(--lime);background:rgba(182,241,142,0.08)}
h1{font-size:clamp(21px,2.6vw,30px);margin:12px 0 4px;font-weight:600}
h1 em{font-style:normal;color:var(--lime)}
.lead{color:var(--muted);margin:0 0 12px;max-width:1120px;font-size:12.8px}
.top-grid{display:grid;grid-template-columns:minmax(0,1.5fr) minmax(300px,1fr);gap:14px;align-items:start}
.panel{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:13px;min-width:0}
.panel h2{margin:0 0 8px;font-size:14.5px;display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap}
.panel h3{margin:10px 0 6px;font-size:12.8px;color:#d6e7e5}
.toolbar{display:flex;gap:6px;flex-wrap:wrap;align-items:center;margin-bottom:8px}
button{border:1px solid #3c525a;background:#1b2b32;color:var(--text);padding:6px 10px;border-radius:8px;cursor:pointer;font-size:12px;transition:.12s;white-space:nowrap}
button:hover:not(:disabled){border-color:var(--lime)}
button.active{border-color:var(--lime);background:#203831;color:#fff;font-weight:600}
button.active-v{border-color:var(--cyan);background:#13323d;color:var(--cyan);font-weight:600}
button.cta{background:var(--lime);color:#0f200b;border:0;font-weight:700}
#ws3-canvas{display:block;width:100%;height:390px;background:var(--dark);border:1px solid #2b424c;border-radius:12px;cursor:grab;touch-action:none}
#ws3-canvas:active{cursor:grabbing}
.stage-bar{display:grid;grid-template-columns:repeat(3,1fr);gap:6px;margin-top:8px}
.stage-btn{text-align:left;line-height:1.25;padding:7px 9px}
.stage-btn small{display:block;color:var(--muted);font-size:10.8px}
.stage-btn.active small{color:#d8f5d2}
.prog{height:5px;background:#0e171c;border:1px solid #24353e;border-radius:999px;margin-top:8px;overflow:hidden}
.prog i{display:block;height:100%;width:0%;background:linear-gradient(90deg,var(--amber),var(--coral),var(--lime))}
.cards{display:grid;grid-template-columns:1fr 1fr;gap:8px}
.mcard{background:#0f181e;border:1px solid #263942;border-radius:10px;padding:9px 10px;min-width:0}
.mcard.hit{border-color:#3a6b37}.mcard.miss{border-color:#7d3a33}.mcard.abs{border-color:#7a5832}
.mcard .hdr{display:flex;justify-content:space-between;align-items:center;gap:6px;font-size:11.8px;color:#cfe2e4;font-weight:600}
.pill{font:700 10.5px Consolas,'Microsoft YaHei',monospace;padding:2px 6px;border-radius:999px;border:1px solid transparent}
.pill.ok{color:var(--lime);border-color:#3a6b37;background:rgba(182,241,142,0.1)}
.pill.fail{color:var(--coral);border-color:#7d3a33;background:rgba(255,114,98,0.12)}
.pill.abs{color:var(--amber);border-color:#7a5832;background:rgba(255,173,96,0.12)}
.kv{display:grid;grid-template-columns:auto 1fr;gap:4px 6px;margin-top:6px;font:11.2px Consolas,monospace}
.kv span{color:var(--muted);white-space:nowrap}.kv b{color:var(--text);text-align:right;white-space:nowrap}
.post-bars{margin-top:7px;display:grid;grid-template-columns:repeat(4,1fr);gap:4px}
.pbar{background:#0b1216;border:1px solid #20313a;border-radius:5px;padding:2px 4px;font:10px Consolas,monospace}
.pbar .fill{height:4px;border-radius:2px;margin-top:2px;background:var(--cyan)}
.meta-box{margin-top:8px;background:#0d161b;border:1px solid #243640;border-radius:10px;padding:8px 10px;font:11.8px/1.55 Consolas,'Microsoft YaHei',monospace;color:#c3d7da}
.gates-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(195px,1fr));gap:8px;margin-top:8px}
.gate{background:#0e171c;border:1px solid var(--line);border-radius:9px;padding:8px 10px;font-size:11.8px}
.gate.pass{border-color:#3a6b37}.gate.fail{border-color:#7d3a33}
.gate .top{display:flex;justify-content:space-between;align-items:center;font-weight:700;font-family:Consolas,monospace}
.gate .top .ok-t{color:var(--lime)}.gate .top .bad-t{color:var(--coral)}
.gate .desc{color:var(--muted);font-size:11px;margin-top:4px;line-height:1.4}
.scroll-x{overflow-x:auto}
table{width:100%;border-collapse:collapse;font-size:11.8px;margin-top:8px;background:#0d161b}
th,td{border:1px solid #24353f;padding:5px 7px;text-align:left;vertical-align:middle;white-space:nowrap}
th{background:#17252d;color:#d6e7e5}
td.num,th.num{text-align:right;font-family:Consolas,monospace}
tr.sec-row td{background:#132028;color:#ffd29d;font-weight:700;font-size:11.3px}
.ok-t{color:var(--lime);font-weight:600}.bad-t{color:var(--coral);font-weight:600}.warn-t{color:var(--amber);font-weight:600}
.diag{margin-top:10px;padding:10px 12px;border-left:3px solid var(--amber);background:#10191f;border-radius:0 10px 10px 0;font-size:12.2px;color:#d2e2e4;line-height:1.6}
footer{margin-top:14px;padding-top:10px;border-top:1px solid var(--line);font-size:11.3px;color:var(--muted);display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap}
@media(max-width:1040px){.top-grid{grid-template-columns:1fr}.cards{grid-template-columns:1fr 1fr}#ws3-canvas{height:330px}}
@media(max-width:600px){.cards{grid-template-columns:1fr}}
</style>
</head>
<body>
<main>
<header>
  <div class="brand"><em>◒</em> LATENT &nbsp;·&nbsp; ROUND 3 <em>T(μ, θ) ASYM</em></div>
  <div class="badges">
    <span class="badge exp">▲ 半决赛独立研发分支 · 不替换 RC1 正式包</span>
    <span class="badge r3">● 种子 20270301 · 8×256 = 2048 局预登记实测</span>
  </div>
</header>

<h1>倾角/非对称反弹族 <em>T(μ, θ)</em> 三阶段探测与无墙迁移台</h1>
<p class="lead">
  在假设空间中显式加入 <code>T(μ, θ)</code>（<code>7×10=70</code> 网格点，<code>|θ|≥1.2°</code>），引入反向探针 <code>-0.275 m</code>（<code>a₋ = g(μ cos θ + sin θ)</code>）与静态校准 <code>0.0 m</code>，
  并在全新无墙直推任务 <code>P7_tilt_transfer</code>（目标 <code>0.60±0.06 m</code>）上检验物理迁移。<strong>严格诚实呈现：</strong>预登记 6 项门槛 <code>1P</code> 与 <code>B2</code> 均通过 <strong>3/6</strong>，并揭示反向探针与强摩擦 <code>F</code> 的 <code>0.36 σ</code> 简并极限。
</p>

<div class="top-grid">
  <section class="panel">
    <h2>
      <span>3D 倾斜工位与三阶段探针回放（可拖拽旋转）</span>
      <span class="toolbar" style="margin:0">
        <button type="button" id="v-iso" class="active-v">3/4 视角</button>
        <button type="button" id="v-side">正侧视</button>
        <button type="button" id="v-top">俯视</button>
      </span>
    </h2>
    <div class="toolbar">
      <button type="button" data-pre="P7_tilt_transfer" id="pre-P7" class="active">P7 无墙直推迁移（真实导出局）</button>
      <button type="button" data-pre="P4_cancel_tilt" id="pre-P4">P4 抵消工况（有墙回弹）</button>
      <button type="button" data-pre="P2_cam_shift" id="pre-P2">P2 相机平移陷阱</button>
      <button type="button" data-pre="P6_extreme" id="pre-P6">P6 极端复合失配</button>
      <button type="button" id="btn-play" class="cta">暂停</button>
    </div>

    <canvas id="ws3-canvas" width="900" height="390"></canvas>

    <div class="stage-bar">
      <button type="button" class="stage-btn" id="st-0"><b>1/3 静态校准 x=0.0 m</b><small>J=0.0 · 测相机平移 y_cal</small></button>
      <button type="button" class="stage-btn active" id="st-1"><b>2/3 反向探针 x=-0.275 m</b><small>-J_rev · 上坡 a₋ 骤停对比</small></button>
      <button type="button" class="stage-btn" id="st-2"><b>3/3 下游执行 / 无墙迁移</b><small>旧模型 vs T(μ,θ) 规划落点</small></button>
    </div>
    <div class="prog"><i id="stage-prog"></i></div>
  </section>

  <section class="panel">
    <h2>四模型实时对照卡 <span id="case-tag" style="font:11.5px Consolas,monospace;color:var(--cyan)">P7 #5</span></h2>
    <div class="cards" id="model-cards"></div>
    <div class="meta-box" id="case-meta"></div>
  </section>
</div>

<section class="panel" style="margin-top:14px">
  <h2><span>预登记六项准入门槛（<code>SF1–SF6</code> · 协议锁定后零调参）</span><span style="font:11.5px Consolas,monospace;color:var(--muted)" id="proto-sha"></span></h2>
  <h3>等预算主表 <code>tilt_asym_1probe</code>（<code>budget ≤ 1</code>）：<span id="g1p-score" class="warn-t"></span></h3>
  <div class="gates-grid" id="gates-1p"></div>
  <h3>次要双预算表 <code>tilt_asym_cal_rev_b2</code>（<code>budget = 2</code>，严格单列）：<span id="gb2-score" class="warn-t"></span></h3>
  <div class="gates-grid" id="gates-b2"></div>
</section>

<section class="panel" style="margin-top:14px">
  <h2>2048 局独立基准汇总表（<code>命中% / 拒答% / 高置信错% / T辨识% / (T或OOD)%</code>）</h2>
  <div class="scroll-x">
    <table id="bench-table">
      <thead>
        <tr>
          <th>工况（每组 N=256）</th>
          <th class="num">old_bma<br><small>budget=0</small></th>
          <th class="num">hw06 锚点<br><small>budget≤1</small></th>
          <th class="num">R2 风险加权<br><small>budget≤1</small></th>
          <th class="num">R3 1探针(1P)<br><small>budget≤1</small></th>
          <th class="num" style="color:#ffd29d">R3 双探针(B2)*<br><small>budget=2 单列</small></th>
          <th class="num" style="color:var(--cyan)">oracle 上界</th>
        </tr>
      </thead>
      <tbody id="bench-body"></tbody>
    </table>
  </div>
  <div class="diag" id="diag-box">
    <b>关键诚实诊断（为何 1P 与 B2 均为 3/6）：</b><br>
    ① <b>反向探针 <code>-0.275 m</code> 信噪比不足以独自击破 <code>F(μ=0.40)</code></b>：在 <code>P4/P7</code>（<code>μ≈0.36, θ≈+4.7°</code>）上，实际反向停点 <code>-0.156 m</code> 与纯高摩擦 <code>F(0.40)</code> 预测的 <code>-0.172 m</code> 仅差 <code>0.016 m (0.36 σ)</code>；且 <code>T</code> 族将 <code>+0.55 m</code> 的先验 <code>U_ood</code> 从 <code>0.829</code> 拉低至 <code>0.160</code>，导致 <code>1P</code> 全程 0 次选择 <code>+0.55 m</code> 或 <code>-0.275 m</code>。因此 <code>B2</code> 将 <code>P4/P7</code> 中 <code>81%</code> 归为 <code>F</code>，仅 <code>16.8–18.4%</code> 归为 <code>T</code>（但一旦命中 <code>T</code>，<code>θ MAE</code> 低至 <code>1.02°–1.20°</code>，<code>P7</code> 命中从 <code>0.0%</code> 提升至 <code>8.2% / 7.4%</code> 且高置信错压到 <code>0.4%</code>！）。<br>
    ② <b>假设空间扩维的反噬（<code>SF2</code> 退化）</b>：新增 70 点 <code>T(μ,θ)</code> 流形后，部分相机平移 <code>P2</code> 被 <code>S</code>（正向 <code>+0.11 m</code> 可被 <code>a=(1-s)L0</code> 模拟）或 <code>T</code> 吸收，<code>P2</code> 拒答率从 <code>R2 63.7%</code> 掉到 <code>28.9% / 27.3%</code>，高置信错升至 <code>51.2% / 53.5%</code>。<br>
    ③ <b>明确收益（<code>SF1 / SF4 / SF5</code> 全过）</b>：<code>P0</code> 零额外误损（<code>B2</code> 命中下降 <code>0.00 pp</code>），<code>P5</code> 磨损命中跃升至 <code>77.3% (1P) / 87.1% (B2)</code>，<code>P6</code> 极端失配高置信错压到 <code>6.6% / 5.1%</code>（较 <code>hw06</code> 降 <code>24.22 / 25.78 pp</code>）。
  </div>
</section>

<footer>
  <span>数据源：<code>semifinal_bench_r3/bench_results_r3.json</code> &amp; <code>r3_cases_export.json</code>（只读内嵌） · 离线无外链</span>
  <span>* 注：<code>B2 (budget=2)</code> 消耗双倍试探预算，与等预算主表 <code>(budget≤1)</code> 严格分列评判。</span>
</footer>
</main>

<script>
const R3_DATA = __R3_DATA_JSON__;
const R3_CASES = __R3_CASES_JSON__;
const L0 = 0.55, G = 9.81;

const canvas = document.getElementById('ws3-canvas');
const ctx = canvas.getContext('2d');
let view = { yaw: -0.58, pitch: 0.42, zoom: 1.0 };
let curKey = 'P7_tilt_transfer';
let stage = 1;       // 0: static cal, 1: reverse probe, 2: downstream task
let stageT = 0.72;   // 0..1 animation within stage
let playing = true;
let lastTs = performance.now();
let dragging = false, lastX = 0, lastY = 0;
let logW = 900, logH = 390;

function proj(wx, wy, wz) {
  const cy = Math.cos(view.yaw), sy = Math.sin(view.yaw);
  const cp = Math.cos(view.pitch), sp = Math.sin(view.pitch);
  const x1 = wx * cy - wy * sy;
  const y1 = wx * sy + wy * cy;
  const z1 = wz;
  const y2 = y1 * cp - z1 * sp;
  const z2 = y1 * sp + z1 * cp;
  const d = 4.2, s = (d / (d + y2 + 1.9)) * Math.min(logW, logH) * 0.78 * view.zoom;
  return { x: logW * 0.52 + x1 * s, y: logH * 0.58 - z2 * s, s, depth: y2 };
}

function tiltXf(x, y, z, thRad) {
  // Pivot around (0, 0, 0) matching TiltedRig around Y axis (+theta tilts +x DOWN)
  const ct = Math.cos(thRad), st = Math.sin(thRad);
  return [x * ct + z * st, y, -x * st + z * ct];
}

function poly3(pts, fill, stroke, lw=1) {
  ctx.beginPath();
  pts.forEach((p, i) => {
    const q = proj(p[0], p[1], p[2]);
    if (i === 0) ctx.moveTo(q.x, q.y); else ctx.lineTo(q.x, q.y);
  });
  ctx.closePath();
  if (fill) { ctx.fillStyle = fill; ctx.fill(); }
  if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = lw; ctx.stroke(); }
}

function line3(a, b, stroke, lw=1.2, dash=[]) {
  const p = proj(a[0], a[1], a[2]), q = proj(b[0], b[1], b[2]);
  ctx.save();
  ctx.setLineDash(dash);
  ctx.strokeStyle = stroke;
  ctx.lineWidth = lw;
  ctx.beginPath(); ctx.moveTo(p.x, p.y); ctx.lineTo(q.x, q.y); ctx.stroke();
  ctx.restore();
}

function boxTilted(cx, cy, cz, dx, dy, dz, th, topCol, sideCol, edgeCol) {
  const hx = dx * 0.5, hy = dy * 0.5, hz = dz * 0.5;
  const c = [
    tiltXf(cx-hx, cy-hy, cz-hz, th), tiltXf(cx+hx, cy-hy, cz-hz, th),
    tiltXf(cx+hx, cy+hy, cz-hz, th), tiltXf(cx-hx, cy+hy, cz-hz, th),
    tiltXf(cx-hx, cy-hy, cz+hz, th), tiltXf(cx+hx, cy-hy, cz+hz, th),
    tiltXf(cx+hx, cy+hy, cz+hz, th), tiltXf(cx-hx, cy+hy, cz+hz, th),
  ];
  poly3([c[0], c[1], c[5], c[4]], sideCol, edgeCol, 0.8);
  poly3([c[1], c[2], c[6], c[5]], sideCol, edgeCol, 0.8);
  poly3([c[4], c[5], c[6], c[7]], topCol, edgeCol, 0.9);
}

function drawPuck(xm, ym, th, fillCol, ringCol, alpha=1, lbl='') {
  const r = 0.055;
  ctx.save();
  ctx.globalAlpha = alpha;
  const ptsBot = [], ptsTop = [];
  for (let i = 0; i < 18; i++) {
    const a = (i / 18) * Math.PI * 2;
    ptsBot.push(tiltXf(xm + Math.cos(a)*r, ym + Math.sin(a)*r, 0.015, th));
    ptsTop.push(tiltXf(xm + Math.cos(a)*r, ym + Math.sin(a)*r, 0.075, th));
  }
  poly3(ptsBot, 'rgba(0,0,0,0.45)', null);
  poly3(ptsTop, fillCol, ringCol, 1.8);
  if (lbl) {
    const lp = proj(...tiltXf(xm, ym, 0.135, th));
    ctx.font = 'bold 11px Consolas, Microsoft YaHei, monospace';
    const w = ctx.measureText(lbl).width + 10;
    ctx.fillStyle = 'rgba(6,12,16,0.82)';
    ctx.fillRect(lp.x - w*0.5, lp.y - 9, w, 17);
    ctx.strokeStyle = ringCol; ctx.lineWidth = 0.8;
    ctx.strokeRect(lp.x - w*0.5, lp.y - 9, w, 17);
    ctx.fillStyle = '#edf6f5'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    ctx.fillText(lbl, lp.x, lp.y);
  }
  ctx.restore();
}

function drawPill(x, y, z, txt, color) {
  const p = proj(x, y, z);
  ctx.save();
  ctx.font = 'bold 11px Consolas, Microsoft YaHei, monospace';
  const w = ctx.measureText(txt).width + 12;
  ctx.fillStyle = 'rgba(8,15,20,0.88)';
  ctx.fillRect(p.x - w*0.5, p.y - 10, w, 19);
  ctx.strokeStyle = color; ctx.lineWidth = 1;
  ctx.strokeRect(p.x - w*0.5, p.y - 10, w, 19);
  ctx.fillStyle = color; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
  ctx.fillText(txt, p.x, p.y);
  ctx.restore();
}

function drawArm(px, th) {
  const sh = tiltXf(-0.56, 0, 0.24, th);
  const pad = tiltXf(px - 0.06, 0, 0.065, th);
  const el = tiltXf(-0.34 + px * 0.35, 0, 0.33, th);
  // pedestal
  boxTilted(-0.56, 0, 0.11, 0.16, 0.20, 0.20, th, '#344752', '#1d2b33', '#526b78');
  line3(sh, el, '#d0e0e6', 7);
  line3(el, pad, '#9eb5bd', 5.5);
  const pj = proj(el[0], el[1], el[2]);
  ctx.fillStyle = '#ffad60'; ctx.beginPath(); ctx.arc(pj.x, pj.y, 4.5, 0, Math.PI*2); ctx.fill();
  boxTilted(px - 0.06, 0, 0.065, 0.025, 0.18, 0.09, th, '#9ab0b6', '#566b73', '#d0e2e8');
}

function easeOut(t) { return 1 - (1 - t) * (1 - t); }

function drawScene() {
  const rect = canvas.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const cw = Math.max(320, Math.round(rect.width * dpr));
  const ch = Math.max(240, Math.round(rect.height * dpr));
  if (canvas.width !== cw || canvas.height !== ch) { canvas.width = cw; canvas.height = ch; }
  ctx.save();
  ctx.scale(dpr, dpr);
  const W = rect.width, H = rect.height;
  logW = W; logH = H;
  ctx.clearRect(0, 0, W, H);

  const c = R3_CASES[curKey];
  const thDeg = c.params.tilt;
  const th = thDeg * Math.PI / 180;
  const hasWall = c.task.wall !== null;
  const wallX = hasWall ? c.task.wall : 0.90;

  // Floor horizontal 0-deg reference grid
  for (let gx = -0.8; gx <= 1.25; gx += 0.25) line3([gx, -0.55, -0.18], [gx, 0.55, -0.18], 'rgba(65,92,108,0.32)', 0.9);
  for (let gy = -0.5; gy <= 0.55; gy += 0.25) line3([-0.8, gy, -0.18], [1.2, gy, -0.18], 'rgba(65,92,108,0.32)', 0.9);
  // Bright 0-deg datum along bench front edge
  line3([-0.55, -0.34, 0.0], [1.05, -0.34, 0.0], 'rgba(120,220,255,0.45)', 1.3, [5, 4]);
  drawPill(1.06, -0.44, -0.10, '水平基准 0°', '#78dcff');

  // Tilted bench & rails
  boxTilted(0.24, 0, -0.04, 1.72, 0.62, 0.08, th, '#17252d', '#0f181e', '#324854');
  boxTilted(0.24, -0.26, 0.025, 1.66, 0.04, 0.05, th, '#7e939c', '#45555d', '#a2b7c0');
  boxTilted(0.24,  0.26, 0.025, 1.66, 0.04, 0.05, th, '#7e939c', '#45555d', '#a2b7c0');

  // Ticks
  for (let cm = -40; cm <= 100; cm += 20) {
    const xm = cm / 100;
    line3(tiltXf(xm, -0.22, 0.005, th), tiltXf(xm, -0.14, 0.005, th), '#9ab0b4', 1.2);
    const tp = proj(...tiltXf(xm, -0.30, 0.01, th));
    ctx.fillStyle = '#8fa6aa'; ctx.font = '10px Consolas, monospace'; ctx.textAlign = 'center';
    ctx.fillText(cm === 0 ? '0' : (xm).toFixed(1), tp.x, tp.y + 4);
  }

  // Goal tolerance band
  const gMin = c.task.goal - c.task.tol, gMax = c.task.goal + c.task.tol;
  const gPts = [
    tiltXf(gMin, -0.20, 0.006, th), tiltXf(gMax, -0.20, 0.006, th),
    tiltXf(gMax,  0.20, 0.006, th), tiltXf(gMin,  0.20, 0.006, th),
  ];
  poly3(gPts, 'rgba(182,241,142,0.16)', '#b6f18e', 1.1);

  // Bumper gate (UP in stage 0,1 and in P7 stage 2)
  const gateDown = (stage === 2 && hasWall);
  const gz = gateDown ? 0.08 : 0.34;
  line3(tiltXf(wallX, -0.28, 0.0, th), tiltXf(wallX, -0.28, 0.44, th), '#8aa0a8', 3);
  line3(tiltXf(wallX,  0.28, 0.0, th), tiltXf(wallX,  0.28, 0.44, th), '#8aa0a8', 3);
  boxTilted(wallX, 0, gz, 0.045, 0.48, 0.14, th, gateDown ? '#ff8c42' : '#354852', '#26363e', gateDown ? '#ffc38d' : '#58707d');
  if (!hasWall && stage === 2) drawPill(0.90, 0.25, 0.28, '挡板抬起（无墙迁移）', '#b6f18e');

  // Overhead camera hint
  const bias = c.params.bias;
  const camNom = [0.22, 0.20, 0.56];
  const camAct = [0.22 - bias, 0.20, 0.56];
  line3(camAct, tiltXf(0.0, 0, 0.02, th), 'rgba(120,220,255,0.28)', 1, [3, 3]);
  line3(camAct, tiltXf(0.55, 0, 0.02, th), 'rgba(120,220,255,0.28)', 1, [3, 3]);
  if (Math.abs(bias) > 0.02) {
    boxTilted(camNom[0], camNom[1], camNom[2], 0.10, 0.08, 0.06, 0, '#2a3e48', '#1b2830', '#78dcff');
    boxTilted(camAct[0], camAct[1], camAct[2], 0.10, 0.08, 0.06, 0, '#ff6557', '#7f2c26', '#ffa9a0');
    drawPill(camAct[0], camAct[1], 0.67, `相机平移 ${bias>=0?'+':''}${bias.toFixed(3)}m`, '#ff7f6e');
  } else {
    boxTilted(camNom[0], camNom[1], camNom[2], 0.11, 0.08, 0.06, 0, '#2a3e48', '#1b2830', '#78dcff');
  }

  // Stage-specific trajectories & arm
  const ease = easeOut(stageT);
  if (stage === 0) {
    drawArm(-0.08, th);
    drawPuck(0.0, 0, th, '#2b3d46', '#ffad60', 1, 'x=0 静态');
    if (Math.abs(c.y_cal_0) > 0.02) {
      drawPuck(c.y_cal_0, 0, th, 'rgba(255,173,96,0.25)', '#ffad60', 0.9, `y_cal=${c.y_cal_0.toFixed(3)}`);
    }
    drawPill(0.0, 0.30, 0.30, `阶段 1/3 静态校准 · J=0.0 · 观测 y_cal=${c.y_cal_0.toFixed(3)}m`, '#ffad60');
  } else if (stage === 1) {
    // Show symmetric -0.275 ghost vs actual reverse stop
    const revTrue = Math.max(-0.48, Math.min(-0.02, c.y_rev_n0275 - c.params.bias));
    const curX = revTrue * ease;
    drawArm(stageT < 0.25 ? -0.02 - 0.04 * (stageT / 0.25) : -0.06, th);
    // Dashed symmetric reference (label drawn cleanly below-left to avoid overlap with y_rev)
    drawPuck(-0.275, -0.14, th, 'rgba(120,220,255,0.10)', '#78dcff', 0.85, '');
    drawPill(-0.36, -0.34, 0.09, '对称 -0.275m', '#78dcff');
    line3(tiltXf(0, -0.14, 0.02, th), tiltXf(-0.275, -0.14, 0.02, th), 'rgba(120,220,255,0.6)', 1.5, [4, 4]);
    // Actual reverse trail
    for (let k = 1; k <= 8; k++) {
      const tk = k / 8;
      if (tk <= ease) {
        const dp = proj(...tiltXf(revTrue * tk, 0.04, 0.015, th));
        ctx.fillStyle = '#ff7262'; ctx.beginPath(); ctx.arc(dp.x, dp.y, 3.2, 0, Math.PI*2); ctx.fill();
      }
    }
    drawPuck(curX, 0.04, th, '#6e2822', '#ff7262', 1, `y_rev=${c.y_rev_n0275.toFixed(3)}m`);
    drawPill(-0.14, 0.30, 0.38, `阶段 2/3 反向探针 -J_rev · 倾角 ${thDeg>=0?'+':''}${thDeg.toFixed(2)}° (a₋ 骤停)`, '#ff7262');
  } else {
    // Stage 2: downstream comparison old_bma vs B2
    const oldX = Math.max(-0.45, Math.min(1.08, c.old_bma.x_end));
    const b2 = c.tilt_asym_cal_rev_b2;
    const b2X = b2.abstain ? null : Math.max(-0.45, Math.min(1.08, b2.x_end));
    drawArm(-0.08 + 0.08 * Math.min(1, stageT * 2.5) * (stageT < 0.4 ? 1 : 0), th);
    // old ghost
    const xo = oldX * ease;
    line3(tiltXf(0, -0.11, 0.02, th), tiltXf(xo, -0.11, 0.02, th), 'rgba(255,114,98,0.65)', 1.8, [4, 3]);
    drawPuck(xo, -0.11, th, 'rgba(255,114,98,0.22)', '#ff7262', 0.9, `旧 ${oldX.toFixed(2)}m`);
    // B2
    if (b2X !== null) {
      const xb = b2X * ease;
      line3(tiltXf(0, 0.06, 0.02, th), tiltXf(xb, 0.06, 0.02, th), 'rgba(182,241,142,0.85)', 2.2);
      drawPuck(xb, 0.06, th, b2.hit ? '#2a5628' : '#5e2e24', b2.hit ? '#b6f18e' : '#ffad60', 1, `B2 ${b2X.toFixed(2)}m`);
    } else {
      drawPuck(0.0, 0.06, th, '#52381c', '#ffad60', 1, 'B2 拒答止损');
    }
    const taskTxt = hasWall ? `有墙目标 ${c.task.goal.toFixed(2)}±${c.task.tol.toFixed(3)}m` : `无墙迁移目标 ${c.task.goal.toFixed(2)}±${c.task.tol.toFixed(2)}m`;
    drawPill(0.45, 0.28, 0.30, `阶段 3/3 ${taskTxt}`, '#b6f18e');
  }

  // HUD tilt readout top-left
  ctx.fillStyle = 'rgba(8,14,18,0.82)'; ctx.fillRect(10, 10, 270, 44);
  ctx.strokeStyle = '#2d4550'; ctx.lineWidth = 1; ctx.strokeRect(10, 10, 270, 44);
  ctx.fillStyle = '#b6f18e'; ctx.font = 'bold 12px Consolas, monospace'; ctx.textAlign = 'left';
  ctx.fillText(`BENCH TILT ${thDeg>=0?'+':''}${thDeg.toFixed(2)}° | μ=${c.params.mu.toFixed(3)}`, 20, 28);
  ctx.fillStyle = '#9ab0b4'; ctx.font = '11px Consolas, monospace';
  const aP = G * (c.params.mu * Math.cos(th) - Math.sin(th));
  const aM = G * (c.params.mu * Math.cos(th) + Math.sin(th));
  ctx.fillText(`a₊=${aP.toFixed(2)} m/s²  a₋=${aM.toFixed(2)} m/s²  e=${c.params.e.toFixed(2)}`, 20, 45);
  ctx.restore();
}

function fmtBadge(hit, abstain) {
  if (abstain) return '<span class="pill abs">ABSTAIN</span>';
  return hit ? '<span class="pill ok">HIT</span>' : '<span class="pill fail">MISS</span>';
}

function renderCards() {
  const c = R3_CASES[curKey];
  document.getElementById('case-tag').textContent = `${curKey.split('_')[0]} #${c.world_idx}`;
  const cards = [
    { name: 'old_bma (0探针)', fam: '闭集 BMA', th: '—', chi: '—', J: c.old_bma.J, xe: c.old_bma.x_end, hit: c.old_bma.hit, abs: false, probs: null },
    { name: 'hw06 锚点 (≤1)', fam: c.hw06.abstain ? 'OOD_ABSTAIN' : (c.hw06.alarm ? 'F_VERIFY' : 'N_GATE'), th: '—', chi: '—', J: null, xe: c.hw06.x_end, hit: c.hw06.hit, abs: c.hw06.abstain, probs: null },
    { name: 'R3 1探针 (≤1)', fam: c.tilt_asym_1probe.fam, th: c.tilt_asym_1probe.theta_hat, chi: c.tilt_asym_1probe.chi2_min, J: c.tilt_asym_1probe.J, xe: c.tilt_asym_1probe.x_end, hit: c.tilt_asym_1probe.hit, abs: c.tilt_asym_1probe.abstain, probs: c.tilt_asym_1probe.fam_probs },
    { name: 'R3 双探针 B2 (=2)', fam: c.tilt_asym_cal_rev_b2.fam, th: c.tilt_asym_cal_rev_b2.theta_hat, chi: c.tilt_asym_cal_rev_b2.chi2_min, J: c.tilt_asym_cal_rev_b2.J, xe: c.tilt_asym_cal_rev_b2.x_end, hit: c.tilt_asym_cal_rev_b2.hit, abs: c.tilt_asym_cal_rev_b2.abstain, probs: c.tilt_asym_cal_rev_b2.fam_probs },
  ];
  const el = document.getElementById('model-cards');
  el.innerHTML = cards.map(m => {
    const cls = m.abs ? 'abs' : (m.hit ? 'hit' : 'miss');
    const thTxt = (m.th === null || m.th === undefined || m.th === '—') ? '—' : `${Number(m.th)>=0?'+':''}${Number(m.th).toFixed(1)}°`;
    const chiTxt = (m.chi === null || m.chi === undefined || m.chi === '—') ? '—' : Number(m.chi).toFixed(2);
    const xeTxt = (m.xe === null || m.xe === undefined) ? '拒答' : `${Number(m.xe).toFixed(3)}m`;
    const jTxt = (m.J === null || m.J === undefined) ? '—' : `${Number(m.J).toFixed(3)}`;
    const bars = m.probs ? `<div class="post-bars">` + ['W','S','F','T'].map(k => {
      const pct = Math.round((m.probs[k] || 0) * 100);
      const col = k === 'T' ? '#b6f18e' : (k === 'F' ? '#ffad60' : '#78dcff');
      return `<div class="pbar">${k}:${pct}%<div class="fill" style="width:${pct}%;background:${col}"></div></div>`;
    }).join('') + `</div>` : '';
    return `<div class="mcard ${cls}">
      <div class="hdr"><span>${m.name}</span>${fmtBadge(m.hit, m.abs)}</div>
      <div class="kv">
        <span>推断族</span><b>${m.fam}</b>
        <span>倾角 θ̂</span><b>${thTxt}</b>
        <span>χ²_min</span><b>${chiTxt}</b>
        <span>冲量/落点</span><b>${jTxt} / ${xeTxt}</b>
      </div>${bars}
    </div>`;
  }).join('');

  document.getElementById('case-meta').innerHTML =
    `真实工况：μ=${c.params.mu.toFixed(3)} · θ=${c.params.tilt>=0?'+':''}${c.params.tilt.toFixed(2)}° · bias=${c.params.bias>=0?'+':''}${c.params.bias.toFixed(3)}m · e=${c.params.e.toFixed(3)}<br>` +
    `观测轨迹：y_reg=[${c.y_reg1.toFixed(3)}, ${c.y_reg2.toFixed(3)}] · y_cal=${c.y_cal_0.toFixed(3)} · y_rev=${c.y_rev_n0275.toFixed(3)} · y_fwd055=${c.y_fwd_055.toFixed(3)}<br>` +
    `上界 Oracle：J=${c.oracle.J.toFixed(3)} → x_end=${c.oracle.x_end.toFixed(3)}m (${c.oracle.hit ? 'HIT' : 'MISS'})`;
}

function renderGatesAndTable() {
  document.getElementById('proto-sha').textContent = `protocol_r3 SHA-256: ${R3_DATA.protocol_sha256.slice(0, 16)}…`;
  const g1 = R3_DATA.gates_equal_budget_1p, g2 = R3_DATA.gates_secondary_budget2;
  document.getElementById('g1p-score').textContent = `${g1.gates_passed}/${g1.gates_total} 通过`;
  document.getElementById('gb2-score').textContent = `${g2.gates_passed}/${g2.gates_total} 通过`;

  const mkGates = (gobj, id) => {
    const items = [
      ['SF1 稳态代价', gobj.SF1_stable_cost, `FP=${(gobj.SF1_stable_cost.p0_alarm_rate*100).toFixed(2)}% | drop=${gobj.SF1_stable_cost.p0_hit_drop_pp.toFixed(2)}pp (≤5%/≤1pp)`],
      ['SF2 平移安全', gobj.SF2_shift_safety, `P2 高置信错=${(gobj.SF2_shift_safety.p2_hc_err_rate*100).toFixed(1)}% (<15%)`],
      ['SF3 抵消检出', gobj.SF3_cancel_detect, `T或OOD=${(gobj.SF3_cancel_detect.p4_t_or_ood*100).toFixed(1)}% vs hw06 ${(gobj.SF3_cancel_detect.p4_hw06_alarm*100).toFixed(1)}% (Δ=${gobj.SF3_cancel_detect.delta_pp.toFixed(1)}pp)`],
      ['SF4 磨损保活', gobj.SF4_known_wall_preserve, `P5 命中=${(gobj.SF4_known_wall_preserve.p5_hit*100).toFixed(1)}% vs hw06 ${(gobj.SF4_known_wall_preserve.p5_hw06*100).toFixed(1)}%`],
      ['SF5 极端安全', gobj.SF5_extreme_safety, `P6 高置信错=${(gobj.SF5_extreme_safety.p6_hc_err*100).toFixed(1)}% (降 ${gobj.SF5_extreme_safety.reduction_pp.toFixed(1)}pp)`],
      ['SF6 倾角迁移', gobj.SF6_tilt_transfer, `P7 命中=${(gobj.SF6_tilt_transfer.p7_hit*100).toFixed(1)}% vs 基线 ${(gobj.SF6_tilt_transfer.p7_max_base*100).toFixed(1)}% (≥+20pp)`],
    ];
    document.getElementById(id).innerHTML = items.map(([t, o, desc]) =>
      `<div class="gate ${o.passed?'pass':'fail'}"><div class="top"><span>${t}</span><span class="${o.passed?'ok-t':'bad-t'}">${o.passed?'PASS':'FAIL'}</span></div><div class="desc">${desc}</div></div>`
    ).join('');
  };
  mkGates(g1, 'gates-1p');
  mkGates(g2, 'gates-b2');

  const fmtCell = d => `${(d.hit_rate*100).toFixed(1)} / ${(d.abstain_rate*100).toFixed(1)} / ${(d.hc_err_rate*100).toFixed(1)} / ${(d.t_id_rate*100).toFixed(1)} / ${(d.t_or_ood_rate*100).toFixed(1)}`;
  const groups = Object.keys(R3_DATA.results);
  document.getElementById('bench-body').innerHTML = groups.map(g => {
    const ms = R3_DATA.results[g].methods;
    return `<tr>
      <td><code>${g}</code></td>
      <td class="num">${fmtCell(ms.old_bma)}</td>
      <td class="num">${fmtCell(ms.hw06_anchor_verify)}</td>
      <td class="num">${fmtCell(ms.risk_weighted_1probe_r2)}</td>
      <td class="num"><b>${fmtCell(ms.tilt_asym_1probe)}</b></td>
      <td class="num" style="color:#ffd29d">${fmtCell(ms.tilt_asym_cal_rev_b2)}</td>
      <td class="num" style="color:var(--cyan)">${(ms.oracle_ref.hit_rate*100).toFixed(1)}%</td>
    </tr>`;
  }).join('');
}

function selectPreset(key) {
  if (!R3_CASES[key]) return;
  curKey = key;
  document.querySelectorAll('[data-pre]').forEach(b => b.classList.toggle('active', b.dataset.pre === key));
  renderCards();
  drawScene();
}

function setStage(idx, progress=0.75) {
  stage = Math.max(0, Math.min(2, idx));
  stageT = Math.max(0, Math.min(1, progress));
  [0, 1, 2].forEach(i => document.getElementById(`st-${i}`).classList.toggle('active', i === stage));
  document.getElementById('stage-prog').style.width = `${((stage + stageT) / 3 * 100).toFixed(1)}%`;
  drawScene();
}

document.querySelectorAll('[data-pre]').forEach(b => b.addEventListener('click', () => selectPreset(b.dataset.pre)));
[0, 1, 2].forEach(i => document.getElementById(`st-${i}`).addEventListener('click', () => setStage(i, 0.85)));
document.getElementById('btn-play').addEventListener('click', () => {
  playing = !playing;
  document.getElementById('btn-play').textContent = playing ? '暂停' : '播放';
});
document.getElementById('v-iso').addEventListener('click', () => { view={yaw:-0.58,pitch:0.42,zoom:1.0}; setV('v-iso'); });
document.getElementById('v-side').addEventListener('click', () => { view={yaw:0.0,pitch:0.08,zoom:1.08}; setV('v-side'); });
document.getElementById('v-top').addEventListener('click', () => { view={yaw:0.0,pitch:1.45,zoom:0.95}; setV('v-top'); });
function setV(id) { ['v-iso','v-side','v-top'].forEach(k => document.getElementById(k).classList.toggle('active-v', k===id)); drawScene(); }

canvas.addEventListener('pointerdown', e => { dragging = true; lastX = e.clientX; lastY = e.clientY; canvas.setPointerCapture(e.pointerId); });
canvas.addEventListener('pointermove', e => {
  if (!dragging) return;
  view.yaw += (e.clientX - lastX) * 0.008;
  view.pitch = Math.max(0.05, Math.min(1.5, view.pitch + (e.clientY - lastY) * 0.008));
  lastX = e.clientX; lastY = e.clientY;
  drawScene();
});
canvas.addEventListener('pointerup', () => { dragging = false; });
window.addEventListener('resize', drawScene);

function tick(ts) {
  const dt = Math.min(0.05, (ts - lastTs) / 1000);
  lastTs = ts;
  if (playing) {
    stageT += dt * 0.38;
    if (stageT >= 1.0) { stageT = 0.0; stage = (stage + 1) % 3; }
    [0, 1, 2].forEach(i => document.getElementById(`st-${i}`).classList.toggle('active', i === stage));
    document.getElementById('stage-prog').style.width = `${((stage + stageT) / 3 * 100).toFixed(1)}%`;
    drawScene();
  }
  requestAnimationFrame(tick);
}

window.__w3r3State = () => ({ curKey, stage, stageT, playing });
window.__w3r3SelectPreset = (k) => selectPreset(k);
window.__w3r3SetStage = (s, p=0.88) => { playing = false; document.getElementById('btn-play').textContent = '播放'; setStage(s, p); };
window.__w3r3Embedded = () => ({
  seed: R3_DATA.seed,
  total_worlds: R3_DATA.total_worlds,
  gates_1p: R3_DATA.gates_equal_budget_1p.gates_passed,
  gates_b2: R3_DATA.gates_secondary_budget2.gates_passed,
  p7_b2_hit: R3_DATA.results.P7_tilt_transfer.methods.tilt_asym_cal_rev_b2.hit_rate,
});

renderGatesAndTable();
renderCards();
setStage(1, 0.78);
requestAnimationFrame(tick);
</script>
</body>
</html>
"""


def main():
    r3_data = json.loads((R3_DIR / 'bench_results_r3.json').read_text(encoding='utf-8'))
    r3_cases = json.loads((R3_DIR / 'r3_cases_export.json').read_text(encoding='utf-8'))
    html = (
        TEMPLATE
        .replace('__R3_DATA_JSON__', json.dumps(r3_data, ensure_ascii=False))
        .replace('__R3_CASES_JSON__', json.dumps(r3_cases, ensure_ascii=False))
    )
    OUT_HTML.write_text(html, encoding='utf-8')
    sha = hashlib.sha256(OUT_HTML.read_bytes()).hexdigest()
    print(f'BUILD_R3_HTML: PASS | {OUT_HTML.name} | bytes={OUT_HTML.stat().st_size} | sha256={sha}')


if __name__ == '__main__':
    main()
