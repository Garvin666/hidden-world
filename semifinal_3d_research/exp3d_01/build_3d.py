"""Build an isolated experimental 3D-linked copy of RC1's Act 3 mechanism demo.

Reads tasks/五人冲刺_01/C/src01/demo_v021/index.html read-only and injects a
zero-dependency Canvas-2D 3D projection viewport directly linked to window.__a3State().
Does NOT touch src01/, demo_v021/, or 交付/初赛候选_01/.

Output: tasks/五人冲刺_01/C/exp3d_01/index_3d.html
"""
import hashlib
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
C_DIR = EXP_DIR.parent
SRC_HTML = C_DIR / 'src01/demo_v021/index.html'
OUT_HTML = EXP_DIR / 'index_3d.html'

EXPECTED_SRC_SHA = '6024702a22dc9fe060118dd267eeb2a3344f332a8d64621361a425d9f521200e'

EXTRA_CSS = """
<style id="a3-3d-styles">
.exp3d-banner{background:rgba(255,173,96,0.12);border:1px solid #7a5832;color:#ffcf99;border-radius:10px;padding:8px 12px;margin:12px 0 6px;font-size:12.5px;display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap}
.exp3d-box{background:#0f181c;border:1px solid #2d444d;border-radius:12px;padding:14px;margin-top:14px;max-width:100%;overflow:hidden}
.exp3d-head{display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:8px}
.exp3d-head h3{margin:0;font-size:14px;color:#d9f0ed}
.exp3d-hud{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:8px;margin:8px 0}
.exp3d-cell{background:#122026;border:1px solid #263940;border-radius:8px;padding:7px 10px;font-size:12px;min-width:0;overflow-wrap:anywhere}
.exp3d-cell b{display:block;color:#b6f18e;font:600 12px/1.35 Consolas,'Microsoft YaHei',monospace;margin-top:2px}
.exp3d-cell b.warn{color:#ffad60}
.exp3d-cell b.bad{color:#ff7f6e}
.exp3d-cell b.cyan{color:#78dcff}
#a3-3d-canvas{display:block;width:100%;height:340px;background:#080f12;border:1px solid #2b414a;border-radius:10px;cursor:grab;touch-action:none}
#a3-3d-canvas:active{cursor:grabbing}
.exp3d-controls{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-top:8px}
.exp3d-controls button{font-size:12px;padding:6px 10px}
.exp3d-controls button.active{background:#78dcff;color:#082028;border-color:#78dcff;font-weight:700}
.exp3d-timeline{display:flex;align-items:center;gap:8px;flex:1 1 240px;min-width:190px;font-size:12px;color:#9cb0b1;white-space:nowrap}
.exp3d-timeline input[type=range]{flex:1 1 auto;min-width:80px;margin:0}
.exp3d-note{font-size:11.5px;color:#9cb0b1;margin:8px 0 0;line-height:1.55}
@media(max-width:520px){#a3-3d-canvas{height:240px}.exp3d-hud{grid-template-columns:1fr}}
</style>
"""

EXTRA_HTML = """
<div id="a3-3d-section" class="exp3d-box">
  <div class="exp3d-banner">
    <span><strong>新副本三维联动试验（独立于 RC1 正式包）</strong> · 零依赖 Canvas 3D 投影 · 与上方状态机实时同源</span>
    <span class="mono" id="a3-3d-sync-badge">等待封存</span>
  </div>
  <div class="exp3d-head">
    <h3>三维工位联动视口（传感器坐标系 ↔ 揭晓后真实物理双轨）</h3>
    <span class="mono" id="a3-3d-phase-lbl" style="font-size:12px;color:#78dcff">01 / SETUP</span>
  </div>
  <div class="exp3d-hud">
    <div class="exp3d-cell">选择原因<b id="a3-3d-reason" class="cyan">等待封存共同预测</b></div>
    <div class="exp3d-cell">探针预算<b id="a3-3d-budget">1 / 1 可用</b></div>
    <div class="exp3d-cell">行动变化<b id="a3-3d-action" class="cyan">尚未触发行动</b></div>
    <div class="exp3d-cell">三维数值同步误差<b id="a3-3d-sync">0.000000 m · 待开始</b></div>
  </div>
  <canvas id="a3-3d-canvas"></canvas>
  <div class="exp3d-controls">
    <button id="a3-3d-view-iso" class="active" type="button">等轴 3D</button>
    <button id="a3-3d-view-top" type="button">正俯视</button>
    <button id="a3-3d-view-cam" type="button">相机视角</button>
    <button id="a3-3d-replay-btn" type="button">重播 3D 动作</button>
    <button id="a3-3d-export-btn" type="button">导出 Blender 联动快照 (.json)</button>
    <label class="exp3d-timeline" for="a3-3d-t">动画进度<input type="range" id="a3-3d-t" min="0" max="100" step="1" value="100"><output id="a3-3d-to" class="mono">100%</output></label>
  </div>
  <p class="exp3d-note" id="a3-3d-foot">
    拖动画面可旋转视角。<code>01 SETUP</code>–<code>03 FREE</code> 仅显示传感器读数（不泄漏隐藏真值）；<code>04 DONE</code> 后再揭晓双轨真实物理位置与相机平移矢量 Δa。若同步误差 &gt; 1e-6 m 将触发红警并建议退回 RC1。此视口为工具性展示，不改变正式统计结论。
  </p>
</div>
"""

EXTRA_JS = r"""
<script id="a3-3d-script">
(function(){
  const cv = document.getElementById('a3-3d-canvas');
  if (!cv) return;

  const VIEW_PRESETS = {
    iso: { yaw: -0.32, pitch: 0.68, scale: 1.08, label: '等轴 3D' },
    top: { yaw: 0.0,   pitch: 1.48, scale: 1.08, label: '正俯视' },
    cam: { yaw: 0.0,   pitch: 1.06, scale: 1.04, label: '相机视角' },
  };

  let viewMode = 'iso';
  let yaw = VIEW_PRESETS.iso.yaw;
  let pitch = VIEW_PRESETS.iso.pitch;
  let viewScale = VIEW_PRESETS.iso.scale;
  let animT = 1.0;
  let animRaf = 0;
  let dragging = false, lastX = 0, lastY = 0;
  let lastSnapshot = null;

  function computeMetricsFromState(st){
    if (!st){
      return {
        phase: 'setup',
        mode: typeof a3Mode !== 'undefined' ? a3Mode : 'pairF',
        budgetRemaining: 1,
        reason: '等待封存共同预测 0.550 ± 0.099 m',
        actionChange: '尚未触发试探或决策',
        truthRevealed: false,
        stateYFree: null, scene3dSensorYFree: null, diffFree: null,
        stateYReg: null, scene3dSensorYReg: null, diffReg: null,
        trueFree: null, trueReg: null,
        muRef: MU0, eTrue: E0, aTrue: 0, sTrue: 1,
        anchor: null, decision: null, syncOk: true, maxDiff: 0
      };
    }

    const truthRevealed = (st.phase === 'done' && !!st.truth);
    const budgetRemaining = st.budgetUsed ? 0 : 1;
    let sceneFree = null, sceneReg = null, trueFree = null, trueReg = null;
    let muRef = MU0, eTrue = E0, aTrue = 0, sTrue = 1;

    if (st.phase === 'free' || st.phase === 'verifying' || st.phase === 'done'){
      sceneFree = st.yFree;
    }
    if (st.phase === 'done'){
      sceneReg = st.yReg;
      if (st.truth){
        muRef = st.truth.mu_ref;
        eTrue = st.truth.e;
        aTrue = st.truth.a;
        sTrue = st.truth.s;
        trueFree = (J_ANCHOR * J_ANCHOR) / (2 * M0 * M0 * muRef * G);
        trueReg = stopX(M0, muRef, eTrue, J0, L0)[0];
      }
    }

    const diffFree = (st.yFree != null && sceneFree != null) ? Math.abs(sceneFree - st.yFree) : null;
    const diffReg = (st.yReg != null && sceneReg != null) ? Math.abs(sceneReg - st.yReg) : null;
    const maxDiff = Math.max(diffFree || 0, diffReg || 0);
    const syncOk = maxDiff <= 1e-6;

    let reason = '已封存共同预测 0.550 ± 0.099 m（N/W/S 无墙滑行重合）';
    let actionChange = '锁定等待唯一自由滑行探针';
    if (st.phase === 'free'){
      if (st.anchor && st.anchor.kind === 'within'){
        reason = '自由读数落入区间 [0.451, 0.649] m，未触发假设外';
        actionChange = '保留原闭集模型（不修正、存在漏检风险）';
      } else if (st.anchor && st.anchor.kind === 'ood_low'){
        reason = '残差超限且偏短 → 暂定摩擦升高 μ̂=' + st.anchor.muHat.toFixed(4) + '，等待独立复验';
        actionChange = '暂缓行动，封存下一次常规预测 ' + st.anchor.yPred.toFixed(3) + ' ± ' + st.anchor.vBound.toFixed(3) + ' m';
      } else {
        reason = '锚点读数正向超限，与更高摩擦假设矛盾';
        actionChange = '无法归因，准备暂停行动（拒答）';
      }
    } else if (st.phase === 'done' && st.decision){
      if (st.decision.status === 'revised'){
        reason = '独立复验残差 ' + st.decision.verifyResid.toFixed(3) + ' ≤ ' + st.decision.verifyBound.toFixed(3) + ' m';
        actionChange = '仅修正参考摩擦 μ_ref=' + st.anchor.muHat.toFixed(4) + '（task_mu=0.24 不变）';
      } else if (st.decision.status === 'unresolved_abstain' && st.decision.reason === 'verify_failed'){
        reason = '复验残差 ' + st.decision.verifyResid.toFixed(3) + ' > ' + st.decision.verifyBound.toFixed(3) + ' m，反驳纯摩擦假设';
        actionChange = '撤回摩擦归因 → 暂停行动（拒答）';
      } else if (st.decision.status === 'unresolved_abstain'){
        reason = '正向偏移与摩擦升高方向相反';
        actionChange = '拒绝归因 → 暂停行动（拒答）';
      } else {
        reason = '探针未越界（若真值变化则构成漏检）';
        actionChange = '沿用闭集 BMA 正常执行';
      }
    }

    return {
      phase: st.phase,
      mode: st.mode,
      budgetRemaining,
      reason,
      actionChange,
      truthRevealed,
      stateYFree: st.yFree,
      scene3dSensorYFree: sceneFree,
      diffFree,
      stateYReg: st.yReg,
      scene3dSensorYReg: sceneReg,
      diffReg,
      trueFree,
      trueReg,
      muRef, eTrue, aTrue, sTrue,
      anchor: st.anchor || null,
      decision: st.decision || null,
      syncOk,
      maxDiff
    };
  }

  function sliderPosAt(phase, stageKind, u, stopPos, mu, e){
    if (phase === 'setup' || phase === 'sealed') return 0;
    const t = Math.max(0, Math.min(1, u));
    if (stageKind === 'free'){
      const v0 = Math.sqrt(Math.max(0, 2 * mu * G * Math.max(0.01, stopPos)));
      const tf = v0 / (mu * G);
      const tau = t * tf;
      return Math.max(0, stopPos * (2 * (tau / tf) - (tau / tf) * (tau / tf)));
    }
    // regular rebound slide from 0 -> wall L0 -> stopPos (linearized two-segment kinematics)
    const wall = L0;
    const dTrue = (J0 * J0) / (2 * M0 * M0 * Math.max(0.08, mu) * G);
    if (dTrue <= wall) return stopPos * (1 - (1 - t) * (1 - t));
    if (t < 0.42){
      const k = t / 0.42;
      return wall * k;
    }
    const k = (t - 0.42) / 0.58;
    const ease = 1 - (1 - k) * (1 - k);
    return wall + (stopPos - wall) * ease;
  }

  // World coord: x in meters [-0.45, 0.75] mapped to scene X, y = lane depth, z = up
  function makeProjector(w, h){
    const cy = Math.cos(yaw), sy = Math.sin(yaw);
    const cp = Math.cos(pitch), sp = Math.sin(pitch);
    const unit = Math.min(w / 1.55, h / 0.92) * 0.90 * viewScale;
    const dist = 3.2;
    return function proj(wx, wy, wz){
      const X = (wx - 0.16) * 1.15;
      const Y = wy;
      const Z = wz;
      // Rotate around Z (yaw)
      const rx = X * cy - Y * sy;
      const ry = X * sy + Y * cy;
      const rz = Z;
      // Tilt around X (pitch)
      const cx = rx;
      const cz = ry * sp + rz * cp;
      const depth = dist - (ry * cp - rz * sp);
      const persp = dist / Math.max(0.8, depth);
      return {
        x: w * 0.5 + cx * unit * persp,
        y: h * 0.61 - cz * unit * persp,
        depth: depth,
        s: unit * persp
      };
    };
  }

  function drawPoly(ctx, pts, fill, stroke, lw, dash){
    ctx.beginPath();
    pts.forEach((p, i) => i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y));
    ctx.closePath();
    if (fill){ ctx.fillStyle = fill; ctx.fill(); }
    if (stroke){
      ctx.strokeStyle = stroke;
      ctx.lineWidth = lw || 1;
      if (dash) ctx.setLineDash(dash);
      ctx.stroke();
      if (dash) ctx.setLineDash([]);
    }
  }

  function drawBox(ctx, proj, x0, x1, y0, y1, z0, z1, colors, strokeCol){
    const v = [
      proj(x0, y0, z0), proj(x1, y0, z0), proj(x1, y1, z0), proj(x0, y1, z0),
      proj(x0, y0, z1), proj(x1, y0, z1), proj(x1, y1, z1), proj(x0, y1, z1),
    ];
    const faces = [
      { idx: [4,5,6,7], col: colors.top },
      { idx: [0,1,5,4], col: colors.front },
      { idx: [1,2,6,5], col: colors.side },
      { idx: [3,2,6,7], col: colors.back || colors.side },
      { idx: [0,3,7,4], col: colors.left || colors.side },
    ];
    faces.sort((a, b) => {
      const da = a.idx.reduce((s, i) => s + v[i].depth, 0) / 4;
      const db = b.idx.reduce((s, i) => s + v[i].depth, 0) / 4;
      return db - da;
    });
    for (const f of faces){
      drawPoly(ctx, f.idx.map(i => v[i]), f.col, strokeCol || null, 0.7);
    }
  }

  function drawPuck(ctx, proj, x, y, zBase, accent, alpha){
    const prevAlpha = ctx.globalAlpha;
    ctx.globalAlpha = alpha == null ? 1 : alpha;
    const r = 0.042;
    const rings = [
      { dz: 0.00, col: '#5f7077', rr: r },
      { dz: 0.022, col: '#8fa3ab', rr: r * 0.94 },
      { dz: 0.036, col: accent, rr: r * 0.72 },
    ];
    for (const rg of rings){
      const pts = [];
      for (let i = 0; i < 16; i++){
        const a = (i / 16) * Math.PI * 2;
        pts.push(proj(x + Math.cos(a) * rg.rr, y + Math.sin(a) * rg.rr, zBase + rg.dz));
      }
      drawPoly(ctx, pts, rg.col, '#091114', 0.6);
    }
    ctx.globalAlpha = prevAlpha;
  }

  function drawLabel3D(ctx, proj, text, x, y, z, col, align, font, pill){
    const p = proj(x, y, z);
    ctx.font = font || '11px Consolas,monospace';
    ctx.textAlign = align || 'center';
    if (pill){
      const tw = ctx.measureText(text).width + 10;
      const th = 16;
      let bx = p.x - tw / 2;
      if (align === 'left') bx = p.x - 5;
      if (align === 'right') bx = p.x - tw + 5;
      ctx.fillStyle = 'rgba(7,13,16,0.84)';
      ctx.strokeStyle = 'rgba(130,175,185,0.32)';
      ctx.lineWidth = 0.8;
      ctx.beginPath();
      ctx.roundRect ? ctx.roundRect(bx, p.y - 12, tw, th, 4) : ctx.rect(bx, p.y - 12, tw, th);
      ctx.fill();
      ctx.stroke();
    }
    ctx.fillStyle = col;
    ctx.fillText(text, p.x, p.y);
  }

  function render(){
    const st = typeof window.__a3State === 'function' ? window.__a3State() : null;
    const m = computeMetricsFromState(st);
    lastSnapshot = m;

    // Update HUD
    $('a3-3d-phase-lbl').textContent =
      m.phase === 'setup' ? '01 / SETUP' :
      m.phase === 'sealed' ? '02 / SEALED' :
      m.phase === 'free' ? '03 / FREE OBSERVED (1/1)' :
      '04 / DECISION + TRUTH REVEALED';
    $('a3-3d-reason').textContent = m.reason;
    $('a3-3d-budget').textContent = m.budgetRemaining + ' / 1 ' + (m.budgetRemaining ? '可用' : '已耗尽');
    $('a3-3d-budget').className = m.budgetRemaining ? '' : 'warn';
    $('a3-3d-action').textContent = m.actionChange;
    $('a3-3d-action').className = m.decision && m.decision.status === 'unresolved_abstain' ? 'bad' :
                                  m.decision && m.decision.status === 'revised' ? '' : 'cyan';
    const syncEl = $('a3-3d-sync');
    const badgeEl = $('a3-3d-sync-badge');
    if (m.syncOk){
      const label = (m.stateYFree == null) ? '0.000000 m · 就绪' : (m.maxDiff.toFixed(6) + ' m · PASS');
      syncEl.textContent = label;
      syncEl.className = '';
      badgeEl.textContent = '三维同步 PASS';
      badgeEl.style.color = '#b6f18e';
    } else {
      syncEl.textContent = m.maxDiff.toFixed(6) + ' m · 超限! 请退回 RC1';
      syncEl.className = 'bad';
      badgeEl.textContent = '三维同步 FAIL';
      badgeEl.style.color = '#ff7f6e';
    }

    const w = cv.clientWidth || 700, h = cv.clientHeight || 340;
    const dpr = window.devicePixelRatio || 1;
    cv.width = Math.round(w * dpr);
    cv.height = Math.round(h * dpr);
    const ctx = cv.getContext('2d');
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);

    // Subtle backdrop grid glow
    const grad = ctx.createRadialGradient(w * 0.5, h * 0.35, 10, w * 0.5, h * 0.5, Math.max(w, h) * 0.7);
    grad.addColorStop(0, '#132127');
    grad.addColorStop(1, '#070d10');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, w, h);

    const proj = makeProjector(w, h);
    const laneSensorY = m.truthRevealed ? 0.19 : 0.0;
    const laneTruthY = -0.21;

    // Base carbon optical bench
    drawBox(ctx, proj, -0.46, 0.74, -0.37, 0.37, -0.045, 0.0, {
      top: '#121c21', front: '#0c1418', side: '#0f181d', back: '#0b1216', left: '#0d161a'
    }, '#24353c');

    // Sensor track
    drawBox(ctx, proj, -0.40, 0.69, laneSensorY - 0.11, laneSensorY + 0.11, 0.0, 0.012, {
      top: '#19282e', front: '#101b20', side: '#142228'
    }, '#2d464f');

    // Scale ticks along sensor track [-0.3, 0.6]
    for (let cm = -30; cm <= 65; cm += 5){
      const xm = cm / 100;
      const major = (cm % 10 === 0);
      const p1 = proj(xm, laneSensorY - 0.11, 0.013);
      const p2 = proj(xm, laneSensorY - (major ? 0.075 : 0.095), 0.013);
      ctx.beginPath(); ctx.moveTo(p1.x, p1.y); ctx.lineTo(p2.x, p2.y);
      ctx.strokeStyle = major ? '#8eb0b8' : '#3d555c';
      ctx.lineWidth = major ? 1.2 : 0.8;
      ctx.stroke();
      if (cm % 20 === 0){
        drawLabel3D(ctx, proj, xm.toFixed(1), xm, laneSensorY - 0.145, 0.013, '#7ea0a8', 'center', '9.5px Consolas,monospace');
      }
    }

    // Sealed common prediction band [0.451, 0.649] on sensor track
    const bLo = L0 - C_OOD * SIG, bHi = L0 + C_OOD * SIG;
    drawPoly(ctx, [
      proj(bLo, laneSensorY - 0.095, 0.015),
      proj(bHi, laneSensorY - 0.095, 0.015),
      proj(bHi, laneSensorY + 0.095, 0.015),
      proj(bLo, laneSensorY + 0.095, 0.015),
    ], 'rgba(120,220,255,0.18)', '#78dcff', 1.2);
    // Center marker 0.550 m
    const c1 = proj(L0, laneSensorY - 0.10, 0.016), c2 = proj(L0, laneSensorY + 0.10, 0.016);
    ctx.beginPath(); ctx.moveTo(c1.x, c1.y); ctx.lineTo(c2.x, c2.y);
    ctx.strokeStyle = '#b6f18e'; ctx.lineWidth = 1.6; ctx.stroke();

    // Removable bumper wall at L0 = 0.55 m
    if (m.phase === 'done'){
      drawBox(ctx, proj, L0, L0 + 0.028, laneSensorY - 0.105, laneSensorY + 0.105, 0.012, 0.115, {
        top: '#ffb977', front: '#d97e38', side: '#ff9647'
      }, '#3a2210');
    } else {
      // dashed outline indicating bumper removed for free slide
      drawPoly(ctx, [
        proj(L0, laneSensorY - 0.10, 0.016),
        proj(L0 + 0.026, laneSensorY - 0.10, 0.016),
        proj(L0 + 0.026, laneSensorY + 0.10, 0.016),
        proj(L0, laneSensorY + 0.10, 0.016),
      ], null, '#ffad60', 1.1, [4, 3]);
    }

    // Verification band (green dashed) when anchor ood_low
    if (m.anchor && m.anchor.kind === 'ood_low'){
      const vLo = Math.max(-0.40, m.anchor.yPred - m.anchor.vBound);
      const vHi = Math.min(0.69, m.anchor.yPred + m.anchor.vBound);
      drawPoly(ctx, [
        proj(vLo, laneSensorY - 0.085, 0.018),
        proj(vHi, laneSensorY - 0.085, 0.018),
        proj(vHi, laneSensorY + 0.085, 0.018),
        proj(vLo, laneSensorY + 0.085, 0.018),
      ], 'rgba(182,241,142,0.14)', '#b6f18e', 1.3, [4, 3]);
      drawLabel3D(ctx, proj, '复验区间', (vLo + vHi) / 2, laneSensorY + 0.14, 0.03, '#b6f18e', 'center', '10px sans-serif', true);
    }

    // Overhead camera rig (always visible; shows shift ONLY after truth revealed)
    const camShift = m.truthRevealed ? m.aTrue : 0;
    const camCenter = 0.25;
    const camShown = camCenter - camShift;
    const rigZ = 0.34;
    drawBox(ctx, proj, camCenter - 0.035, camCenter + 0.035, 0.27, 0.33, rigZ, rigZ + 0.04, {
      top: '#526770', front: '#394b53', side: '#465a63'
    }, '#88a7b0');
    if (m.truthRevealed && Math.abs(camShift) > 1e-5){
      // Draw actual shifted camera lens + displacement arrow
      drawBox(ctx, proj, camShown - 0.03, camShown + 0.03, 0.27, 0.33, rigZ - 0.01, rigZ + 0.03, {
        top: '#ff7f6e', front: '#b84b3e', side: '#e06354'
      }, '#3f1612');
      const pA = proj(camCenter, 0.30, rigZ + 0.045);
      const pB = proj(camShown, 0.30, rigZ + 0.045);
      ctx.beginPath(); ctx.moveTo(pA.x, pA.y); ctx.lineTo(pB.x, pB.y);
      ctx.strokeStyle = '#ff7f6e'; ctx.lineWidth = 2.0; ctx.stroke();
      drawLabel3D(ctx, proj, 'Δa=' + camShift.toFixed(3) + ' m', (camCenter + camShown) / 2, 0.30, rigZ + 0.105, '#ff7f6e', 'center', '10.5px Consolas,monospace', true);
    }
    // Subtle frustum rays
    const lensP = proj(m.truthRevealed ? camShown : camCenter, 0.28, rigZ);
    const fL = proj(-0.20, laneSensorY, 0.014), fR = proj(0.62, laneSensorY, 0.014);
    ctx.beginPath();
    ctx.moveTo(lensP.x, lensP.y); ctx.lineTo(fL.x, fL.y);
    ctx.moveTo(lensP.x, lensP.y); ctx.lineTo(fR.x, fR.y);
    ctx.strokeStyle = (m.truthRevealed && Math.abs(camShift) > 1e-5) ? 'rgba(255,127,110,0.38)' : 'rgba(120,220,255,0.22)';
    ctx.lineWidth = 1.0; ctx.setLineDash([4, 4]); ctx.stroke(); ctx.setLineDash([]);

    // Sensor track puck(s)
    if (m.phase === 'setup' || m.phase === 'sealed'){
      drawPuck(ctx, proj, 0, laneSensorY, 0.013, '#78dcff', 1.0);
    } else if (m.phase === 'free'){
      const xFree = sliderPosAt('free', 'free', animT, m.scene3dSensorYFree, MU0, E0);
      const col = (m.anchor && m.anchor.kind === 'within') ? '#b6f18e' : '#ffad60';
      drawPuck(ctx, proj, Math.max(-0.40, Math.min(0.68, xFree)), laneSensorY, 0.013, col, 1.0);
      drawLabel3D(ctx, proj, 'yFree=' + m.scene3dSensorYFree.toFixed(3) + ' m', xFree, laneSensorY, 0.11, col, 'center', '11px Consolas,monospace', true);
    } else if (m.phase === 'done'){
      // Ghost puck at yFree
      if (m.scene3dSensorYFree != null){
        drawPuck(ctx, proj, Math.max(-0.40, Math.min(0.68, m.scene3dSensorYFree)), laneSensorY, 0.013, '#ffad60', 0.42);
      }
      // Solid puck at yReg
      const muUse = m.muRef;
      const xReg = sliderPosAt('done', 'reg', animT, m.scene3dSensorYReg, muUse, m.eTrue);
      const colR = (m.decision && m.decision.status === 'revised') ? '#b6f18e' :
                   (m.decision && m.decision.status === 'unresolved_abstain') ? '#ff7f6e' : '#78dcff';
      drawPuck(ctx, proj, Math.max(-0.40, Math.min(0.68, xReg)), laneSensorY, 0.013, colR, 1.0);
      drawLabel3D(ctx, proj, '传感 yReg=' + m.scene3dSensorYReg.toFixed(3) + ' m', Math.max(-0.30, Math.min(0.56, xReg)), laneSensorY + 0.03, 0.125, colR, 'center', '10.5px Consolas,monospace', true);
    }
    drawLabel3D(ctx, proj, m.truthRevealed ? '传感器轨 (公开读数)' : '公开传感器轨道 (真值未揭晓)', -0.44, laneSensorY + 0.16, 0.05, '#b6d5dc', 'left', '10.5px sans-serif', true);

    // Truth physical track: ONLY drawn after phase === 'done'
    if (m.truthRevealed){
      drawBox(ctx, proj, -0.40, 0.69, laneTruthY - 0.105, laneTruthY + 0.105, 0.0, 0.012, {
        top: '#182423', front: '#0e1717', side: '#121d1c'
      }, '#35544d');
      drawBox(ctx, proj, L0, L0 + 0.028, laneTruthY - 0.10, laneTruthY + 0.10, 0.012, 0.115, {
        top: '#b6f18e', front: '#6e9e4c', side: '#8ec468'
      }, '#1c2f14');
      drawPuck(ctx, proj, Math.max(-0.40, Math.min(0.68, m.trueFree)), laneTruthY, 0.013, '#78dcff', 0.45);
      const txReg = sliderPosAt('done', 'reg', animT, m.trueReg, m.muRef, m.eTrue);
      drawPuck(ctx, proj, Math.max(-0.40, Math.min(0.68, txReg)), laneTruthY, 0.013, '#e8f5ee', 1.0);
      drawLabel3D(ctx, proj, '真实物理轨 (揭晓后)', -0.44, laneTruthY - 0.17, 0.02, '#c8e9cf', 'left', '10.5px sans-serif', true);
      drawLabel3D(ctx, proj, '真自由 ' + m.trueFree.toFixed(3) + ' m', m.trueFree, laneTruthY + 0.06, 0.115, '#78dcff', 'center', '9.5px Consolas,monospace', true);
      drawLabel3D(ctx, proj, '真常规 ' + m.trueReg.toFixed(3) + ' m', txReg, laneTruthY - 0.09, 0.135, '#ffffff', 'center', '10px Consolas,monospace', true);
    }

    // Minimal corner legend
    ctx.fillStyle = '#8fa6ab';
    ctx.font = '11px Consolas,monospace';
    ctx.textAlign = 'left';
    ctx.fillText('VIEW: ' + VIEW_PRESETS[viewMode].label + '  yaw=' + yaw.toFixed(2) + '  pitch=' + pitch.toFixed(2), 12, 20);
    ctx.textAlign = 'right';
    ctx.fillText(m.truthRevealed ? 'TRUTH: REVEALED' : 'TRUTH: SEALED (HIDDEN)', w - 12, 20);
  }

  function playAnim(){
    cancelAnimationFrame(animRaf);
    const start = performance.now();
    const dur = 950;
    function step(now){
      animT = Math.min(1, (now - start) / dur);
      $('a3-3d-t').value = Math.round(animT * 100);
      $('a3-3d-to').textContent = Math.round(animT * 100) + '%';
      render();
      if (animT < 1) animRaf = requestAnimationFrame(step);
    }
    animRaf = requestAnimationFrame(step);
  }

  function setView(mode){
    if (!VIEW_PRESETS[mode]) return;
    viewMode = mode;
    yaw = VIEW_PRESETS[mode].yaw;
    pitch = VIEW_PRESETS[mode].pitch;
    viewScale = VIEW_PRESETS[mode].scale;
    ['iso', 'top', 'cam'].forEach(k => {
      $('a3-3d-view-' + k).classList.toggle('active', k === mode);
    });
    render();
  }

  function exportSnapshot(){
    const payload = {
      schema: 'latent-3d-web-snapshot-01',
      exported_at: new Date().toISOString(),
      source_state: typeof window.__a3State === 'function' ? window.__a3State() : null,
      scene3d_sync: window.__a33dSync(),
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'latent_3d_snapshot_' + ((payload.scene3d_sync.mode) || 'custom') + '.json';
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  // Expose read-only sync inspection API for automated tests and Blender sync verification
  window.__a33dSync = function(){
    const st = typeof window.__a3State === 'function' ? window.__a3State() : null;
    const m = computeMetricsFromState(st);
    return {
      phase: m.phase,
      mode: m.mode,
      budgetRemaining: m.budgetRemaining,
      reason: m.reason,
      actionChange: m.actionChange,
      truthRevealed: m.truthRevealed,
      viewMode,
      yaw: Number(yaw.toFixed(4)),
      pitch: Number(pitch.toFixed(4)),
      animT: Number(animT.toFixed(4)),
      stateYFree: m.stateYFree,
      scene3dSensorYFree: m.scene3dSensorYFree,
      diffFree: m.diffFree,
      stateYReg: m.stateYReg,
      scene3dSensorYReg: m.scene3dSensorYReg,
      diffReg: m.diffReg,
      trueFree: m.trueFree,
      trueReg: m.trueReg,
      muRef: m.muRef,
      eTrue: m.eTrue,
      aTrue: m.aTrue,
      sTrue: m.sTrue,
      syncOk: m.syncOk,
      maxDiff: m.maxDiff
    };
  };

  // Wire pointer drag rotation
  cv.addEventListener('pointerdown', e => {
    dragging = true; lastX = e.clientX; lastY = e.clientY;
    cv.setPointerCapture && cv.setPointerCapture(e.pointerId);
  });
  cv.addEventListener('pointermove', e => {
    if (!dragging) return;
    const dx = e.clientX - lastX, dy = e.clientY - lastY;
    lastX = e.clientX; lastY = e.clientY;
    yaw = Math.max(-1.4, Math.min(1.4, yaw + dx * 0.008));
    pitch = Math.max(0.22, Math.min(1.50, pitch + dy * 0.008));
    render();
  });
  const endDrag = () => { dragging = false; };
  cv.addEventListener('pointerup', endDrag);
  cv.addEventListener('pointercancel', endDrag);

  $('a3-3d-view-iso').onclick = () => setView('iso');
  $('a3-3d-view-top').onclick = () => setView('top');
  $('a3-3d-view-cam').onclick = () => setView('cam');
  $('a3-3d-replay-btn').onclick = playAnim;
  $('a3-3d-export-btn').onclick = exportSnapshot;
  $('a3-3d-t').addEventListener('input', e => {
    cancelAnimationFrame(animRaf);
    animT = Number(e.target.value) / 100;
    $('a3-3d-to').textContent = e.target.value + '%';
    render();
  });

  // Wrap existing Act 3 draw callback non-destructively
  const origA3Draw = window.a3Draw;
  if (typeof origA3Draw === 'function'){
    window.a3Draw = function(){
      origA3Draw.apply(this, arguments);
      render();
    };
  }
  // Ensure click events on Act 3 controls also sync the 3D viewport immediately
  ['a3-seal', 'a3-reveal', 'a3-next', 'a3-reset', 'a3-preset-f', 'a3-preset-b', 'a3-preset-c'].forEach(id => {
    const el = $(id);
    if (el) el.addEventListener('click', () => {
      if (id === 'a3-reveal' || id === 'a3-next') playAnim();
      else setTimeout(render, 0);
    });
  });
  ['a3-group', 'a3-mu', 'a3-bias', 'a3-seed', 'a3-noise', 'a3-goal'].forEach(id => {
    const el = $(id);
    if (el){
      el.addEventListener('change', () => setTimeout(render, 0));
      el.addEventListener('input', () => setTimeout(render, 0));
    }
  });
  window.addEventListener('resize', render);
  render();
})();
</script>
"""


def main():
    raw = SRC_HTML.read_bytes()
    src_sha = hashlib.sha256(raw).hexdigest()
    assert src_sha == EXPECTED_SRC_SHA, f'Unexpected src01 HTML SHA: {src_sha}'
    text = raw.decode('utf-8')

    # Inject styles before </head>
    assert '</head>' in text
    text = text.replace('</head>', EXTRA_CSS + '\n</head>', 1)

    # Inject 3D viewport right after #a3-truth inside #a3-panel-demo
    marker = '<div id="a3-truth"></div>'
    assert text.count(marker) == 1
    text = text.replace(marker, marker + '\n' + EXTRA_HTML, 1)

    # Inject JS right before </body>
    assert '</body>' in text
    text = text.replace('</body>', EXTRA_JS + '\n</body>', 1)

    OUT_HTML.write_text(text, encoding='utf-8')
    out_sha = hashlib.sha256(OUT_HTML.read_bytes()).hexdigest()
    print(f'BUILT 3D EXP: {OUT_HTML.name} | bytes={OUT_HTML.stat().st_size} | sha256={out_sha}')


if __name__ == '__main__':
    main()
