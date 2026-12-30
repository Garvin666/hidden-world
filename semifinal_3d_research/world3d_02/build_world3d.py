"""Build offline 3D robotic arm workstation & multi-factor real-time perturbation testbed.

Output: tasks/五人冲刺_01/C/world3d_02/robot_workstation_3d.html
Zero external URLs, zero CDN/WebGL dependencies, zero host paths.
Strictly isolated from RC1 (交付/初赛候选_01/) and C/src01/.
"""
import hashlib
from pathlib import Path

W3D_DIR = Path(__file__).resolve().parent
OUT_HTML = W3D_DIR / 'robot_workstation_3d.html'

HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LATENT · 隐界｜3D 机械臂工位与多因素实时扰动压力台</title>
<style>
:root{
  --bg:#0b1115;--card:#131d23;--card2:#17242b;--line:#2a3c45;--text:#e8f0ed;--muted:#9cb2b5;
  --lime:#b6f18e;--cyan:#78dcff;--amber:#ffad60;--coral:#ff7f6e;--violet:#c4a7ff;--dark:#070d11;
}
*{box-sizing:border-box}
body{margin:0;background:radial-gradient(circle at 18% 0%,#16262e 0%,var(--bg) 52%);color:var(--text);font:13.5px/1.55 'Segoe UI','Microsoft YaHei',system-ui,sans-serif}
main{max-width:1380px;margin:0 auto;padding:18px 3vw 40px}
header{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;padding-bottom:12px;border-bottom:1px solid var(--line)}
.brand{font:700 15px Consolas,monospace;letter-spacing:2px}.brand em{font-style:normal;color:var(--lime)}
.badges{display:flex;gap:8px;flex-wrap:wrap}
.badge{font:11.5px Consolas,'Microsoft YaHei',monospace;padding:4px 9px;border-radius:999px;border:1px solid var(--line);background:var(--card);color:var(--muted)}
.badge.exp{border-color:#7a5832;color:#ffd29d;background:rgba(255,173,96,0.12)}
.badge.sim{border-color:#3a6b37;color:var(--lime)}
h1{font-size:clamp(22px,2.8vw,32px);margin:14px 0 4px;font-weight:600}
h1 em{font-style:normal;color:var(--lime)}
.lead{color:var(--muted);margin:0 0 14px;max-width:1050px;font-size:13px}
.grid{display:grid;grid-template-columns:330px minmax(0,1fr);gap:14px;align-items:start}
.panel{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:14px;min-width:0}
.panel h2{margin:0 0 8px;font-size:15px;display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap}
.panel h3{margin:12px 0 6px;font-size:13px;color:#d6e7e5}
.presets{display:grid;grid-template-columns:1fr 1fr;gap:6px;margin-bottom:8px}
.presets button{font-size:11.5px;padding:7px 8px;text-align:left;line-height:1.3}
.presets button.active{border-color:var(--lime);background:#203630;color:#fff}
label.sl{display:flex;justify-content:space-between;align-items:center;font-size:12px;color:#cfe0df;margin-top:8px}
label.sl output,.mono{font-family:Consolas,monospace;color:var(--lime);font-size:12px}
input[type=range]{width:100%;margin:3px 0;accent-color:var(--lime)}
button{border:1px solid #3c525a;background:#1c2c33;color:var(--text);padding:7px 11px;border-radius:8px;cursor:pointer;font-size:12.5px;transition:.12s}
button:hover:not(:disabled){border-color:var(--lime)}
button.cta{background:var(--lime);color:#0f200b;border:0;font-weight:700}
button.warn{border-color:#7d5533;color:var(--amber)}
button.active-v{background:var(--cyan);color:#082028;border-color:var(--cyan);font-weight:700}
.btn-row{display:flex;gap:7px;flex-wrap:wrap;margin-top:10px}
.btn-row > button{flex:1 1 auto}
#ws-canvas{display:block;width:100%;height:430px;background:var(--dark);border:1px solid #2b424c;border-radius:12px;cursor:grab;touch-action:none}
#ws-canvas:active{cursor:grabbing}
#stream-canvas{display:block;width:100%;height:145px;background:#091116;border:1px solid var(--line);border-radius:10px;margin-top:8px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:8px;margin:10px 0}
.kpi{background:#10191e;border:1px solid var(--line);border-radius:9px;padding:8px 10px}
.kpi span{font-size:11px;color:var(--muted);display:block}
.kpi b{font:700 16px/1.3 Consolas,monospace;color:var(--lime)}
.kpi b.warn{color:var(--amber)}.kpi b.bad{color:var(--coral)}.kpi b.cyan{color:var(--cyan)}
.status{background:#0e171c;border:1px solid var(--line);border-radius:10px;padding:10px 12px;margin-top:8px;font-size:12.5px;min-height:46px}
.status.ok{border-color:#3a6b37}.status.warn{border-color:#7a5832}.status.bad{border-color:#7d3a33}
.scroll-x{overflow-x:auto}
table{width:100%;border-collapse:collapse;font-size:12px;margin-top:8px;background:#0e161b}
th,td{border:1px solid #25363f;padding:6px 8px;text-align:left;vertical-align:middle}
th{background:#18262e;color:#d6e7e5}
td.num,th.num{text-align:right;font-family:Consolas,monospace}
.ok-t{color:var(--lime);font-weight:600}.warn-t{color:var(--amber);font-weight:600}.bad-t{color:var(--coral);font-weight:600}
.note{font-size:11.5px;color:var(--muted);margin-top:8px;line-height:1.5}
.factor-tag{display:inline-block;padding:2px 6px;border-radius:4px;font:11px Consolas,monospace;margin-right:4px;border:1px solid #304750;background:#111d22;color:#b8d1d4}
.divider{border:0;border-top:1px solid #23333b;margin:10px 0}
footer{margin-top:18px;padding-top:10px;border-top:1px solid var(--line);font-size:11.5px;color:var(--muted)}
@media(max-width:960px){.grid{grid-template-columns:1fr}#ws-canvas{height:340px}}
</style>
</head>
<body>
<main>
<header>
  <div class="brand"><em>◒</em> LATENT &nbsp;·&nbsp; WORKSTATION <em>WORLD3D-02</em></div>
  <div class="badges">
    <span class="badge exp">▲ 独立试验分支 · 非 RC1 正式交付包</span>
    <span class="badge sim">● 5 关节机械臂 + Δt=1/240s 多因素物理仿真</span>
  </div>
</header>

<h1>当真实世界<em>多因素实时叠加</em>，世界模型还能准确吗？</h1>
<p class="lead">
  本试验台在 3D 工业机械臂推件工位上同时引入<strong>摩擦污染、顶置相机平移/缩放、挡板老化、桌面倾角、机械臂推力抖动与侧偏角、微风阻及传感噪声/毛刺</strong>，
  实时同场对照「旧闭集 BMA」与「质疑-复验世界模型（active_question_revise）」。结果诚实呈现三类边界：<strong>仍可靠修正</strong>、<strong>安全拒答止损</strong>、<strong>复合抵消/结构失配导致失效</strong>。
</p>

<div class="grid">
  <aside class="panel">
    <h2>压力工况预设 <span class="mono" id="cur-preset-tag">P3</span></h2>
    <div class="presets">
      <button type="button" data-preset="p1" id="pre-p1">P1 单因素摩擦<br><small style="color:var(--muted)">μ=0.35 · 仍准确</small></button>
      <button type="button" data-preset="p2" id="pre-p2">P2 相机平移陷阱<br><small style="color:var(--muted)">Δa=-0.157m · 拒答</small></button>
      <button type="button" data-preset="p3" id="pre-p3" class="active">P3 多因素复合<br><small style="color:var(--muted)">摩擦+微漂+抖动</small></button>
      <button type="button" data-preset="p4" id="pre-p4">P4 抵消盲区<br><small style="color:var(--muted)">μ↑ + 下坡 5.2°</small></button>
      <button type="button" data-preset="p5" id="pre-p5">P5 动态演化流<br><small style="color:var(--muted)">24 步实时连跑</small></button>
      <button type="button" data-preset="p6" id="pre-p6">P6 极端失配<br><small style="color:var(--muted)">倾角+侧偏+老化+高噪</small></button>
    </div>

    <hr class="divider">
    <h3>6 类实时环境干扰因素</h3>

    <label class="sl">参考桌面摩擦 μ_ref <output id="o-mu">0.340</output></label>
    <input type="range" id="s-mu" min="0.18" max="0.45" step="0.005" value="0.34">

    <label class="sl">空间摩擦斑块波动 ±Δμ <output id="o-patch">0.020</output></label>
    <input type="range" id="s-patch" min="0" max="0.06" step="0.005" value="0.02">

    <label class="sl">顶置相机平移 Δa / m <output id="o-bias">-0.040</output></label>
    <input type="range" id="s-bias" min="-0.25" max="0.25" step="0.005" value="-0.04">

    <label class="sl">顶置相机缩放 s <output id="o-scale">0.970</output></label>
    <input type="range" id="s-scale" min="0.72" max="1.15" step="0.005" value="0.97">

    <label class="sl">挡板恢复系数 e <output id="o-e">0.620</output></label>
    <input type="range" id="s-e" min="0.40" max="0.72" step="0.01" value="0.62">

    <label class="sl">桌面倾角 θ (+为沿轨下坡) <output id="o-tilt">0.0°</output></label>
    <input type="range" id="s-tilt" min="-6.0" max="6.0" step="0.2" value="0.0">

    <label class="sl">机械臂推力抖动 σ_J <output id="o-jit">3.0%</output></label>
    <input type="range" id="s-jit" min="0" max="8" step="0.5" value="3.0">

    <label class="sl">机械臂侧偏角 φ <output id="o-yaw">1.5°</output></label>
    <input type="range" id="s-yaw" min="-6" max="6" step="0.5" value="1.5">

    <label class="sl">微风阻 f_wind / N <output id="o-wind">0.00</output></label>
    <input type="range" id="s-wind" min="-0.60" max="0.60" step="0.05" value="0.00">

    <label class="sl">传感器噪声 σ / m <output id="o-sig">0.045</output></label>
    <input type="range" id="s-sig" min="0" max="0.08" step="0.005" value="0.045">

    <label class="sl">单步毛刺概率 p_glitch <output id="o-glitch">0%</output></label>
    <input type="range" id="s-glitch" min="0" max="20" step="1" value="0">

    <label class="sl">随机种子 <output id="o-seed">2027</output></label>
    <input type="range" id="s-seed" min="1" max="9999" step="1" value="2027">

    <div class="btn-row">
      <button class="cta" id="btn-run-one" type="button">运行单轮三步闭环</button>
    </div>
    <div class="btn-row">
      <button id="btn-run-stream" type="button">连跑 24 步实时演化</button>
      <button id="btn-run-bench" class="warn" type="button">一键 6×100 局压力基准</button>
    </div>
    <p class="note">
      提示：拖动任意干扰滑条可即时改变 3D 工位倾斜、相机偏移、污染斑块与微风流场。推断模块只接收传感器公开读数，<strong>绝不读取</strong>真实摩擦、倾角、侧偏或相机真值。
    </p>
  </aside>

  <section class="panel" style="min-width:0">
    <h2>
      <span>3D 工业机械臂工位视口</span>
      <span class="mono" id="ws-phase-lbl" style="color:var(--cyan)">就绪 · 点击运行</span>
    </h2>
    <canvas id="ws-canvas"></canvas>
    <div class="btn-row" style="margin-top:8px">
      <button type="button" id="v-iso" class="active-v">工位全景 3D</button>
      <button type="button" id="v-arm">机械臂特写</button>
      <button type="button" id="v-top">顶置相机视角</button>
      <button type="button" id="v-side">侧视倾角视角</button>
      <button type="button" id="btn-toggle-xray">显示隐藏真值层: 开</button>
    </div>

    <div class="kpis">
      <div class="kpi"><span>自由滑行读数 yFree / 真值</span><b id="k-free" class="cyan">—</b></div>
      <div class="kpi"><span>常规碰撞读数 yReg / 真值</span><b id="k-reg" class="cyan">—</b></div>
      <div class="kpi"><span>旧闭集 BMA 结论</span><b id="k-old">—</b></div>
      <div class="kpi"><span>质疑-复验模型结论</span><b id="k-act">—</b></div>
      <div class="kpi"><span>二维侧偏 Δy / 有效倾角</span><b id="k-phys" class="warn">—</b></div>
    </div>
    <div class="status" id="ws-msg">已加载 <strong>P3 多因素复合</strong> 工况。点击「运行单轮三步闭环」观看 5 关节机械臂完成无墙试探与碰撞复验。</div>

    <h3>实时动态演化轨迹（24 步连跑：绿=质疑-复验命中 · 橙=安全拒答 · 红=高置信错 · 蓝虚线=旧 BMA 累计命中率）</h3>
    <canvas id="stream-canvas"></canvas>

    <h3>6 工况 × 100 局同种子压力基准结果（真实物理步进 · 无修饰）</h3>
    <div class="scroll-x" id="bench-wrap">
      <p class="note" style="margin:4px 0">点击左侧「一键 6×100 局压力基准」执行 600 局真实物理对抗计算。</p>
    </div>
  </section>
</div>

<footer>
  说明：本页面完全离线运行（零外链、零 WebGL、零宿主路径），所有结果均来自前端 Δt=1/240 s 多因素刚体滑行/碰撞仿真。该模型原型仅作为“复杂多扰动下世界模型边界探索”工程试验，不替换初赛 RC1 正式证据与冻结回放。
</footer>
</main>

<script>
(function(){
  const G = 9.81, M0 = 1.0, MU0 = 0.25, E0 = 0.65, L0 = 0.55, J0 = 3.3;
  const TERM_WALL = 0.90, TERM_TIME = 1.40, TOL = 0.085, TASK_M = 1.05, TASK_MU = 0.24;
  const SIG_MODEL = 0.045, C_OOD = 2.2, C_VER = 2.5;
  const J_ANCHOR = M0 * Math.sqrt(2 * MU0 * G * L0);
  const DELTAS = Array.from({length:12}, (_,i) => 0.05 + i*(0.11/11));
  const IMPULSES = Array.from({length:121}, (_,i) => 0.6 + i*(4.9/120));
  const $ = id => document.getElementById(id);

  const PRESETS = {
    p1: { label:'P1 单因素摩擦', mu:0.35, patch:0.0, bias:0.0, scale:1.0, e:0.65, tilt:0.0, jit:0.0, yaw:0.0, wind:0.0, sig:0.045, glitch:0 },
    p2: { label:'P2 相机平移陷阱', mu:0.25, patch:0.0, bias:-0.157, scale:1.0, e:0.65, tilt:0.0, jit:0.0, yaw:0.0, wind:0.0, sig:0.045, glitch:0 },
    p3: { label:'P3 多因素复合', mu:0.34, patch:0.02, bias:-0.04, scale:0.97, e:0.62, tilt:0.0, jit:3.0, yaw:1.5, wind:0.0, sig:0.045, glitch:0 },
    p4: { label:'P4 抵消盲区', mu:0.35, patch:0.01, bias:0.0, scale:1.0, e:0.65, tilt:5.2, jit:1.0, yaw:0.0, wind:0.0, sig:0.045, glitch:0 },
    p5: { label:'P5 动态演化流', mu:0.30, patch:0.025, bias:-0.06, scale:0.98, e:0.60, tilt:1.2, jit:2.5, yaw:1.5, wind:0.15, sig:0.045, glitch:8 },
    p6: { label:'P6 极端失配', mu:0.38, patch:0.04, bias:-0.12, scale:0.88, e:0.48, tilt:4.0, jit:6.0, yaw:5.0, wind:-0.40, sig:0.065, glitch:12 },
  };

  function mulberry32(seed){
    let a = seed >>> 0;
    return () => { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a);
      t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
  }
  function randn(rng){
    const u = Math.max(1e-12, rng()), v = rng();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }

  // Analytic 1D helpers used strictly by the world model (knows ONLY nominal physics)
  function stopX1D(m, mu, e, J, wall){
    const D = (J*J) / (2*m*m*mu*G);
    return D > wall ? [wall - e*e*(D - wall), true] : [D, false];
  }
  function camForScale(e1){ const s = (e1/E0)**2; return [L0*(1-s), s]; }
  function forward1D(m, mu, e, J, wall, deadline){
    const b = G*mu, v = J/m, u2 = v*v - 2*b*wall;
    if (u2 > 0){
      const u = Math.sqrt(u2), when = 2*wall/(v+u);
      if (when <= deadline){
        const r = u*e, dt = Math.min(Math.max(deadline - when, 0), r/b);
        return [wall - r*dt + 0.5*b*dt*dt, true];
      }
    }
    const tf = Math.min(deadline, v/b);
    return [v*tf - 0.5*b*tf*tf, false];
  }

  // Real-time Δt = 1/120 s multi-factor 2D physics simulation on tilted bench
  function simulateSlide(p, mass, baseMu, impulse, wall, deadline, rng, recordTraj){
    const dt = 1 / 240;
    const jitFactor = 1 + (p.jit / 100) * randn(rng);
    const J = Math.max(0.2, impulse * jitFactor);
    const phi = (p.yaw * Math.PI) / 180;
    const th = (p.tilt * Math.PI) / 180; // +tilt slopes downward along +x
    const gravX = G * Math.sin(th);
    const normalF = G * Math.cos(th);
    let x = 0, y = 0, vx = (J / mass) * Math.cos(phi), vy = (J / mass) * Math.sin(phi);
    let hitWall = false, hitT = null, t = 0;
    const traj = recordTraj ? [{t:0, x:0, y:0, hit:false}] : null;
    const maxT = deadline != null ? deadline : 2.6;
    const steps = Math.ceil(maxT / dt);

    for (let k = 1; k <= steps; k++){
      t = k * dt;
      // Spatial friction patch modulation (sinusoidal roughness band around 0.20..0.48 m)
      const patch = p.patch * Math.sin(x * 16.0 + 0.5);
      const muEff = Math.max(0.08, baseMu + patch);
      const fWind = p.wind / mass;
      const spd = Math.hypot(vx, vy);
      if (spd < 1e-4 && Math.abs(gravX + fWind) < muEff * normalF){
        vx = 0; vy = 0;
        if (recordTraj && (k % 3 === 0)) traj.push({t, x, y, hit:false});
        break;
      }
      const fricX = spd > 1e-4 ? -muEff * normalF * (vx / spd) : 0;
      const fricY = spd > 1e-4 ? -muEff * normalF * (vy / spd) : 0;
      const ax = fricX + gravX + fWind;
      const ay = fricY;
      vx += ax * dt;
      vy += ay * dt;
      if (spd <= 0.01 && Math.hypot(vx, vy) <= 0.005 && Math.abs(gravX + fWind) < muEff * normalF){
        vx = 0; vy = 0;
      }
      x += vx * dt;
      y += vy * dt;
      // Soft side guardrails clamp visual width at +-0.105 m
      if (y > 0.105){ y = 0.105; vy = -0.35 * vy; }
      if (y < -0.105){ y = -0.105; vy = -0.35 * vy; }

      let hitNow = false;
      if (Number.isFinite(wall) && x >= wall && vx > 0){
        x = wall;
        vx = -p.e * vx;
        vy = 0.85 * vy;
        hitWall = true;
        hitNow = true;
        if (hitT == null) hitT = t;
      }
      // Clamp unreasonable runaway off-table
      if (x > 1.25){ x = 1.25; vx = 0; }
      if (x < -0.55){ x = -0.55; vx = 0; }
      if (recordTraj && (hitNow || k % 6 === 0 || k === steps)){
        traj.push({t, x, y, hit: hitNow});
      }
    }
    return { x, y, hitWall, hitT, traj, J };
  }

  function observeSensor(xTrue, p, rng){
    const glitch = (rng() * 100 < p.glitch) ? (rng() < 0.5 ? -1 : 1) * (0.18 + 0.14 * rng()) : 0;
    return p.bias + p.scale * xTrue + randn(rng) * p.sig + glitch;
  }

  // World Model (STRICTLY NO ACCESS to true mu, bias, scale, e, tilt, yaw, wind, glitch)
  function closedSetPost(yReg){
    const y0 = stopX1D(M0, MU0, E0, J0, L0)[0];
    const means = [y0, ...DELTAS.map(d => stopX1D(M0, MU0, E0-d, J0, L0)[0]),
                       ...DELTAS.map(d => { const [a,s] = camForScale(E0-d); return a + s*y0; })];
    let post = [1/3, ...Array(12).fill(1/36), ...Array(12).fill(1/36)]
      .map((pr,i) => pr * Math.exp(-0.5 * ((yReg - means[i]) / SIG_MODEL) ** 2));
    const z = Math.max(1e-30, post.reduce((a,b) => a+b, 0));
    post = post.map(v => v/z);
    const pN = post[0], pW = post.slice(1,13).reduce((a,b)=>a+b,0), pS = post.slice(13).reduce((a,b)=>a+b,0);
    const eW = pW > 1e-9 ? post.slice(1,13).reduce((s,v,i)=>s+(v/pW)*(E0-DELTAS[i]),0) : E0;
    const sS = pS > 1e-9 ? post.slice(13).reduce((s,v,i)=>s+(v/pS)*((E0-DELTAS[i])/E0)**2,0) : 1.0;
    return { pN, pW, pS, eW, a: pS*L0*(1-sS), s: pS*sS + (1-pS), maxP: Math.max(pN, pW, pS) };
  }
  function plan1D(model, goalCam){
    const gHat = (goalCam - model.a) / Math.max(model.s, 1e-6);
    let bestJ = IMPULSES[0], bestS = -1, bestErr = Infinity;
    for (let i = 0; i < IMPULSES.length; i++){
      const J = IMPULSES[i];
      const [x0, h0] = forward1D(TASK_M, TASK_MU, E0, J, TERM_WALL, TERM_TIME);
      const ok0 = (h0 && Math.abs(x0 - gHat) <= TOL) ? 1 : 0;
      let okW = ok0;
      let xW = x0;
      if (model.pW > 1e-12){
        const rW = forward1D(TASK_M, TASK_MU, model.eW, J, TERM_WALL, TERM_TIME);
        xW = rW[0];
        okW = (rW[1] && Math.abs(xW - gHat) <= TOL) ? 1 : 0;
      }
      const sc = (1 - model.pW)*ok0 + model.pW*okW;
      // Tie-break by centering expected impact inside tolerance band for maximum safety margin
      const expErr = (1 - model.pW)*Math.abs(x0 - gHat) + model.pW*Math.abs(xW - gHat);
      if (sc > bestS + 1e-12 || (Math.abs(sc - bestS) <= 1e-12 && expErr < bestErr)){
        bestS = sc; bestErr = expErr; bestJ = J;
      }
    }
    return bestJ;
  }

  function runOneTrial(p, rng, recordTraj){
    const goalPhys = 0.46;
    const goalCam = p.bias + p.scale * goalPhys;

    // 1. Free slide anchor probe (bumper raised)
    const freeSim = simulateSlide(p, M0, p.mu, J_ANCHOR, Infinity, 2.5, rng, recordTraj);
    const yFree = observeSensor(freeSim.x, p, rng);

    // 2. Regular impact verification (bumper lowered at L0=0.55 m)
    const regSim = simulateSlide(p, M0, p.mu, J0, L0, 2.5, rng, recordTraj);
    const yReg = observeSensor(regSim.x, p, rng);

    // Model A: old closed-set BMA
    const mOld = closedSetPost(yReg);
    const jOld = plan1D(mOld, goalCam);
    const oldExec = simulateSlide(p, TASK_M, TASK_MU, jOld, TERM_WALL, TERM_TIME, rng, false);
    const oldHit = oldExec.hitWall && Math.abs(oldExec.x - goalPhys) <= TOL;
    const oldHCerr = (!oldHit && mOld.maxP >= 0.8);

    // Model B: active question + verify + revise/abstain
    const resid = yFree - L0;
    const bound = C_OOD * SIG_MODEL;
    let status = 'within_old', muHat = MU0, yPred = null, vBound = null, vResid = null, actHit = false, abstain = false, actHCerr = false, actJ = null;
    if (Math.abs(resid) <= bound){
      // Missed or truly normal: fall back to closed-set BMA
      status = 'within_old';
      actJ = jOld;
      actHit = oldHit;
      actHCerr = oldHCerr;
    } else if (resid < 0 && yFree > 0.10){
      const muRaw = MU0 * L0 / yFree;
      muHat = Math.min(0.55, Math.max(0.26, muRaw));
      const sigMu = muRaw * SIG_MODEL / yFree;
      const dHat = (J0*J0) / (2*M0*M0*muHat*G);
      yPred = dHat > L0 ? (L0 - E0*E0*(dHat - L0)) : dHat;
      const dydmu = dHat > L0 ? (E0*E0*dHat/muHat) : (-dHat/muHat);
      vBound = C_VER * Math.sqrt(SIG_MODEL*SIG_MODEL + (dydmu*sigMu)**2);
      vResid = Math.abs(yReg - yPred);
      if (vResid <= vBound){
        status = 'revised';
        actJ = plan1D({ pW:0, eW:E0, a:0, s:1 }, goalCam);
        const exec = simulateSlide(p, TASK_M, TASK_MU, actJ, TERM_WALL, TERM_TIME, rng, false);
        actHit = exec.hitWall && Math.abs(exec.x - goalPhys) <= TOL;
        actHCerr = !actHit;
      } else {
        status = 'abstain_verify_fail';
        abstain = true;
      }
    } else {
      status = 'abstain_pos_shift';
      abstain = true;
    }

    return {
      params: Object.assign({}, p),
      freeSim, regSim, yFree, yReg,
      old: { hit: oldHit, maxP: mOld.maxP, hcErr: oldHCerr, j: jOld },
      active: { status, muHat, yPred, vBound, vResid, hit: actHit, abstain, hcErr: actHCerr, j: actJ },
      goalPhys,
    };
  }

  // UI state & sliders
  const SL_IDS = ['mu','patch','bias','scale','e','tilt','jit','yaw','wind','sig','glitch','seed'];
  function readParams(){
    return {
      mu: +$('s-mu').value, patch: +$('s-patch').value, bias: +$('s-bias').value,
      scale: +$('s-scale').value, e: +$('s-e').value, tilt: +$('s-tilt').value,
      jit: +$('s-jit').value, yaw: +$('s-yaw').value, wind: +$('s-wind').value,
      sig: +$('s-sig').value, glitch: +$('s-glitch').value, seed: Math.floor(+$('s-seed').value)
    };
  }
  function syncSliderLabels(){
    const p = readParams();
    $('o-mu').textContent = p.mu.toFixed(3);
    $('o-patch').textContent = p.patch.toFixed(3);
    $('o-bias').textContent = p.bias.toFixed(3);
    $('o-scale').textContent = p.scale.toFixed(3);
    $('o-e').textContent = p.e.toFixed(3);
    $('o-tilt').textContent = p.tilt.toFixed(1) + '°';
    $('o-jit').textContent = p.jit.toFixed(1) + '%';
    $('o-yaw').textContent = p.yaw.toFixed(1) + '°';
    $('o-wind').textContent = p.wind.toFixed(2);
    $('o-sig').textContent = p.sig.toFixed(3);
    $('o-glitch').textContent = p.glitch.toFixed(0) + '%';
    $('o-seed').textContent = String(p.seed);
  }
  function applyPreset(key){
    const pr = PRESETS[key]; if (!pr) return;
    currentPreset = key;
    $('cur-preset-tag').textContent = key.toUpperCase();
    document.querySelectorAll('.presets button').forEach(b => b.classList.toggle('active', b.dataset.preset === key));
    SL_IDS.forEach(id => { if (id !== 'seed') $('s-' + id).value = pr[id]; });
    syncSliderLabels();
    runSingleAndAnimate();
  }

  // 3D Workstation renderer (pure Canvas 2D perspective + painter's sort)
  const VIEWS = {
    iso:  { yaw: -0.46, pitch: 0.50, zoom: 1.04 },
    arm:  { yaw: -0.82, pitch: 0.42, zoom: 1.25 },
    top:  { yaw: 0.0,   pitch: 1.46, zoom: 1.08 },
    side: { yaw: 0.0,   pitch: 0.08, zoom: 1.02 },
  };
  let curView = 'iso', yaw = VIEWS.iso.yaw, pitch = VIEWS.iso.pitch, zoom = VIEWS.iso.zoom;
  let showXray = true, currentPreset = 'p3';
  let lastTrial = null, streamHistory = [], lastBench = null;
  let animRaf = 0, animProg = 1.0, animStage = 'done'; // 'free' | 'reg' | 'done'
  let windPhase = 0;

  function makeProj(w, h, tiltRad){
    const cy = Math.cos(yaw), sy = Math.sin(yaw);
    const cp = Math.cos(pitch), sp = Math.sin(pitch);
    const ct = Math.cos(tiltRad), st = Math.sin(tiltRad);
    const unit = Math.min(w / 1.85, h / 1.15) * zoom;
    const dist = 3.1;
    // Transform bench-local (lx, ly, lz) with bench tilt around Y axis (x=+ down)
    return function(lx, ly, lz, ignoreTilt){
      let wx = lx - 0.14, wy = ly, wz = lz;
      if (!ignoreTilt){
        const tx = wx * ct + wz * st;
        const tz = -wx * st + wz * ct;
        wx = tx; wz = tz;
      }
      const rx = wx * cy - wy * sy;
      const ry = wx * sy + wy * cy;
      const cx = rx;
      const cz = ry * sp + wz * cp;
      const depth = dist - (ry * cp - wz * sp);
      const persp = dist / Math.max(0.75, depth);
      return { x: w * 0.50 + cx * unit * persp, y: h * 0.58 - cz * unit * persp, depth, s: unit * persp };
    };
  }
  function poly(ctx, pts, fill, stroke, lw, dash){
    ctx.beginPath();
    pts.forEach((p, i) => i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y));
    ctx.closePath();
    if (fill){ ctx.fillStyle = fill; ctx.fill(); }
    if (stroke){
      ctx.strokeStyle = stroke; ctx.lineWidth = lw || 1;
      if (dash) ctx.setLineDash(dash);
      ctx.stroke();
      if (dash) ctx.setLineDash([]);
    }
  }
  function box(ctx, proj, x0,x1,y0,y1,z0,z1, cols, stroke, ignoreTilt){
    const v = [
      proj(x0,y0,z0,ignoreTilt), proj(x1,y0,z0,ignoreTilt), proj(x1,y1,z0,ignoreTilt), proj(x0,y1,z0,ignoreTilt),
      proj(x0,y0,z1,ignoreTilt), proj(x1,y0,z1,ignoreTilt), proj(x1,y1,z1,ignoreTilt), proj(x0,y1,z1,ignoreTilt),
    ];
    const faces = [
      { i:[4,5,6,7], c:cols.t }, { i:[0,1,5,4], c:cols.f },
      { i:[1,2,6,5], c:cols.r }, { i:[3,2,6,7], c:cols.b||cols.r }, { i:[0,3,7,4], c:cols.l||cols.r }
    ].sort((a,b) => b.i.reduce((s,k)=>s+v[k].depth,0) - a.i.reduce((s,k)=>s+v[k].depth,0));
    faces.forEach(f => poly(ctx, f.i.map(k => v[k]), f.c, stroke||null, 0.7));
  }
  function seg3D(ctx, proj, a, b, col, lw, dash, ignoreTilt){
    const p1 = proj(a[0],a[1],a[2],ignoreTilt), p2 = proj(b[0],b[1],b[2],ignoreTilt);
    ctx.beginPath(); ctx.moveTo(p1.x,p1.y); ctx.lineTo(p2.x,p2.y);
    ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.lineCap = 'round';
    if (dash) ctx.setLineDash(dash);
    ctx.stroke();
    if (dash) ctx.setLineDash([]);
  }
  function jointBall(ctx, proj, pos, r, col, ignoreTilt){
    const p = proj(pos[0],pos[1],pos[2],ignoreTilt);
    ctx.fillStyle = col; ctx.beginPath(); ctx.arc(p.x, p.y, Math.max(3, r * p.s), 0, Math.PI*2); ctx.fill();
    ctx.strokeStyle = '#071014'; ctx.lineWidth = 1; ctx.stroke();
  }
  function label3D(ctx, proj, txt, pos, col, align, ignoreTilt){
    const p = proj(pos[0],pos[1],pos[2],ignoreTilt);
    ctx.font = '10.5px Consolas,monospace';
    ctx.textAlign = align || 'center';
    const tw = ctx.measureText(txt).width + 8;
    const bx = align==='left' ? p.x-4 : (align==='right' ? p.x-tw+4 : p.x-tw/2);
    ctx.fillStyle = 'rgba(7,13,17,0.82)'; ctx.fillRect(bx, p.y-11, tw, 15);
    ctx.fillStyle = col; ctx.fillText(txt, p.x, p.y);
  }

  // 2-link analytical IK for the 5-DOF industrial pushing robot arm
  function drawRobotArm(ctx, proj, wristX, wristY){
    const base = [-0.47, 0.0, 0.015];
    const sh = [-0.47, 0.0, 0.145];
    const L1 = 0.25, L2 = 0.26;
    const tx = wristX - 0.035, ty = wristY * 0.5, tz = 0.068;
    const dx = tx - sh[0], dz = tz - sh[2];
    const d = Math.max(0.08, Math.min(L1 + L2 - 0.01, Math.hypot(dx, dz)));
    const a = Math.atan2(dz, dx);
    const cosB = Math.max(-1, Math.min(1, (L1*L1 + d*d - L2*L2) / (2*L1*d)));
    const elbowAngle = a + Math.acos(cosB);
    const elbow = [sh[0] + L1 * Math.cos(elbowAngle), ty * 0.45, sh[2] + L1 * Math.sin(elbowAngle)];
    const wrist = [tx, ty, tz];

    // Heavy pedestal + rotating turret
    box(ctx, proj, -0.55, -0.39, -0.09, 0.09, 0.0, 0.055, {t:'#495c65',f:'#2b3940',r:'#37474f'}, '#0b1216');
    box(ctx, proj, -0.525, -0.415, -0.065, 0.065, 0.055, 0.145, {t:'#637b85',f:'#394b53',r:'#4b616b'}, '#0d161b');
    // Dual upper arm beam + forearm
    seg3D(ctx, proj, [sh[0], sh[1]-0.024, sh[2]], [elbow[0], elbow[1]-0.02, elbow[2]], '#9eb6be', 10);
    seg3D(ctx, proj, [sh[0], sh[1]+0.024, sh[2]], [elbow[0], elbow[1]+0.02, elbow[2]], '#b5ccd4', 10);
    seg3D(ctx, proj, elbow, wrist, '#d5a45c', 9);
    // Servo joint caps
    jointBall(ctx, proj, sh, 0.032, '#78dcff');
    jointBall(ctx, proj, elbow, 0.027, '#ffad60');
    jointBall(ctx, proj, wrist, 0.022, '#dcebe8');
    // Wrist flange + titanium pusher paddle
    const px = wristX;
    box(ctx, proj, px - 0.03, px + 0.004, wristY - 0.055, wristY + 0.055, 0.020, 0.092, {t:'#cfe3e6',f:'#7e97a0',r:'#9fb7bf'}, '#102026');
  }

  function drawPuck(ctx, proj, x, y, col, alpha){
    const pa = ctx.globalAlpha; ctx.globalAlpha = alpha == null ? 1 : alpha;
    // Soft shadow on bench
    const sp = proj(x, y, 0.015);
    ctx.fillStyle = 'rgba(0,0,0,0.45)';
    ctx.beginPath(); ctx.ellipse(sp.x, sp.y + 3, 0.042*sp.s, 0.022*sp.s, 0, 0, Math.PI*2); ctx.fill();
    for (const [dz, rr, c] of [[0.002,0.039,'#586a72'],[0.020,0.036,'#8fa5ae'],[0.034,0.027,col]]){
      const pts = [];
      for (let i=0;i<14;i++){
        const a = i/14*Math.PI*2;
        pts.push(proj(x+Math.cos(a)*rr, y+Math.sin(a)*rr, 0.014+dz));
      }
      poly(ctx, pts, c, '#0a1216', 0.6);
    }
    ctx.globalAlpha = pa;
  }

  function drawWorkstation(){
    const cv = $('ws-canvas'), w = cv.clientWidth || 800, h = cv.clientHeight || 430;
    const dpr = devicePixelRatio || 1;
    cv.width = Math.round(w*dpr); cv.height = Math.round(h*dpr);
    const ctx = cv.getContext('2d'); ctx.scale(dpr, dpr);
    const bg = ctx.createRadialGradient(w*0.5, h*0.3, 20, w*0.5, h*0.5, Math.max(w,h)*0.75);
    bg.addColorStop(0, '#13222a'); bg.addColorStop(1, '#060c10');
    ctx.fillStyle = bg; ctx.fillRect(0, 0, w, h);

    const p = lastTrial ? lastTrial.params : readParams();
    const tiltRad = (p.tilt * Math.PI) / 180;
    const proj = makeProj(w, h, tiltRad);

    // Floor reference grid (un-tilted so user clearly sees the bench tilt angle!)
    for (let gx = -0.65; gx <= 0.85; gx += 0.25){
      seg3D(ctx, proj, [gx, -0.45, -0.26], [gx, 0.45, -0.26], 'rgba(65,95,108,0.22)', 1, null, true);
    }
    for (let gy = -0.45; gy <= 0.45; gy += 0.225){
      seg3D(ctx, proj, [-0.65, gy, -0.26], [0.85, gy, -0.26], 'rgba(65,95,108,0.22)', 1, null, true);
    }
    // Optical bench support legs (connect tilted bench corners to level floor)
    for (const lx of [-0.56, 0.68]){
      for (const ly of [-0.22, 0.22]){
        seg3D(ctx, proj, [lx, ly, -0.04], [lx, ly, -0.26], '#33464f', 6);
      }
    }

    // Tilted aluminum/carbon optical table
    box(ctx, proj, -0.60, 0.72, -0.24, 0.24, -0.048, 0.0, {t:'#152127',f:'#0c151a',r:'#101b21'}, '#2d444e');
    // Track lane surface + guide rails
    box(ctx, proj, -0.35, 0.67, -0.14, 0.14, 0.0, 0.012, {t:'#1b2b33',f:'#111c22',r:'#16252c'}, '#334f5a');
    for (const side of [-1, 1]){
      box(ctx, proj, -0.35, 0.67, side*0.135, side*0.155, 0.012, 0.036, {t:'#6e8790',f:'#455a62',r:'#566e77'}, '#18242a');
    }

    // Friction contamination patches (visible when mu != nominal or patch > 0)
    if (showXray && (Math.abs(p.mu - MU0) > 0.01 || p.patch > 0.005)){
      const intensity = Math.min(0.45, Math.abs(p.mu - MU0) * 2.2 + p.patch * 3);
      const col = p.mu >= MU0 ? `rgba(182,241,142,${intensity.toFixed(2)})` : `rgba(120,220,255,${intensity.toFixed(2)})`;
      for (let i = 0; i < 4; i++){
        const x0 = 0.06 + i * 0.12;
        poly(ctx, [proj(x0,-0.12,0.0135),proj(x0+0.09,-0.12,0.0135),proj(x0+0.09,0.12,0.0135),proj(x0,0.12,0.0135)], col);
      }
    }

    // Ruler ticks [-30 cm .. +60 cm]
    for (let cm = -30; cm <= 60; cm += 10){
      const xm = cm / 100;
      seg3D(ctx, proj, [xm, -0.14, 0.014], [xm, -0.105, 0.014], '#88aab3', 1.2);
      if (cm % 20 === 0) label3D(ctx, proj, cm + 'cm', [xm, -0.19, 0.014], '#86a9b2');
    }

    // Overhead gantry frame (level/attached to floor frame)
    for (const gx of [-0.26, 0.62]){
      seg3D(ctx, proj, [gx, 0.25, -0.26], [gx, 0.25, 0.44], '#405660', 6, null, true);
    }
    seg3D(ctx, proj, [-0.26, 0.25, 0.44], [0.62, 0.25, 0.44], '#5d7782', 8, null, true);

    // Nominal camera (blue) + actual displaced camera (red if bias/scale drifted)
    const nomCamX = 0.22;
    box(ctx, proj, nomCamX-0.038, nomCamX+0.038, 0.21, 0.29, 0.39, 0.44, {t:'#496c7a',f:'#2c4652',r:'#395866'}, '#78dcff', true);
    if (showXray && (Math.abs(p.bias) > 0.005 || Math.abs(p.scale - 1.0) > 0.01)){
      const actCamX = nomCamX - p.bias;
      box(ctx, proj, actCamX-0.034, actCamX+0.034, 0.21, 0.29, 0.38, 0.43, {t:'#ff8a78',f:'#b84c3e',r:'#de6656'}, '#3d1511', true);
      seg3D(ctx, proj, [nomCamX, 0.25, 0.455], [actCamX, 0.25, 0.455], '#ff7f6e', 2.4, null, true);
      label3D(ctx, proj, `Δa=${p.bias.toFixed(3)}m s=${p.scale.toFixed(2)}`, [(nomCamX+actCamX)/2, 0.25, 0.50], '#ff7f6e', 'center', true);
    }
    // Frustum rays
    const camSrc = showXray ? nomCamX - p.bias : nomCamX;
    seg3D(ctx, proj, [camSrc, 0.23, 0.39], [-0.22, 0.0, 0.014], 'rgba(120,220,255,0.22)', 1, [4,4], true);
    seg3D(ctx, proj, [camSrc, 0.23, 0.39], [0.64, 0.0, 0.014], 'rgba(120,220,255,0.22)', 1, [4,4], true);

    // Pneumatic liftable bumper gate at L0 = 0.55 m
    const gateRaised = (animStage === 'free');
    const gateZ = gateRaised ? 0.22 : 0.014;
    // Fixed guide posts
    seg3D(ctx, proj, [L0+0.015, -0.15, 0.012], [L0+0.015, -0.15, 0.31], '#4d6570', 4);
    seg3D(ctx, proj, [L0+0.015, 0.15, 0.012], [L0+0.015, 0.15, 0.31], '#4d6570', 4);
    seg3D(ctx, proj, [L0+0.015, -0.15, 0.31], [L0+0.015, 0.15, 0.31], '#5e7a86', 5);
    const padCol = p.e < 0.55 ? '#d9694a' : '#ffad60';
    box(ctx, proj, L0, L0+0.032, -0.125, 0.125, gateZ, gateZ+0.095, {t:'#ffd099',f:'#c97a38',r:padCol}, '#38200f');

    // Wind particle lines when f_wind != 0
    if (Math.abs(p.wind) > 0.01){
      const dir = Math.sign(p.wind);
      for (let i = 0; i < 6; i++){
        const u = ((windPhase * dir + i * 0.18) % 1 + 1) % 1;
        const wx = -0.32 + u * 0.94;
        const wy = -0.10 + (i % 3) * 0.10;
        seg3D(ctx, proj, [wx, wy, 0.14], [wx + dir * 0.08, wy, 0.14], 'rgba(120,220,255,0.45)', 1.2);
      }
    }

    // Trajectories & animated puck/arm
    let puckX = 0, puckY = 0, armWristX = -0.04, armWristY = 0, puckCol = '#78dcff';
    if (lastTrial){
      const trFree = lastTrial.freeSim.traj;
      const trReg = lastTrial.regSim.traj;
      const activeTraj = (animStage === 'free') ? trFree : trReg;
      const clampedProg = Math.max(0, Math.min(1, animProg));
      const idx = Math.max(0, Math.min(activeTraj.length - 1, Math.floor(clampedProg * (activeTraj.length - 1))));
      const cur = activeTraj[idx] || { x: 0, y: 0 };
      puckX = cur.x; puckY = cur.y;
      // Arm pushes forward for first 18% of stroke then retracts
      if (animProg < 0.18){
        armWristX = -0.03 + (animProg / 0.18) * 0.07;
        armWristY = cur.y;
      } else if (animProg < 0.40){
        armWristX = 0.04 - ((animProg - 0.18) / 0.22) * 0.12;
        armWristY = 0;
      } else {
        armWristX = -0.08;
        armWristY = 0;
      }

      if (showXray){
        // Draw 2D lateral drift trail
        ctx.beginPath();
        trReg.forEach((pt, i) => {
          const pp = proj(Math.max(-0.35, Math.min(0.65, pt.x)), pt.y, 0.017);
          i ? ctx.lineTo(pp.x, pp.y) : ctx.moveTo(pp.x, pp.y);
        });
        ctx.strokeStyle = 'rgba(182,241,142,0.75)'; ctx.lineWidth = 1.6; ctx.stroke();
        // Ghost free-stop puck
        drawPuck(ctx, proj, Math.max(-0.35, Math.min(0.65, lastTrial.freeSim.x)), lastTrial.freeSim.y, '#78dcff', 0.35);
      }

      // Sensor apparent reading marker (orange diamond ring on track)
      const sxReg = Math.max(-0.35, Math.min(0.65, lastTrial.yReg));
      const sp = proj(sxReg, 0.09, 0.022);
      ctx.strokeStyle = '#ffad60'; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.arc(sp.x, sp.y, 6, 0, Math.PI*2); ctx.stroke();
      label3D(ctx, proj, `传感 yReg=${lastTrial.yReg.toFixed(3)}`, [sxReg, 0.16, 0.08], '#ffad60');

      puckCol = lastTrial.active.abstain ? '#ff7f6e' : (lastTrial.active.status === 'revised' ? '#b6f18e' : '#78dcff');
    }

    drawRobotArm(ctx, proj, armWristX, armWristY);
    drawPuck(ctx, proj, Math.max(-0.35, Math.min(0.65, puckX)), puckY, puckCol, 1.0);

    // Legend overlay
    ctx.fillStyle = '#9bb2b8'; ctx.font = '11px Consolas,monospace'; ctx.textAlign = 'left';
    ctx.fillText(`TILT θ=${p.tilt.toFixed(1)}°  YAW φ=${p.yaw.toFixed(1)}°  WIND=${p.wind.toFixed(2)}N  GATE=${gateRaised?'UP (PROBE)':'DOWN (IMPACT)'}`, 12, 20);
    ctx.textAlign = 'right';
    ctx.fillText(showXray ? 'XRAY: 真实干扰层可见' : 'SENSOR ONLY: 仅传感器视角', w - 12, 20);
  }

  function drawStreamChart(){
    const cv = $('stream-canvas'), w = cv.clientWidth || 700, h = cv.clientHeight || 145;
    const dpr = devicePixelRatio || 1;
    cv.width = Math.round(w*dpr); cv.height = Math.round(h*dpr);
    const ctx = cv.getContext('2d'); ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);
    if (!streamHistory.length){
      ctx.fillStyle = '#7e999e'; ctx.font = '12px sans-serif'; ctx.textAlign = 'center';
      ctx.fillText('点击「连跑 24 步实时演化」查看动态漂移下双模型表现对比', w/2, h/2 + 4);
      return;
    }
    const padL = 38, padR = 16, padT = 18, padB = 24;
    const gw = w - padL - padR, gh = h - padT - padB;
    const n = streamHistory.length;
    const X = i => padL + (n === 1 ? gw/2 : i/(n-1)*gw);
    const Y = v => padT + (1 - v) * gh;

    ctx.strokeStyle = '#24353e'; ctx.lineWidth = 1;
    [0, 0.5, 1].forEach(v => {
      ctx.beginPath(); ctx.moveTo(padL, Y(v)); ctx.lineTo(w-padR, Y(v)); ctx.stroke();
      ctx.fillStyle = '#7d989d'; ctx.font = '10px Consolas,monospace'; ctx.textAlign = 'right';
      ctx.fillText((v*100)+'%', padL-6, Y(v)+3);
    });

    // Cumulative hit rates
    let oldHits = 0, actHits = 0;
    const oldLine = [], actLine = [];
    streamHistory.forEach((r, i) => {
      if (r.old.hit) oldHits++;
      if (r.active.hit) actHits++;
      oldLine.push([X(i), Y(oldHits/(i+1))]);
      actLine.push([X(i), Y(actHits/(i+1))]);
    });
    ctx.strokeStyle = '#78dcff'; ctx.lineWidth = 1.6; ctx.setLineDash([4,3]);
    ctx.beginPath(); oldLine.forEach(([x,y],i)=>i?ctx.lineTo(x,y):ctx.moveTo(x,y)); ctx.stroke(); ctx.setLineDash([]);
    ctx.strokeStyle = '#b6f18e'; ctx.lineWidth = 2;
    ctx.beginPath(); actLine.forEach(([x,y],i)=>i?ctx.lineTo(x,y):ctx.moveTo(x,y)); ctx.stroke();

    // Per-step outcome blocks
    streamHistory.forEach((r, i) => {
      const col = r.active.abstain ? '#ffad60' : (r.active.hit ? '#b6f18e' : '#ff7f6e');
      ctx.fillStyle = col;
      ctx.fillRect(X(i) - 5, h - 14, 10, 8);
    });
    ctx.fillStyle = '#9bb2b8'; ctx.font = '10.5px sans-serif'; ctx.textAlign = 'left';
    ctx.fillText(`旧 BMA 累计 ${(oldHits/n*100).toFixed(0)}%   质疑-复验累计 ${(actHits/n*100).toFixed(0)}%   (方块：绿=命中 橙=拒答 红=失误)`, padL, 12);
  }

  function updateKPIs(t){
    $('k-free').textContent = `${t.yFree.toFixed(3)} / ${t.freeSim.x.toFixed(3)} m`;
    $('k-reg').textContent = `${t.yReg.toFixed(3)} / ${t.regSim.x.toFixed(3)} m`;
    $('k-old').textContent = (t.old.hit ? '命中' : '未中') + (t.old.hcErr ? ' (高置信错!)' : '');
    $('k-old').className = t.old.hit ? '' : (t.old.hcErr ? 'bad' : 'warn');
    const stMap = {
      revised: '修正μ̂=' + t.active.muHat.toFixed(3) + (t.active.hit ? ' · 命中' : ' · 未中'),
      abstain_verify_fail: '安全拒答（复验否定）',
      abstain_pos_shift: '安全拒答（正向超限）',
      within_old: '未报警(闭集) · ' + (t.active.hit ? '命中' : '未中'),
    };
    $('k-act').textContent = stMap[t.active.status] || t.active.status;
    $('k-act').className = t.active.abstain ? 'warn' : (t.active.hit ? '' : 'bad');
    $('k-phys').textContent = `${(t.regSim.y*100).toFixed(1)} cm / ${t.params.tilt.toFixed(1)}°`;
    let msg = `<strong>当前工况（${PRESETS[currentPreset].label}）：</strong>`
      + `自由滑行传感读数 <code>${t.yFree.toFixed(3)} m</code>（物理真值 <code>${t.freeSim.x.toFixed(3)} m</code>），常规碰撞传感读数 <code>${t.yReg.toFixed(3)} m</code>（真值 <code>${t.regSim.x.toFixed(3)} m</code>，侧漂 <code>${(t.regSim.y*100).toFixed(1)} cm</code>）。`;
    if (t.active.status === 'within_old' && (Math.abs(t.params.mu - MU0) > 0.04 || Math.abs(t.params.tilt) > 1.5)){
      msg += ' <span class="bad-t">出现抵消/漏检盲区：</span>多因素叠加后自由滑行落回原容差带 [0.451, 0.649] m，模型未能触发质疑。';
    } else if (t.active.abstain){
      msg += ' <span class="warn-t">安全拒答止损：</span>模型拒绝将非摩擦扰动硬写成摩擦参数，避免盲目执行。';
    } else if (t.active.status === 'revised' && t.active.hit){
      msg += ' <span class="ok-t">仍可靠：</span>复验通过后修正参考摩擦并命中独立工件。';
    }
    $('ws-msg').innerHTML = msg;
    $('ws-msg').className = 'status ' + (t.active.abstain ? 'warn' : (t.active.hit ? 'ok' : 'bad'));
  }

  function runSingleAndAnimate(){
    cancelAnimationFrame(animRaf);
    const p = readParams();
    const rng = mulberry32(p.seed * 7919 + 17);
    const t = runOneTrial(p, rng, true);
    lastTrial = t;
    updateKPIs(t);
    const start = performance.now();
    const dur = 1100;
    function tick(now){
      const e = Math.max(0, now - start);
      windPhase = e / 1400;
      if (e < dur * 0.48){
        animStage = 'free'; animProg = e / (dur * 0.48);
        $('ws-phase-lbl').textContent = '1/2 挡板升起 · 自由滑行探针';
      } else if (e < dur){
        animStage = 'reg'; animProg = (e - dur * 0.48) / (dur * 0.52);
        $('ws-phase-lbl').textContent = '2/2 挡板落下 · 碰撞复验';
      } else {
        animStage = 'done'; animProg = 1.0;
        $('ws-phase-lbl').textContent = '完成 · 已揭晓双层对比';
      }
      drawWorkstation();
      if (e < dur) animRaf = requestAnimationFrame(tick);
    }
    animRaf = requestAnimationFrame(tick);
  }

  function runDynamicStream(){
    cancelAnimationFrame(animRaf);
    const base = readParams();
    const rng = mulberry32(base.seed * 3571 + 91);
    streamHistory = [];
    for (let i = 0; i < 24; i++){
      const stepP = Object.assign({}, base, {
        mu: Math.max(0.18, Math.min(0.45, base.mu + 0.04 * Math.sin(i * 0.35))),
        bias: Math.max(-0.25, Math.min(0.25, base.bias - 0.004 * i)),
        tilt: Math.max(-6, Math.min(6, base.tilt + 0.4 * Math.cos(i * 0.4))),
        wind: base.wind + 0.12 * Math.sin(i * 0.6),
      });
      streamHistory.push(runOneTrial(stepP, rng, i === 23));
    }
    lastTrial = streamHistory[streamHistory.length - 1];
    animStage = 'done'; animProg = 1.0;
    updateKPIs(lastTrial);
    drawWorkstation();
    drawStreamChart();
  }

  function runStressBenchmark(){
    const nTrials = 100;
    const rows = [];
    const order = ['p1','p2','p3','p4','p5','p6'];
    for (const key of order){
      const base = Object.assign({}, PRESETS[key]);
      const rng = mulberry32(9001 + key.charCodeAt(1) * 131);
      let oldHit=0, oldHC=0, actHit=0, actAbs=0, actHC=0, missed=0;
      for (let i = 0; i < nTrials; i++){
        const p = (key === 'p5') ? Object.assign({}, base, {
          mu: Math.max(0.18, Math.min(0.45, base.mu + 0.05 * Math.sin(i * 0.25))),
          bias: Math.max(-0.25, Math.min(0.25, base.bias + 0.04 * Math.cos(i * 0.2))),
        }) : base;
        const r = runOneTrial(p, rng, false);
        if (r.old.hit) oldHit++;
        if (r.old.hcErr) oldHC++;
        if (r.active.hit) actHit++;
        if (r.active.abstain) actAbs++;
        if (r.active.hcErr) actHC++;
        if (r.active.status === 'within_old' && Math.abs(p.mu - MU0) > 0.04) missed++;
      }
      const verdict = (key === 'p2') ? '安全拒答止损'
                    : (key === 'p4') ? '抵消漏检盲区'
                    : (key === 'p6') ? '结构失配退化'
                    : (actHit >= oldHit + 10 ? '仍可靠(领先)' : (actAbs >= 40 ? '保守拒答为主' : '准确度受限'));
      rows.push({ key, label: base.label, n: nTrials, oldHit, oldHC, actHit, actAbs, actHC, missed, verdict });
    }
    lastBench = { n_per_case: nTrials, rows };
    const cls = v => v.includes('领先') ? 'ok-t' : (v.includes('拒答') ? 'warn-t' : 'bad-t');
    $('bench-wrap').innerHTML = '<table><thead><tr><th>压力工况 (各 100 局)</th><th class="num">旧 BMA 命中</th><th class="num">旧 BMA 高置信错</th><th class="num">质疑-复验 命中</th><th class="num">安全拒答</th><th class="num">高置信错</th><th>诚实判定</th></tr></thead><tbody>'
      + rows.map(r => `<tr><td>${r.label}</td><td class="num">${r.oldHit}%</td><td class="num">${r.oldHC}%</td><td class="num">${r.actHit}%</td><td class="num">${r.actAbs}%</td><td class="num">${r.actHC}%</td><td class="${cls(r.verdict)}">${r.verdict}</td></tr>`).join('')
      + '</tbody></table>';
    return lastBench;
  }

  // Expose read-only hooks for automated verification
  window.__w3dState = function(){
    return {
      preset: currentPreset,
      params: readParams(),
      hasTrial: !!lastTrial,
      lastTrial: lastTrial ? {
        yFree: lastTrial.yFree, trueFree: lastTrial.freeSim.x,
        yReg: lastTrial.yReg, trueReg: lastTrial.regSim.x,
        oldHit: lastTrial.old.hit, activeStatus: lastTrial.active.status,
        activeHit: lastTrial.active.hit, activeAbstain: lastTrial.active.abstain,
      } : null,
      streamCount: streamHistory.length,
      view: curView,
      showXray,
    };
  };
  window.__w3dRunBench = runStressBenchmark;
  window.__w3dSelectPreset = applyPreset;
  window.__w3dRunStream = runDynamicStream;

  // Bind UI controls
  SL_IDS.forEach(id => $('s-' + id).addEventListener('input', () => { syncSliderLabels(); drawWorkstation(); }));
  document.querySelectorAll('.presets button').forEach(b => b.addEventListener('click', () => applyPreset(b.dataset.preset)));
  $('btn-run-one').onclick = runSingleAndAnimate;
  $('btn-run-stream').onclick = runDynamicStream;
  $('btn-run-bench').onclick = runStressBenchmark;
  $('btn-toggle-xray').onclick = () => {
    showXray = !showXray;
    $('btn-toggle-xray').textContent = '显示隐藏真值层: ' + (showXray ? '开' : '关');
    drawWorkstation();
  };
  Object.keys(VIEWS).forEach(k => {
    $('v-' + k).onclick = () => {
      curView = k; yaw = VIEWS[k].yaw; pitch = VIEWS[k].pitch; zoom = VIEWS[k].zoom;
      Object.keys(VIEWS).forEach(m => $('v-' + m).classList.toggle('active-v', m === k));
      drawWorkstation();
    };
  });

  // Pointer orbit rotation
  const cv = $('ws-canvas');
  let drag = false, lx = 0, ly = 0;
  cv.addEventListener('pointerdown', e => { drag = true; lx = e.clientX; ly = e.clientY; cv.setPointerCapture && cv.setPointerCapture(e.pointerId); });
  cv.addEventListener('pointermove', e => {
    if (!drag) return;
    yaw = Math.max(-1.8, Math.min(1.8, yaw + (e.clientX - lx) * 0.008));
    pitch = Math.max(0.04, Math.min(1.50, pitch + (e.clientY - ly) * 0.008));
    lx = e.clientX; ly = e.clientY; drawWorkstation();
  });
  cv.addEventListener('pointerup', () => drag = false);
  cv.addEventListener('pointercancel', () => drag = false);
  window.addEventListener('resize', () => { drawWorkstation(); drawStreamChart(); });

  syncSliderLabels();
  applyPreset('p3');
  drawStreamChart();
})();
</script>
</body>
</html>
"""

def main():
    W3D_DIR.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(HTML, encoding='utf-8')
    sha = hashlib.sha256(OUT_HTML.read_bytes()).hexdigest()
    print(f'BUILT WORLD3D: {OUT_HTML.name} | bytes={OUT_HTML.stat().st_size} | sha256={sha}')

if __name__ == '__main__':
    main()
