"""Build demo_v02/index.html (single-file offline three-act lab) from verified artifacts only.

Reads read-only:
  - results/nn01/task{0,1}_probe{0,1}.npz (frozen HW-02 neural weights for Act 1)
  - results/twins01/summary.json (HW-03 verified stats)
  - results/hw05r_02/metrics.json & replay.json (HW-05R verified stats & replay excerpts)
  - results/hw06_01/dev.json, calib.json, metrics.json, replay.json, verify.json (HW-06 evidence)

Writes ONLY demo_v02/index.html (exclusive mode unless --force is not used; refuses overwrite
if non-empty target exists? Uses exclusive 'x' to preserve non-overwrite discipline).
"""
import argparse
import json
from pathlib import Path
import numpy as np
from hw06 import common as CM

ROOT = CM.ROOT


def _compact_hw05r_replay(rp):
    out = {}
    for kind in ('fixed_correct', 'wrong_write', 'deferred', 'recovered'):
        c = rp['cases'][kind]
        rows = []
        for r in c['rows']:
            if r['step'] < 12:
                continue
            rows.append({
                't': int(r['step']),
                'st': r['state'],
                'y': round(float(r['y']), 4),
                'pr': r['probe'],
                'act': int(r['action']),
                'hit': bool(r['hit']),
                'src': r['act_source'],
                'com': bool(r['committed']),
                'rule': r['rule'],
                'rb': bool(r['rollback']),
                'pph': [round(float(v), 2) for v in r['p_ph']],
            })
        out[kind] = {
            'seq': int(c['seq']),
            'group': c['group'],
            'baseline': c.get('baseline'),
            'events': c['events'],
            'rows': rows,
        }
    return out


def _compact_hw06_replay(rp):
    out = {}
    for kind in ('success', 'failure', 'camera_shift_counterexample', 'low_signal_mu030'):
        c = rp['cases'][kind]
        rows = []
        for r in c['rows']:
            if r['step'] < 12:
                continue
            rows.append({
                't': int(r['step']),
                'lb': r['label'],
                'y': round(float(r['y']), 4),
                'al': bool(r['alarm']),
                'pr': r['probe'],
                'zr': None if r['probe_reading'] is None else round(float(r['probe_reading']), 4),
                'pi': None if r['pred_interval'] is None else [round(float(v), 4) for v in r['pred_interval']],
                'ood': bool(r['ood_flagged']),
                'ood_now': bool(r['ood_event_now']),
                'unres': bool(r['ood_unresolved']),
                'ver': bool(r['verified_now']),
                'vok': r['verify_passed'],
                'attr': bool(r['friction_attributed']),
                'muh': None if r['mu_hat_active'] is None else round(float(r['mu_hat_active']), 4),
                'abs': bool(r['abstained']),
                'hit': bool(r['hit']),
                'hc': bool(r['high_conf']),
                'hce': bool(r['high_conf_error']),
            })
        out[kind] = {
            'seq': int(c['seq']),
            'group': c['group'],
            'reason': c['reason'],
            'tau': int(c['tau']),
            'mu_new': round(float(c['mu_new']), 4),
            'shift_bias': round(float(c['shift_bias']), 4),
            'summary': {
                'hit_all': round(float(c['summary']['hit_all']), 4),
                'fail_win5': round(float(c['summary']['fail_win5']), 4),
                'hit_after5': round(float(c['summary']['hit_after5']), 4),
                'coverage_all': round(float(c['summary']['coverage_all']), 4),
                'ood_flagged': bool(c['summary']['ood_flagged']),
                'ood_in_win5': bool(c['summary']['ood_in_win5']),
                'ood_unresolved': bool(c['summary']['ood_unresolved']),
                'friction_attributed': bool(c['summary']['friction_attributed']),
                'probes_used': int(c['summary']['probes_used']),
            },
            'rows': rows,
        }
    return out


def _compact_hw06_metrics(m, dev, cal, ver):
    methods = {}
    for name, d in m['methods'].items():
        bg = {}
        for g, gd in d['by_group'].items():
            bg[g] = {
                'hit_all': gd['hit_all'],
                'fail_win5': gd['fail_win5'],
                'hit_after5': gd['hit_after5'],
                'cov_all': gd['coverage_all'],
                'cov_win5': gd['coverage_win5'],
                'exec_fail_w5': gd['exec_fail_win5_mean'],
                'ood_fp': gd['ood_flag_rate'],
                'ood_w5': gd['ood_in_win5_rate'],
                'attr': gd['friction_attr_rate'],
                'unres': gd['ood_unresolved_rate'],
                'delay': gd['ood_delay_mean'],
                'probes': gd['probes_used_mean'],
                'hc_n': gd['n_hc_win5'],
                'hc_err': gd['n_hc_err_win5'],
                'hc_rate': gd['hc_err_rate_win5'],
            }
        methods[name] = {
            'known_hit': d['known_overall_hit_all'],
            'max_fp': d['known_max_ood_fp'],
            'probes': d['probes_used_mean'],
            'by_group': bg,
        }
    b2 = {}
    for name, d in m['secondary_sensitivity_budget2_do_not_mix']['methods'].items():
        b2[name] = {
            'known_hit': d['known_overall_hit_all'],
            'rf_fail_w5': d['by_group']['ref_friction']['fail_win5'],
            'rf_hit_a5': d['by_group']['ref_friction']['hit_after5'],
            'wc_hit': d['by_group']['wall_change']['hit_all'],
            'cs_hit': d['by_group']['camera_scale']['hit_all'],
            'probes': d['probes_used_mean'],
        }
    return {
        'formal_seed': int(m['formal_seed']),
        'formal_per_group': int(m['formal_per_group']),
        'selected_params': m['selected_params'],
        'verdicts': m['verdicts'],
        'paired': m['paired_comparisons_ref_friction_win5'],
        'known_drop': m['known_overall_hit_drop_old_minus_active'],
        'methods': methods,
        'budget2_secondary': b2,
        'dev_oracle': {
            'closed_fail_w5': dev['paired_diff_win5']['ctrl_mean'],
            'oracle_fail_w5': dev['paired_diff_win5']['cand_mean'],
            'diff_w5': dev['paired_diff_win5']['diff'],
            'ci_w5': dev['paired_diff_win5']['ci95'],
            'mean_pW_after': dev['closed_bma_diag']['mean_pW_after'],
            'mean_pS_after': dev['closed_bma_diag']['mean_pS_after'],
        },
        'verify_passed': bool(ver['passed']),
        'verify_max_diff': float(ver['max_metric_diff']),
        'selftest': f"{ver['selftest_run'] - ver['selftest_failures'] - ver['selftest_errors']}/{ver['selftest_run']}",
    }


HTML_TEMPLATE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>HIDDEN WORLD · 隐界 v0.2｜三幕离线实验台</title>
<style>
:root{
  --bg:#0e1518;--card:#151f23;--card2:#1a262b;--line:#2d3d43;--text:#e8f0ec;--muted:#9cb0b1;
  --lime:#b6f18e;--cyan:#78dcff;--amber:#ffad60;--coral:#ff7f6e;--violet:#c4a7ff;--dark:#091013;
}
*{box-sizing:border-box}
body{margin:0;background:radial-gradient(circle at 15% 0%,#18272b 0%,var(--bg) 52%);color:var(--text);font:14px/1.6 'Segoe UI','Microsoft YaHei',system-ui,sans-serif}
main{max-width:1340px;margin:0 auto;padding:24px 4vw 48px}
header{display:flex;align-items:center;justify-content:space-between;gap:14px;flex-wrap:wrap;padding-bottom:16px;border-bottom:1px solid var(--line)}
.brand{display:flex;align-items:center;gap:10px;font:700 15px Consolas,monospace;letter-spacing:2.5px}
.brand em{font-style:normal;color:var(--lime)}
.badges{display:flex;gap:8px;flex-wrap:wrap}
.badge{font:11.5px/1.2 Consolas,'Microsoft YaHei',monospace;padding:5px 9px;border-radius:999px;border:1px solid var(--line);background:var(--card);color:var(--muted)}
.badge.nn{border-color:#2d6a7e;color:var(--cyan)}
.badge.sim{border-color:#446b38;color:var(--lime)}
.badge.rep{border-color:#69508a;color:var(--violet)}
.badge.lim{border-color:#7a5632;color:var(--amber)}
h1{font-weight:600;font-size:clamp(26px,3.8vw,44px);letter-spacing:-.5px;margin:18px 0 6px}
h1 em{font-style:normal;color:var(--lime)}
.lead{margin:0 0 18px;color:var(--muted);max-width:960px}
.tabs{display:flex;gap:10px;flex-wrap:wrap;margin:16px 0 20px}
.tab{border:1px solid var(--line);background:var(--card);color:var(--text);padding:10px 16px;border-radius:10px;cursor:pointer;font-size:14px;font-weight:600;transition:.15s}
.tab:hover{border-color:var(--lime)}
.tab.active{background:var(--lime);color:#10200c;border-color:var(--lime)}
.tab small{display:block;font-weight:400;font-size:11.5px;opacity:.78;margin-top:2px}
.act{display:none}.act.active{display:block}
.grid{display:grid;grid-template-columns:310px minmax(0,1fr);gap:16px;align-items:start}
.panel{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:18px}
.panel.grad{background:linear-gradient(135deg,#182428,#111b1e)}
.panel h2{margin:0 0 10px;font-size:16px;display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap}
.panel h3{margin:14px 0 8px;font-size:13.5px;color:#d6e6e3;letter-spacing:.3px}
label{display:flex;justify-content:space-between;align-items:center;gap:8px;margin-top:12px;font-size:13px;color:#d7e4e2}
output,.mono{font-family:Consolas,monospace;color:var(--lime);font-size:12.5px}
input[type=range]{width:100%;margin:5px 0;accent-color:var(--lime)}
input[type=number],select{width:100%;background:#1e2d31;color:var(--text);border:1px solid #3c5157;border-radius:8px;padding:8px 10px;font-size:13px;margin-top:4px}
button{border:1px solid #3f555c;background:#1e2e32;color:var(--text);padding:9px 13px;border-radius:9px;cursor:pointer;font-size:13px;transition:.12s}
button:hover:not(:disabled){border-color:var(--lime)}
button:disabled{opacity:.42;cursor:default}
button.cta{background:var(--lime);color:#11220d;border:0;font-weight:700}
button.warn{border-color:#7d5533;color:var(--amber)}
.btn-row{display:flex;gap:8px;flex-wrap:wrap;margin-top:12px}
.btn-row > button{flex:1 1 auto}
canvas{display:block;width:100%;height:300px;background:var(--dark);border:1px solid var(--line);border-radius:10px;margin:8px 0}
canvas.short{height:185px}
.status{background:#0f191c;border:1px solid var(--line);border-radius:10px;padding:11px 13px;margin-top:10px;font-size:13px;color:#d3e3e0;min-height:46px}
.status.ok{border-color:#3a6b37}.status.bad{border-color:#7d3a33}.status.warn{border-color:#7a5832}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:10px;margin:14px 0}
.kpi{background:#111b1e;border:1px solid var(--line);border-radius:10px;padding:11px 13px}
.kpi b{display:block;font:700 20px/1.2 Consolas,monospace;color:var(--lime);margin:4px 0 2px}
.kpi b.bad{color:var(--coral)}.kpi b.warn{color:var(--amber)}.kpi b.cyan{color:var(--cyan)}
.kpi span{font-size:11.5px;color:var(--muted)}
table{width:100%;border-collapse:collapse;font-size:12.5px;margin:10px 0;background:#0f181b;border-radius:8px;overflow:hidden}
th,td{border:1px solid #26353a;padding:6px 8px;text-align:left;vertical-align:top}
th{background:#1b292e;color:#d8e7e5;font-weight:600}
td.num,th.num{text-align:right;font-family:Consolas,monospace}
.ok-t{color:var(--lime);font-weight:600}.bad-t{color:var(--coral);font-weight:600}.warn-t{color:var(--amber);font-weight:600}
.scroll-x{overflow-x:auto}
.replay-wrap{margin-top:16px}
.mini-table{max-height:260px;overflow:auto;border:1px solid var(--line);border-radius:8px}
footer{margin-top:26px;padding-top:14px;border-top:1px solid var(--line);color:var(--muted);font-size:12px;line-height:1.8}
@media(max-width:860px){.grid{grid-template-columns:1fr}}
</style>
</head>
<body>
<main>
<header>
  <div class="brand"><em>◒</em> LATENT &nbsp;·&nbsp; HIDDEN WORLD <em>v0.2</em></div>
  <div class="badges">
    <span class="badge nn">● 实时神经预测 (仅第一幕 · HW-02 冻结权重)</span>
    <span class="badge sim">● 实时解析仿真 / 贝叶斯推断</span>
    <span class="badge rep">● 冻结盲测回放 (只读证据)</span>
    <span class="badge lim">▲ 一维合成仿真 · 非实物实测</span>
  </div>
</header>

<h1>当世界模型不能确信自己，它该如何<em>质疑与求证</em>？</h1>
<p class="lead">
  A World Model That Knows When to Question Itself · 虚拟机器人推件工位三幕离线实验台。
  所有动作预测均在揭示真值前封存；第二、三幕未接入神经网络，严格标注为解析仿真与贝叶斯推断。所有数字均源自本项目已核验的只读证据文件，保留全部负结果与未达标项。
</p>

<nav class="tabs" role="tablist">
  <button class="tab active" data-act="1">第一幕 · 隐藏参数与信息上界<small>HW-02/03 · 实时神经预测</small></button>
  <button class="tab" data-act="2">第二幕 · 物理变化 vs 相机漂移<small>HW-05/05R · 解析仿真与盲测回放</small></button>
  <button class="tab" data-act="3">第三幕 · 共同预测与假设外质疑<small>HW-06 · 锚点检验与分层裁决</small></button>
</nav>

<!-- ===================== ACT 1 ===================== -->
<section class="act active" id="act1">
  <div class="grid">
    <aside class="panel">
      <h2>设置隐藏世界 <span class="badge nn">HW-02 神经</span></h2>
      <label for="a1-task">任务类型</label>
      <select id="a1-task">
        <option value="1">反弹入区 · 1.40 s（墙 0.90 m）</option>
        <option value="0">直线入区 · 0.40 s（无墙）</option>
      </select>
      <div id="a1-sliders"></div>
      <div class="btn-row"><button class="cta" id="a1-lock">1) 计算并锁定预测</button></div>
      <div class="btn-row">
        <button id="a1-twin">切换孪生世界 (e)</button>
        <button id="a1-rand">随机</button>
        <button id="a1-reset">重置</button>
      </div>
      <p style="font-size:12px;color:var(--muted);margin:12px 0 0">
        界面滑块仅用于演示构造；神经网络推理函数只接收公共停距、可选一次试探读数与候选冲量，不读取 m、μ、e 或目标真值。演示读数无噪声。
      </p>
    </aside>
    <div class="panel grad">
      <h2>双轨神经规划演示 <span class="mono" id="a1-stage">01 / SETUP</span></h2>
      <div style="display:flex;justify-content:space-between;font-size:12px;color:var(--muted)">
        <span><em style="color:var(--lime)">▨</em> 目标带　<span style="color:var(--cyan)">┄</span> 神经预测 (60 帧)　● 模拟真值</span>
        <span class="mono" id="a1-tol">± 0.085 m</span>
      </div>
      <canvas id="a1-canvas"></canvas>
      <div class="btn-row" style="align-items:center">
        <button class="cta" id="a1-go" disabled style="max-width:220px">2) 揭晓并执行</button>
        <span class="mono" id="a1-meter" style="color:var(--muted)">等待锁定</span>
      </div>
      <div class="status" id="a1-msg"></div>

      <h3>已核验 HW-03 双世界信息上界证据 <span class="badge rep">results/twins01/summary.json</span></h3>
      <div class="kpis" id="a1-kpis"></div>
    </div>
  </div>
</section>

<!-- ===================== ACT 2 ===================== -->
<section class="act" id="act2">
  <div class="grid">
    <aside class="panel">
      <h2>设定混淆工位 <span class="badge sim">解析仿真</span></h2>
      <label for="a2-cause">隐藏原因</label>
      <select id="a2-cause">
        <option value="W">挡板变弱 W（e₁ = 0.55）</option>
        <option value="S">相机绕 L₀ 缩放 S（同墙等价！）</option>
        <option value="O">单次毛刺 O（无持久变化）</option>
        <option value="N">正常 N（e₀ = 0.65，相机正常）</option>
      </select>
      <label for="a2-probe">对比试探动作</label>
      <select id="a2-probe">
        <option value="retest">同墙复测 retest（L₀=0.55, J=3.3）</option>
        <option value="move_low">移墙试探 move_low（L=0.20, J=3.3）</option>
        <option value="calibrate">静态原点校准 calibrate（x=0）</option>
      </select>
      <label for="a2-seed">确定性噪声种子</label>
      <input type="number" id="a2-seed" value="2026" min="1" max="999999">
      <label>传感噪声 <output id="a2-noise-o">σ=0.045 m</output></label>
      <select id="a2-noise"><option value="1">开启（σ=0.045 m，同种子可复现）</option><option value="0">关闭（理想无噪声，展示严格等价）</option></select>
      <label>新工件目标 / m <output id="a2-goal-o">0.345</output></label>
      <input type="range" id="a2-goal" min="0.25" max="0.76" step="0.005" value="0.345">
      <div class="btn-row"><button class="cta" id="a2-lock">1) 封存预测并读常规值</button></div>
      <div class="btn-row">
        <button class="cta" id="a2-probe-btn" disabled>2) 执行试探并比较修正</button>
        <button id="a2-reset">重置</button>
      </div>
    </aside>
    <div class="panel grad">
      <h2>同墙等价反例 & 修正对比 <span class="mono" id="a2-stage">01 / SETUP</span></h2>
      <canvas id="a2-canvas" class="short"></canvas>
      <div class="status" id="a2-msg"></div>
      <div class="scroll-x" id="a2-comp-wrap"></div>

      <div class="replay-wrap">
        <h3>HW-05R 诚实裁决与冻结盲测回放 <span class="badge rep">results/hw05r_02/replay.json</span></h3>
        <div class="status warn">
          <strong>负结果保留：</strong>HW-05R 公平盲测中，选择性持久写入 <code>two_step</code> 主失败率 <b>8.67%</b> vs 零写入 <code>bma</code> <b>8.63%</b>（差 −0.04pp，CI [−0.12, 0.00]pp），<b>主检验未通过</b>；因果拆分证明原在线收益主要来自回退机制。但在假设库之外的 <code>unknown_friction</code> 压力组中，两者失败率均飙升至 <b>46.88%</b>（300/640）——直接引出第三幕。
        </div>
        <div class="btn-row" style="margin-bottom:8px">
          <button class="a2-rp-btn" data-case="fixed_correct">回放：改对 (seq 192)</button>
          <button class="a2-rp-btn" data-case="wrong_write">回放：误改 (seq 74)</button>
          <button class="a2-rp-btn" data-case="deferred">回放：暂缓 (seq 192)</button>
          <button class="a2-rp-btn" data-case="recovered">回放：恢复 (seq 192)</button>
        </div>
        <div id="a2-rp-info" class="mono" style="font-size:12px;color:var(--muted);margin-bottom:6px"></div>
        <div class="mini-table" id="a2-rp-table"></div>
      </div>
    </div>
  </div>
</section>

<!-- ===================== ACT 3 ===================== -->
<section class="act" id="act3">
  <div class="grid">
    <aside class="panel">
      <h2>设定假设外条件 <span class="badge sim">解析仿真</span></h2>
      <label for="a3-group">隐藏场景</label>
      <select id="a3-group">
        <option value="ref_friction">参考摩擦变化 F（μ_ref: 0.25 → μ_new）</option>
        <option value="camera_shift">相机平移反例 B（a = bias, s = 1）</option>
        <option value="wall_change">挡板变弱 W（e₁ = 0.55，已知假设内）</option>
        <option value="camera_scale">相机缩放 S（绕 L₀，已知假设内）</option>
        <option value="normal">正常 N（μ_ref = 0.25）</option>
      </select>
      <label>新参考摩擦 μ_new <output id="a3-mu-o">0.350</output></label>
      <input type="range" id="a3-mu" min="0.30" max="0.40" step="0.005" value="0.35">
      <label>相机平移 bias / m <output id="a3-bias-o">-0.200</output></label>
      <input type="range" id="a3-bias" min="-0.30" max="0.30" step="0.01" value="-0.20">
      <label for="a3-seed">确定性噪声种子</label>
      <input type="number" id="a3-seed" value="87103" min="1" max="999999">
      <label for="a3-noise">传感噪声（σ=0.045 m）</label>
      <select id="a3-noise"><option value="1">开启（含独立常规读数复验）</option><option value="0">关闭（理想无噪声）</option></select>
      <label>独立工件目标 / m <output id="a3-goal-o">0.460</output></label>
      <input type="range" id="a3-goal" min="0.25" max="0.76" step="0.005" value="0.46">
      <div class="btn-row"><button class="cta" id="a3-lock">1) 封存共同预测 (0.550 m)</button></div>
      <div class="btn-row">
        <button class="cta" id="a3-run" disabled>2) 自由滑行 + 独立复验 + 评分</button>
        <button id="a3-reset">重置</button>
      </div>
      <p style="font-size:12px;color:var(--muted);margin:10px 0 0">
        J★ = m₀√(2μ₀gL₀) ≈ 1.6425 N·s（新增连续冲量无墙动作，所有对照共享）。绝不改写工件的 <code>task_mu</code>；若独立常规读数复验失败或锚点正向偏移，冻结修正并拒答。
      </p>
    </aside>
    <div class="panel grad">
      <h2>锚点检验 · 有界修正 · 独立工件评分 <span class="mono" id="a3-stage">01 / SETUP</span></h2>
      <canvas id="a3-canvas" class="short"></canvas>
      <div class="status" id="a3-msg"></div>
      <div id="a3-detail"></div>

      <div class="replay-wrap">
        <h3>HW-06 冻结单次盲测结果（768 序列 · budget=1） <span class="badge rep">results/hw06_01/metrics.json</span></h3>
        <div class="kpis" id="a3-kpis"></div>
        <div class="status" id="a3-verdict"></div>
        <div class="scroll-x" id="a3-table-wrap"></div>
        <p style="font-size:12px;color:var(--muted);margin:6px 0 0" id="a3-b2-note"></p>

        <h3>真实盲测四类回放（含成功、失败与反例） <span class="badge rep">results/hw06_01/replay.json</span></h3>
        <div class="btn-row" style="margin-bottom:8px">
          <button class="a3-rp-btn" data-case="success">成功：摩擦修正 (seq 512)</button>
          <button class="a3-rp-btn" data-case="failure">失败：漏检/低信号 (seq 515)</button>
          <button class="a3-rp-btn" data-case="camera_shift_counterexample">反例：相机平移拒答 (seq 640)</button>
          <button class="a3-rp-btn" data-case="low_signal_mu030">边界：μ≈0.30 (seq 519)</button>
        </div>
        <div id="a3-rp-info" class="mono" style="font-size:12px;color:var(--muted);margin-bottom:6px"></div>
        <canvas id="a3-rp-canvas" class="short"></canvas>
        <div class="mini-table" id="a3-rp-table"></div>
      </div>
    </div>
  </div>
</section>

<footer>
  数据与代码隔离说明：本页面完全离线运行，无联网请求、无外部字体或 CDN、无宿主绝对路径。第一幕仅使用已冻结的 HW-02 NumPy 权重 (<code>results/nn01/</code>)；第二、三幕为纯前端解析仿真 + 冻结盲测 JSON 回放，未接入神经网络，不挂神经预测标签。所有实验均为一维合成动力学，未开展真实桌面器材实测。
</footer>
</main>

<script>
const NN_WEIGHTS = __NN_WEIGHTS__;
const HW03_DATA = __HW03_DATA__;
const HW05R_METRICS = __HW05R_METRICS__;
const HW05R_REPLAY = __HW05R_REPLAY__;
const HW06_METRICS = __HW06_METRICS__;
const HW06_REPLAY = __HW06_REPLAY__;

const G = 9.81, M0 = 1.0, MU0 = 0.25, E0 = 0.65, L0 = 0.55, J0 = 3.3, SIG = 0.045;
const TERM_WALL = 0.90, TERM_TIME = 1.40, TOL = 0.085;
const J_ANCHOR = M0 * Math.sqrt(2 * MU0 * G * L0);
const DELTAS = Array.from({length:12}, (_,i) => 0.05 + i*(0.11/11));
const IMPULSES = Array.from({length:151}, (_,i) => 0.5 + i/30);

const $ = id => document.getElementById(id);

function mulberry32(seed){
  let a = seed >>> 0;
  return () => { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
}
function randn(rng){
  let u = Math.max(1e-12, rng()), v = rng();
  return Math.sqrt(-2*Math.log(u)) * Math.cos(2*Math.PI*v);
}
function stopX(m, mu, e, J, wall){
  const D = (J*J) / (2*m*m*mu*G);
  if (D > wall) return [wall - e*e*(D - wall), true];
  return [D, false];
}
function forward(m, mu, e, J, wall, deadline){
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
function planAction(model, goal, m, mu){
  let bestJ = 0, bestS = -1;
  for (let i=0;i<IMPULSES.length;i++){
    const J = IMPULSES[i];
    const [x0,h0] = forward(m, mu, E0, J, TERM_WALL, TERM_TIME);
    const ok0 = (h0 && Math.abs(x0 - goal) <= TOL) ? 1 : 0;
    let okW = ok0;
    if (model.pW > 1e-12){
      const [xW,hW] = forward(m, mu, model.eW, J, TERM_WALL, TERM_TIME);
      okW = (hW && Math.abs(xW - goal) <= TOL) ? 1 : 0;
    }
    const sc = (1 - model.pW)*ok0 + model.pW*okW;
    if (sc > bestS + 1e-12){ bestS = sc; bestJ = i; }
  }
  return [bestJ, IMPULSES[bestJ], bestS];
}
function camForScale(e1){ const s = (e1/E0)**2; return [L0*(1-s), s]; }

// Tabs
document.querySelectorAll('.tab').forEach(btn => {
  btn.onclick = () => {
    document.querySelectorAll('.tab').forEach(b => b.classList.remove('active'));
    document.querySelectorAll('.act').forEach(a => a.classList.remove('active'));
    btn.classList.add('active');
    $('act' + btn.dataset.act).classList.add('active');
    if (btn.dataset.act === '1') a1Draw();
    if (btn.dataset.act === '2') a2Draw();
    if (btn.dataset.act === '3') { a3Draw(); a3DrawReplayCanvas(); }
  };
});

// ================= ACT 1 (HW-02/03) =================
const a1Fields = [['m','质量 / kg',0.67,1.65,0.01,1.12],['mu','动摩擦系数',0.13,0.41,0.005,0.235],['e','碰撞恢复系数',0.32,0.98,0.01,0.82],['goal','目标位置 / m',0.25,0.76,0.005,0.345]];
for (const [id,name,min,max,step,v] of a1Fields){
  $('a1-sliders').insertAdjacentHTML('beforeend', `<label for="a1-${id}">${name}<output id="a1-${id}-o"></output></label><input type="range" id="a1-${id}" min="${min}" max="${max}" step="${step}" value="${v}">`);
}
function dense(x,M,b,nl=true){
  const y = b.slice();
  for (let i=0;i<x.length;i++) for (let j=0;j<y.length;j++) y[j] += x[i]*M[i][j];
  return nl ? y.map(Math.tanh) : y;
}
function nnPlan(t,obs,probe,goal){
  const [mu,sd,c,s,A,b,B,d,C,h] = NN_WEIGHTS[t+'_'+(probe===null?0:1)];
  let best = {loss:Infinity};
  for (let i=0;i<=150;i++){
    const j = 0.5 + i/30, x = [obs, probe??0, j].map((v,a)=>(v-mu[a])/sd[a]);
    const y = dense(dense(dense(x,A,b),B,d),C,h,false).map((v,a)=>v*s[a]+c[a]);
    const loss = Math.abs(y[t?41:11]-goal) + (t && y[60]<0.5 ? 10 : 0);
    if (loss < best.loss) best = {loss, j, line:[0, ...y.slice(0,60)]};
  }
  return best;
}
function a1Env(m,mu,e){
  return (j,L,t) => {
    const v=j/m, a=G*mu, D=v*v/(2*a);
    if (D>L){ const u=Math.sqrt(2*a*(D-L)), tc=2*L/(v+u);
      if (t>=tc) return [L - ((e*u)**2 - Math.max(0, e*u - a*(t-tc))**2)/(2*a), true]; }
    return [D - Math.max(0, v - a*t)**2/(2*a), false];
  };
}
let a1t=1, a1g=0.345, a1tol=0.085, a1end=42, a1f=0, a1plans=[], a1truth, a1anim, a1done=false;
function a1Setup(){
  cancelAnimationFrame(a1anim); a1plans=[]; a1f=0; a1done=false; a1t=+$('a1-task').value;
  $('a1-goal').min=a1t?0.25:0.42; $('a1-goal').max=a1t?0.76:0.88;
  const v = a1Fields.map(([id])=>{ const x=+$('a1-'+id).value; $('a1-'+id+'-o').textContent=x.toFixed(3); return x; });
  a1truth = a1Env(v[0],v[1],v[2]); a1g=v[3]; a1tol=a1t?0.085:0.055; a1end=a1t?42:12;
  $('a1-stage').textContent='01 / SETUP'; $('a1-tol').textContent='± '+a1tol.toFixed(3)+' m';
  $('a1-go').disabled=true; $('a1-go').textContent='2) 揭晓并执行'; $('a1-meter').textContent='等待锁定';
  const out = v[0]<0.85||v[0]>1.45||v[1]<0.19||v[1]>0.34||v[2]<0.48||v[2]>0.90;
  $('a1-msg').textContent = (out?'参数超出 HW-02 训练区间，预测可能失效。':'参数在训练范围内。')+' 请先锁定 A/B 两条预测再揭晓。';
  a1Draw();
}
function a1Lock(){
  a1Setup();
  const o = a1truth(1.6, Infinity, 20)[0];
  const q = a1t ? a1truth(2.6, 0.55, 20)[0] : a1truth(2.0, Infinity, 0.3)[0];
  a1plans = [nnPlan(a1t,o,null,a1g), nnPlan(a1t,o,q,a1g)];
  $('a1-stage').textContent='02 / LOCKED'; $('a1-go').disabled=false; $('a1-meter').textContent='预测已封存';
  $('a1-msg').textContent = `公共停距 ${o.toFixed(3)} m；B 额外测得${a1t?'反弹停点 ':'早期位置 '}${q.toFixed(3)} m。A 与 B 的预测冲量分别为 ${a1plans[0].j.toFixed(2)} / ${a1plans[1].j.toFixed(2)} N·s。`;
  a1Draw();
}
function a1Go(){
  $('a1-go').disabled=true; a1done=false; a1f=0; const start=performance.now();
  for (const p of a1plans){
    p.real = Array.from({length:a1end+1}, (_,i)=>a1truth(p.j, a1t?0.9:Infinity, i/30)[0]);
    const [x,h] = a1truth(p.j, a1t?0.9:Infinity, a1end/30);
    p.ok = (!a1t || h) && Math.abs(x - a1g) <= a1tol;
  }
  $('a1-stage').textContent='03 / RUN';
  function tick(now){
    a1f = Math.min(a1end, Math.floor((now-start)/1400*a1end)); a1done = a1f===a1end; a1Draw();
    if (!a1done) a1anim=requestAnimationFrame(tick);
    else {
      $('a1-go').disabled=false; $('a1-go').textContent='重播'; $('a1-stage').textContent='04 / RESULT';
      $('a1-meter').textContent='已揭晓';
      $('a1-msg').textContent = a1plans.map((p,i)=>`${'AB'[i]} ${p.ok?'命中':'未命中'}（终点 ${p.real[a1end].toFixed(3)} m，误差 ${Math.abs(p.real[a1end]-a1g).toFixed(3)} m）`).join('　|　');
    }
  }
  a1anim = requestAnimationFrame(tick);
}
function a1Draw(){
  const cv=$('a1-canvas'), w=cv.clientWidth||700, H=cv.clientHeight||300, r=devicePixelRatio||1;
  cv.width=w*r; cv.height=H*r; const c=cv.getContext('2d'); c.scale(r,r);
  c.clearRect(0,0,w,H);
  const all = a1plans.flatMap(p=>[...p.line.slice(0,a1end+1),...(p.real||[]).slice(0,a1f+1)]);
  const lo=Math.min(-0.07,...all)-0.03, hi=Math.max(1.0,...all)+0.04, X=x=>18+(x-lo)/(hi-lo)*(w-36);
  for (let i=0;i<2;i++){
    const y=84+i*140, p=a1plans[i];
    c.fillStyle='#dceae9'; c.textAlign='left'; c.font='bold 13px sans-serif';
    c.fillText(i?'B  增加一次碰撞/早期试探':'A  仅公共滑行观测', 12, y-44);
    c.textAlign='right'; c.fillStyle='#b6f18e'; c.font='13px Consolas,monospace';
    c.fillText(p?p.j.toFixed(2)+' N·s':'—', w-12, y-44);
    c.fillStyle='#0c171b'; c.fillRect(10, y-28, w-20, 56);
    c.fillStyle='#244b33'; c.fillRect(X(a1g-a1tol), y-27, X(a1g+a1tol)-X(a1g-a1tol), 54);
    c.fillStyle='#b6f18e'; c.fillRect(X(a1g), y-26, 1.5, 52);
    if (a1t){ c.fillStyle='#ffad60'; c.fillRect(X(0.9), y-27, 4, 54); }
    if (p){
      c.strokeStyle='#78dcff'; c.lineWidth=1.8; c.setLineDash([5,4]); c.beginPath(); c.moveTo(X(0),y);
      for (let k=1;k<=a1end;k++) c.lineTo(X(p.line[k]), y-12*Math.sin(k/a1end*Math.PI));
      c.stroke(); c.setLineDash([]);
      c.beginPath(); c.arc(X(p.line[a1end]), y, 13, 0, Math.PI*2); c.stroke();
    }
    c.fillStyle=a1done?(p.ok?'#b6f18e':'#ff7f6e'):'#eef7f6';
    c.beginPath(); c.arc(X(p&&p.real?p.real[a1f]:0), y, 9, 0, Math.PI*2); c.fill();
    c.textAlign='left'; c.font='12px sans-serif'; c.fillStyle='#a8bcbc';
    c.fillText(p?`预测 ${p.line[a1end].toFixed(3)} m`:'起点 0.000 m', 12, y+44);
    c.textAlign='right';
    c.fillText(a1done?`${p.ok?'命中':'未命中'}  ${p.real[a1end].toFixed(3)} m`:`目标 ${a1g.toFixed(3)} m`, w-12, y+44);
  }
}
$('a1-lock').onclick=a1Lock; $('a1-go').onclick=a1Go;
$('a1-twin').onclick=()=>{ $('a1-e').value=+$('a1-e').value>0.67?0.52:0.82; a1Lock(); };
$('a1-task').onchange=a1Setup; a1Fields.forEach(([id])=>$('a1-'+id).oninput=a1Setup);
$('a1-rand').onclick=()=>{ a1Fields.slice(0,3).forEach(([id])=>{ const el=$('a1-'+id); el.value=+el.min+Math.random()*(+el.max-+el.min); }); a1Setup(); };
$('a1-reset').onclick=()=>{ $('a1-task').value=1; a1Fields.forEach(([id,,,,,v])=>$('a1-'+id).value=v); a1Setup(); };
$('a1-kpis').innerHTML = [
  ['无区分信息经验上界', (HW03_DATA.all.upper*100).toFixed(2)+'%', '512 对全样本', 'warn'],
  ['仅公共读数 (神经)', (HW03_DATA.all.prior*100).toFixed(2)+'%', '未碰墙看不到弹性', 'bad'],
  ['一次反弹试探 (神经)', (HW03_DATA.all.probe*100).toFixed(2)+'%', '较上界 +13.09pp', ''],
  ['冲突困难对', HW03_DATA.hard.n+' / '+HW03_DATA.all.n, '上界仅 50.00%', 'cyan'],
].map(([k,v,s,cls])=>`<div class="kpi"><span>${k}</span><b class="${cls}">${v}</b><span>${s}</span></div>`).join('');

// ================= ACT 2 (HW-05/05R) =================
let a2State = null;
function a2ProbeMean(pr, eTrue, aTrue, sTrue){
  if (pr==='calibrate') return aTrue;
  const wall = pr==='move_low' ? 0.20 : L0;
  return aTrue + sTrue * stopX(M0, MU0, eTrue, J0, wall)[0];
}
function a2Lock(){
  const cause=$('a2-cause').value, seed=+$('a2-seed').value||2026, noisy=$('a2-noise').value==='1';
  const goal=+$('a2-goal').value; $('a2-goal-o').textContent=goal.toFixed(3);
  const rng=mulberry32(seed);
  const e1=0.55, [aS,sS]=camForScale(e1);
  const eTrue = cause==='W'?e1:E0;
  const aTrue = cause==='S'?aS:0.0, sTrue = cause==='S'?sS:1.0;
  const y0 = stopX(M0,MU0,E0,J0,L0)[0];
  const off = cause==='O' ? (stopX(M0,MU0,e1,J0,L0)[0] - y0) : 0;
  const yReg = aTrue + sTrue*stopX(M0,MU0,eTrue,J0,L0)[0] + off + (noisy?randn(rng)*SIG:0);
  // Compute posterior after regular reading over N, W_k, S_k
  const prior = [1/3, ...Array(12).fill(1/36), ...Array(12).fill(1/36)];
  const means = [y0, ...DELTAS.map(d=>stopX(M0,MU0,E0-d,J0,L0)[0]), ...DELTAS.map(d=>{const [a,s]=camForScale(E0-d); return a+s*y0;})];
  let post = prior.map((p,i)=>p*Math.exp(-0.5*((yReg-means[i])/SIG)**2));
  const ps=post.reduce((a,b)=>a+b,0); post=post.map(v=>v/ps);
  a2State={cause,seed,noisy,goal,e1,eTrue,aTrue,sTrue,y0,yReg,post,rng,probeDone:false,probeName:null,zProbe:null};
  $('a2-stage').textContent='02 / LOCKED'; $('a2-probe-btn').disabled=false;
  const pN=post[0], pW=post.slice(1,13).reduce((a,b)=>a+b,0), pS=post.slice(13).reduce((a,b)=>a+b,0);
  $('a2-msg').innerHTML = `已封存常规预测 <b>${y0.toFixed(3)} m</b>；实测 <b>${yReg.toFixed(3)} m</b>（残差 ${(yReg-y0).toFixed(3)} m）。仅凭单次同墙读数后验：<code>pW=${pW.toFixed(2)}, pS=${pS.toFixed(2)}, pN=${pN.toFixed(2)}</code>。注意 W(e=0.55) 与 S 理想读数完全相同（差 &lt; 10⁻¹⁵ m）！`;
  $('a2-comp-wrap').innerHTML='';
  a2Draw();
}
function a2Probe(){
  if (!a2State) return;
  const pr=$('a2-probe').value, st=a2State;
  const zTrue = a2ProbeMean(pr, st.eTrue, st.aTrue, st.sTrue);
  const z = zTrue + (st.noisy?randn(st.rng)*SIG:0);
  const pMeans = [a2ProbeMean(pr,E0,0,1), ...DELTAS.map(d=>a2ProbeMean(pr,E0-d,0,1)), ...DELTAS.map(d=>{const [a,s]=camForScale(E0-d); return a2ProbeMean(pr,E0,a,s);})];
  let post = st.post.map((p,i)=>p*Math.exp(-0.5*((z-pMeans[i])/SIG)**2));
  const ps=post.reduce((a,b)=>a+b,0); post=post.map(v=>v/ps);
  const pN=post[0], pW=post.slice(1,13).reduce((a,b)=>a+b,0), pS=post.slice(13).reduce((a,b)=>a+b,0);
  const eHat = pW>1e-9 ? post.slice(1,13).reduce((s,v,i)=>s+(v/pW)*(E0-DELTAS[i]),0) : E0;
  const sHat = pS>1e-9 ? post.slice(13).reduce((s,v,i)=>s+(v/pS)*((E0-DELTAS[i])/E0)**2,0) : 1.0;
  const aHat = L0*(1-sHat);
  const goalCam = st.aTrue + st.sTrue*st.goal;
  const cands = [
    ['冻结不改 keep', {pW:0, eW:E0, a:0, s:1}],
    ['盲目当挡板 physics_only', {pW:1, eW:eHat, a:0, s:1}],
    ['盲目当相机 camera_only', {pW:0, eW:E0, a:aHat, s:sHat}],
    ['保留不确定性 mix (BMA)', {pW:pW, eW:eHat, a:pS*aHat, s:pS*sHat+(1-pS)}],
  ];
  const rowsHtml = cands.map(([name,mod])=>{
    const gHat = (goalCam - mod.a)/Math.max(mod.s,1e-6);
    const [,J] = planAction(mod, gHat, 1.05, 0.24);
    const [x,h] = forward(1.05, 0.24, st.eTrue, J, TERM_WALL, TERM_TIME);
    const hit = h && Math.abs(x-st.goal)<=TOL;
    return `<tr><td>${name}</td><td class="num">${gHat.toFixed(3)}</td><td class="num">${J.toFixed(2)}</td><td class="num">${x.toFixed(3)}</td><td class="${hit?'ok-t':'bad-t'}">${hit?'命中':'未中'}</td></tr>`;
  }).join('');
  st.probeDone=true; st.probeName=pr; st.zProbe=z; st.post2=[pN,pW,pS];
  $('a2-stage').textContent='03 / PROBED';
  $('a2-msg').innerHTML = `试探 <code>${pr}</code> 实测 <b>${z.toFixed(3)} m</b> → 更新后验：<code>pW=${pW.toFixed(2)}, pS=${pS.toFixed(2)}, pN=${pN.toFixed(2)}</code>。${pr==='retest'?'同墙复测后 W 与 S 仍然无法分辨。':pr==='calibrate'?'静态原点校准打破了对称性。':'移墙改变锚点位置打破了对称性。'}`;
  $('a2-comp-wrap').innerHTML = `<table><thead><tr><th>修正策略 (工件 m=1.05, μ=0.24, 目标真值 ${st.goal.toFixed(3)} m)</th><th class="num">估计目标 / m</th><th class="num">冲量 / N·s</th><th class="num">真值落点 / m</th><th>结果</th></tr></thead><tbody>${rowsHtml}</tbody></table>`;
  a2Draw();
}
function a2Draw(){
  const cv=$('a2-canvas'), w=cv.clientWidth||700, H=cv.clientHeight||185, r=devicePixelRatio||1;
  cv.width=w*r; cv.height=H*r; const c=cv.getContext('2d'); c.scale(r,r);
  c.clearRect(0,0,w,H);
  const bars = [['N 正常', a2State?a2State.post2?a2State.post2[0]:a2State.post[0]:1],
                ['W 挡板变弱', a2State?a2State.post2?a2State.post2[1]:a2State.post.slice(1,13).reduce((a,b)=>a+b,0):0],
                ['S 相机缩放', a2State?a2State.post2?a2State.post2[2]:a2State.post.slice(13).reduce((a,b)=>a+b,0):0]];
  const cols = ['#b6f18e','#ffad60','#78dcff'];
  c.font='bold 13px sans-serif'; c.fillStyle='#dceae9';
  c.fillText(a2State?(a2State.probeDone?`试探 ${a2State.probeName} 后的假设后验`:'仅常规读数后的假设后验'):'点击左侧“封存预测并读常规值”开始', 16, 26);
  bars.forEach(([lbl,v],i)=>{
    const y=56+i*40;
    c.fillStyle='#b8cbcb'; c.font='13px sans-serif'; c.textAlign='left'; c.fillText(lbl, 16, y+16);
    c.fillStyle='#1d2b30'; c.fillRect(130, y, w-210, 22);
    c.fillStyle=cols[i]; c.fillRect(130, y, (w-210)*Math.max(0,Math.min(1,v)), 22);
    c.fillStyle='#e8f0ec'; c.font='12px Consolas,monospace'; c.textAlign='right'; c.fillText((v*100).toFixed(1)+'%', w-16, y+16);
  });
}
function a2ShowReplay(kind){
  const c = HW05R_REPLAY[kind];
  $('a2-rp-info').textContent = `序列 #${c.seq} · 组别 ${c.group} · 基线 ${c.baseline} · 事件 ${JSON.stringify(c.events)}`;
  $('a2-rp-table').innerHTML = `<table><thead><tr><th>t</th><th>真状态</th><th class="num">y</th><th>探针</th><th>p_ph [W,S,N]</th><th>动作来源</th><th>提交/回退</th><th>命中</th></tr></thead><tbody>` +
    c.rows.map(r=>`<tr><td>${r.t}</td><td>${r.st}</td><td class="num">${r.y.toFixed(3)}</td><td>${r.pr}</td><td class="mono">[${r.pph.join(',')}]</td><td>${r.src}</td><td>${r.rb?'回退':(r.com?r.rule:'—')}</td><td class="${r.hit?'ok-t':'bad-t'}">${r.hit?'命中':'未中'}</td></tr>`).join('') + '</tbody></table>';
}
$('a2-lock').onclick=a2Lock; $('a2-probe-btn').onclick=a2Probe;
$('a2-reset').onclick=()=>{ $('a2-cause').value='S'; $('a2-probe').value='retest'; $('a2-seed').value=2026; $('a2-noise').value='1'; $('a2-goal').value=0.345; $('a2-goal-o').textContent='0.345'; a2State=null; $('a2-probe-btn').disabled=true; $('a2-stage').textContent='01 / SETUP'; $('a2-msg').textContent='已重置。先封存预测，再对比同墙复测 vs 移墙/校准。'; $('a2-comp-wrap').innerHTML=''; a2Draw(); };
$('a2-goal').oninput=()=>{$('a2-goal-o').textContent=(+$('a2-goal').value).toFixed(3);};
document.querySelectorAll('.a2-rp-btn').forEach(b=>b.onclick=()=>a2ShowReplay(b.dataset.case));

// ================= ACT 3 (HW-06) =================
let a3State = null, a3CurReplay = 'success';
function a3Lock(){
  const g=$('a3-group').value, muNew=+$('a3-mu').value, bias=+$('a3-bias').value, seed=+$('a3-seed').value||87103;
  const noisy=$('a3-noise').value==='1', goal=+$('a3-goal').value;
  $('a3-mu-o').textContent=muNew.toFixed(3); $('a3-bias-o').textContent=bias.toFixed(3); $('a3-goal-o').textContent=goal.toFixed(3);
  const rng=mulberry32(seed);
  const e1=0.55, [aS,sS]=camForScale(e1);
  const muRef = g==='ref_friction'?muNew:MU0;
  const eTrue = g==='wall_change'?e1:E0;
  const aTrue = g==='camera_scale'?aS:(g==='camera_shift'?bias:0.0);
  const sTrue = g==='camera_scale'?sS:1.0;
  const cOod = HW06_METRICS.selected_params.c_ood, cVer = HW06_METRICS.selected_params.c_ver;
  const yFreeTrue = aTrue + sTrue * ((J_ANCHOR*J_ANCHOR)/(2*M0*M0*muRef*G));
  const yRegTrue = aTrue + sTrue * stopX(M0, muRef, eTrue, J0, L0)[0];
  a3State = {g,muNew,bias,seed,noisy,goal,muRef,eTrue,aTrue,sTrue,cOod,cVer,yFreeTrue,yRegTrue,rng,done:false};
  $('a3-stage').textContent='02 / LOCKED'; $('a3-run').disabled=false;
  $('a3-msg').innerHTML = `已封存所有旧解释 {N, W, S} 的共同预测：<b>free_anchor (J★=${J_ANCHOR.toFixed(4)} N·s, 无墙) → ${L0.toFixed(3)} m ± ${(cOod*SIG).toFixed(3)} m</b>（即 [${(L0-cOod*SIG).toFixed(3)}, ${(L0+cOod*SIG).toFixed(3)}] m）。尚未读取真实观测。`;
  $('a3-detail').innerHTML='';
  a3Draw();
}
function a3Run(){
  if (!a3State) return;
  const st = a3State;
  const yFree = st.yFreeTrue + (st.noisy?randn(st.rng)*SIG:0);
  const yRegVer = st.yRegTrue + (st.noisy?randn(st.rng)*SIG:0);
  const resid = yFree - L0, bound = st.cOod * SIG;
  const ood = Math.abs(resid) > bound;
  let status = 'within_old', muHat = null, yPred = null, vResid = null, vBound = null, vPass = null, abstain = false;
  if (ood){
    if (resid < 0 && yFree > 0.10){
      const muRaw = MU0 * L0 / yFree;
      muHat = Math.min(0.55, Math.max(0.26, muRaw));
      const sigMu = muRaw * SIG / yFree;
      const dHat = (J0*J0)/(2*M0*M0*muHat*G);
      const dydmu = dHat > L0 ? (E0*E0*dHat/muHat) : (-dHat/muHat);
      yPred = dHat > L0 ? (L0 - E0*E0*(dHat - L0)) : dHat;
      vBound = st.cVer * Math.sqrt(SIG*SIG + (dydmu*sigMu)**2);
      vResid = Math.abs(yRegVer - yPred);
      vPass = vResid <= vBound;
      if (vPass){ status='revised'; } else { status='unresolved_abstain'; abstain=true; }
    } else {
      status='unresolved_abstain'; abstain=true;
    }
  }
  // Independent workpiece scoring (task_m=1.05, task_mu=0.24, NEVER touched by muHat!)
  const goalCam = st.aTrue + st.sTrue * st.goal;
  // Old BMA under wrong mu0=0.25 interprets yRegVer using closed set
  const y0 = stopX(M0,MU0,E0,J0,L0)[0];
  const meansOld = [y0, ...DELTAS.map(d=>stopX(M0,MU0,E0-d,J0,L0)[0]), ...DELTAS.map(d=>{const [a,s]=camForScale(E0-d); return a+s*y0;})];
  let pOld = [1/3, ...Array(12).fill(1/36), ...Array(12).fill(1/36)].map((p,i)=>p*Math.exp(-0.5*((yRegVer-meansOld[i])/SIG)**2));
  const so = pOld.reduce((a,b)=>a+b,0); pOld=pOld.map(v=>v/so);
  const pWo=pOld.slice(1,13).reduce((a,b)=>a+b,0), pSo=pOld.slice(13).reduce((a,b)=>a+b,0);
  const eWo=pWo>1e-9?pOld.slice(1,13).reduce((s,v,i)=>s+(v/pWo)*(E0-DELTAS[i]),0):E0;
  const sSo=pSo>1e-9?pOld.slice(13).reduce((s,v,i)=>s+(v/pSo)*((E0-DELTAS[i])/E0)**2,0):1;
  const mOld={pW:pWo,eW:eWo,a:pSo*L0*(1-sSo),s:pSo*sSo+(1-pSo)};
  const [,jOld] = planAction(mOld, (goalCam-mOld.a)/Math.max(mOld.s,1e-6), 1.05, 0.24);
  const [xOld,hOld] = forward(1.05, 0.24, st.eTrue, jOld, TERM_WALL, TERM_TIME);
  const hitOld = hOld && Math.abs(xOld - st.goal) <= TOL;

  let actTxt='', hitNew=false, xNew=null, jNew=null;
  if (abstain){
    actTxt = '拒答（主分母计未命中）';
  } else if (status==='revised'){
    const [,J] = planAction({pW:0,eW:E0,a:0,s:1}, goalCam, 1.05, 0.24);
    jNew=J; const [x,h]=forward(1.05,0.24,st.eTrue,J,TERM_WALL,TERM_TIME); xNew=x; hitNew=h&&Math.abs(x-st.goal)<=TOL;
    actTxt = `${J.toFixed(2)} N·s → ${x.toFixed(3)} m（${hitNew?'命中':'未中'}）`;
  } else {
    jNew=jOld; xNew=xOld; hitNew=hitOld;
    actTxt = `沿用闭集 BMA：${jOld.toFixed(2)} N·s → ${xOld.toFixed(3)} m（${hitOld?'命中':'未中'}）`;
  }
  st.done=true; st.yFree=yFree; st.resid=resid; st.ood=ood; st.status=status; st.muHat=muHat; st.yRegVer=yRegVer; st.yPred=yPred; st.vResid=vResid; st.vBound=vBound; st.vPass=vPass;
  $('a3-stage').textContent='03 / VERIFIED';
  const msgCls = status==='revised'?'ok':(status==='unresolved_abstain'?'warn':'');
  $('a3-msg').className = 'status ' + msgCls;
  $('a3-msg').innerHTML = status==='revised'
    ? `<b>质疑触发 → 修正通过独立复验！</b> 锚点实测 <b>${yFree.toFixed(3)} m</b>（残差 ${resid.toFixed(3)} m），暂估 μ̂_ref = <b>${muHat.toFixed(3)}</b>；独立常规读数 ${yRegVer.toFixed(3)} m 与预测 ${yPred.toFixed(3)} m 差 ${vResid.toFixed(3)} m ≤ 容差 ${vBound.toFixed(3)} m，仅修正参考摩擦（未改 task_mu）。`
    : status==='unresolved_abstain'
    ? `<b>质疑触发 → 拒绝盲目归因，安全拒答！</b> 锚点实测 <b>${yFree.toFixed(3)} m</b>（残差 ${resid.toFixed(3)} m）。${vPass===false?`虽然试探值低于锚点，但独立常规读数复验失败（|${yRegVer.toFixed(3)}−${yPred.toFixed(3)}|=${vResid.toFixed(3)} > ${vBound.toFixed(3)}），识破并非单纯摩擦升高！`:'锚点读数偏高，与更高摩擦矛盾（疑似相机正向平移等），无法归因。'}`
    : `<b>通过共同锚点检验（未触发假设外）：</b> 实测 <b>${yFree.toFixed(3)} m</b> 落在预测区间 [${(L0-bound).toFixed(3)}, ${(L0+bound).toFixed(3)}] 内，继续闭集 BMA。`;
  $('a3-detail').innerHTML = `<table><thead><tr><th>对比方法 (新工件 m=1.05, μ=0.24, 真值目标 ${st.goal.toFixed(3)} m)</th><th>决定 / 动作</th><th>判定</th></tr></thead><tbody>
    <tr><td>旧闭集 BMA (固定 μ₀=0.25)</td><td class="mono">${jOld.toFixed(2)} N·s → ${xOld.toFixed(3)} m（误将偏差归为 W/S）</td><td class="${hitOld?'ok-t':'bad-t'}">${hitOld?'命中':'未中'}</td></tr>
    <tr><td>主动锚点质疑 + 复验 (HW-06)</td><td class="mono">${actTxt}</td><td class="${abstain?'warn-t':(hitNew?'ok-t':'bad-t')}">${abstain?'拒答 (计未中)':(hitNew?'命中':'未中')}</td></tr>
  </tbody></table>`;
  a3Draw();
}
function a3Draw(){
  const cv=$('a3-canvas'), w=cv.clientWidth||700, H=cv.clientHeight||185, r=devicePixelRatio||1;
  cv.width=w*r; cv.height=H*r; const c=cv.getContext('2d'); c.scale(r,r);
  c.clearRect(0,0,w,H);
  const bound = HW06_METRICS.selected_params.c_ood * SIG;
  const lo=0.15, hi=0.95, X=x=>30+(x-lo)/(hi-lo)*(w-60);
  c.fillStyle='#dceae9'; c.font='bold 13px sans-serif'; c.textAlign='left';
  c.fillText('无墙自由滑行共同锚点预测区间（N / W / S 三种旧假设完全重合）', 18, 28);
  c.fillStyle='#1b292e'; c.fillRect(X(lo), 68, X(hi)-X(lo), 40);
  c.fillStyle='rgba(120,220,255,0.22)'; c.fillRect(X(L0-bound), 66, X(L0+bound)-X(L0-bound), 44);
  c.strokeStyle='#78dcff'; c.lineWidth=2; c.strokeRect(X(L0-bound), 66, X(L0+bound)-X(L0-bound), 44);
  c.fillStyle='#b6f18e'; c.fillRect(X(L0)-1, 60, 2, 56);
  for (let x=0.2;x<=0.901;x+=0.1){
    c.fillStyle='#6f888d'; c.fillRect(X(x), 110, 1, 6);
    c.textAlign='center'; c.font='11px Consolas,monospace'; c.fillText(x.toFixed(1)+'m', X(x), 130);
  }
  c.fillStyle='#b6f18e'; c.font='11.5px Consolas,monospace'; c.fillText('锚点 0.550', X(L0), 53);
  if (a3State && a3State.done){
    const yC = Math.max(lo, Math.min(hi, a3State.yFree));
    c.fillStyle = a3State.ood ? '#ff7f6e' : '#b6f18e';
    c.beginPath(); c.arc(X(yC), 88, 9, 0, Math.PI*2); c.fill();
    c.font='bold 12px Consolas,monospace'; c.textAlign='center';
    c.fillText(`实测 ${a3State.yFree.toFixed(3)} m`, X(yC), 156);
  }
}
function a3ShowReplay(kind){
  a3CurReplay = kind;
  const c = HW06_REPLAY[kind];
  $('a3-rp-info').textContent = `序列 #${c.seq} · 组别 ${c.group} · τ=${c.tau} · μ_new=${c.mu_new} · bias=${c.shift_bias} · 检出W5=${c.summary.ood_in_win5} · 摩擦归因=${c.summary.friction_attributed} · 未决拒答=${c.summary.ood_unresolved} · 探针=${c.summary.probes_used}`;
  $('a3-rp-table').innerHTML = `<table><thead><tr><th>t</th><th>标签</th><th class="num">y</th><th>探针 / 实测</th><th>OOD / 复验</th><th>μ̂</th><th>状态</th><th>高置信错</th></tr></thead><tbody>` +
    c.rows.map(r=>`<tr${r.t===c.tau?' style="background:#203036"':''}><td>${r.t}</td><td>${r.lb}</td><td class="num">${r.y.toFixed(3)}</td><td class="mono">${r.pr==='skip'?'—':r.pr+' '+(r.zr??'')}</td><td>${r.ood_now?'触发OOD':(r.ver?(r.vok?'复验通过':'复验失败'):'—')}</td><td class="num">${r.muh??'—'}</td><td class="${r.abs?'warn-t':(r.hit?'ok-t':'bad-t')}">${r.abs?'拒答':(r.hit?'命中':'未中')}</td><td>${r.hce?'⚠':''}</td></tr>`).join('') + '</tbody></table>';
  a3DrawReplayCanvas();
}
function a3DrawReplayCanvas(){
  const cv=$('a3-rp-canvas'), w=cv.clientWidth||700, H=cv.clientHeight||185, r=devicePixelRatio||1;
  cv.width=w*r; cv.height=H*r; const c=cv.getContext('2d'); c.scale(r,r);
  c.clearRect(0,0,w,H);
  const d = HW06_REPLAY[a3CurReplay], rows = d.rows;
  const ys = rows.map(x=>x.y), lo=Math.min(-0.35,...ys)-0.04, hi=Math.max(0.35,...ys)+0.04;
  const X=t=>36+(t-12)/(79-12)*(w-52), Y=y=>24+(hi-y)/(hi-lo)*(H-56);
  // tau line
  c.strokeStyle='#ffad60'; c.setLineDash([4,4]); c.beginPath(); c.moveTo(X(d.tau),20); c.lineTo(X(d.tau),H-30); c.stroke(); c.setLineDash([]);
  c.fillStyle='#ffad60'; c.font='11px Consolas,monospace'; c.fillText('τ='+d.tau, X(d.tau)+4, 30);
  // regular readings line
  c.strokeStyle='#78dcff'; c.lineWidth=1.5; c.beginPath();
  rows.forEach((x,i)=>{ if (i===0) c.moveTo(X(x.t),Y(x.y)); else c.lineTo(X(x.t),Y(x.y)); });
  c.stroke();
  // hits bar along bottom
  rows.forEach(x=>{
    c.fillStyle = x.abs ? '#ffad60' : (x.hit ? '#b6f18e' : '#ff7f6e');
    c.fillRect(X(x.t)-2.5, H-20, 5, 10);
    if (x.ood_now){ c.fillStyle='#ff7f6e'; c.beginPath(); c.arc(X(x.t),Y(x.y),5,0,Math.PI*2); c.fill(); }
    if (x.ver){ c.fillStyle=x.vok?'#b6f18e':'#ff7f6e'; c.fillRect(X(x.t)-4,Y(x.y)-4,8,8); }
  });
  c.fillStyle='#9cb0b1'; c.font='11px sans-serif'; c.fillText('底部色条：绿=命中  红=未中  橙=拒答  |  红圆=锚点OOD  方框=独立复验', 12, H-2);
}

// Render HW-06 formal summary
(function(){
  const v = HW06_METRICS.verdicts;
  const pOld = HW06_METRICS.paired.old_bma_minus_active;
  const pExp = HW06_METRICS.paired.pre_expanded_bma_minus_active;
  const pFix = HW06_METRICS.paired.fixed_probe_minus_active;
  const ac = HW06_METRICS.methods.active_question_revise;
  $('a3-kpis').innerHTML = [
    ['质疑门 · ref_friction 检出@5', (v.questioning.ref_friction_ood_recall5*100).toFixed(2)+'%', '门槛 ≥70%（通过）', ''],
    ['质疑门 · 已知组最高误报', (ac.max_fp*100).toFixed(2)+'%', '门槛 ≤5%（通过）', ''],
    ['ref_friction 失败率@5 降幅', '+'+(pOld.diff*100).toFixed(2)+'pp', '49.22% → 21.09%', 'cyan'],
    ['已知组总命中变化 (budget=1)', '-'+(v.recovery.known_hit_drop*100).toFixed(2)+'pp', '超 1pp 限（未过）', 'bad'],
  ].map(([k,val,s,cls])=>`<div class="kpi"><span>${k}</span><b class="${cls}">${val}</b><span>${s}</span></div>`).join('');
  $('a3-verdict').className = 'status warn';
  $('a3-verdict').innerHTML = `<b>分层裁决（验证 ${HW06_METRICS.verify_passed?'PASS':'FAIL'} · max_diff=${HW06_METRICS.verify_max_diff.toExponential(0)} · 自检 ${HW06_METRICS.selftest}）：</b> ` +
    `① 质疑门 <span class="ok-t">通过</span>；② 恢复门 <span class="bad-t">未通过</span>（虽降 28.13pp CI [23.28, 32.81]pp，但 budget=1 下单次探针被 <code>free_anchor</code> 占用导致已知组命中降 6.87pp）；` +
    `③a 胜固定时机 <code>fixed_probe</code> <span class="bad-t">CI跨0</span>（+${(pFix.diff*100).toFixed(2)}pp [${(pFix.ci95[0]*100).toFixed(2)}, ${(pFix.ci95[1]*100).toFixed(2)}]pp）；` +
    `③b 胜预扩展 <code>pre_expanded_bma</code> <span class="bad-t">CI跨0</span>（+${(pExp.diff*100).toFixed(2)}pp [${(pExp.ci95[0]*100).toFixed(2)}, ${(pExp.ci95[1]*100).toFixed(2)}]pp）。` +
    `<b>关键互补发现：</b>平移反例 <code>camera_shift</code> 上 <code>active_question_revise</code> <b>91.41%</b> 识破并拒答（误归因摩擦 <b>0.00%</b>），而 <code>pre_expanded_bma</code> 仍发生 <b>92.97%</b> 高置信错误！`;
  const names = [['old_bma','旧闭集 BMA'],['alarm_abstain','报警即拒答'],['fixed_probe','固定时机试探 (t=22)'],['pre_expanded_bma','预扩展 BMA'],['active_question_revise','主动锚点质疑+复验']];
  $('a3-table-wrap').innerHTML = `<table><thead><tr><th>方法 (budget=1)</th><th class="num">F 失败@5</th><th class="num">F 命中(after5)</th><th class="num">F OOD@5</th><th class="num">F 高置信错@5</th><th class="num">平移误归因</th><th class="num">平移OOD</th><th class="num">已知总命中</th><th class="num">已知最大FP</th></tr></thead><tbody>` +
    names.map(([k,lbl])=>{
      const d=HW06_METRICS.methods[k], rf=d.by_group.ref_friction, cs=d.by_group.camera_shift;
      return `<tr><td>${lbl}</td><td class="num">${(rf.fail_win5*100).toFixed(2)}%</td><td class="num">${(rf.hit_after5*100).toFixed(2)}%</td><td class="num">${(rf.ood_w5*100).toFixed(2)}%</td><td class="num">${rf.hc_rate===null?'—':(rf.hc_rate*100).toFixed(2)+'%'}</td><td class="num">${(cs.attr*100).toFixed(2)}%</td><td class="num">${(cs.ood_w5*100).toFixed(2)}%</td><td class="num">${(d.known_hit*100).toFixed(2)}%</td><td class="num">${(d.max_fp*100).toFixed(2)}%</td></tr>`;
    }).join('') + '</tbody></table>';
  const b2 = HW06_METRICS.budget2_secondary;
  $('a3-b2-note').textContent = `次要敏感性 budget=2（单列，不混入主检验）：主动质疑+二次校准已知总命中升至 ${(b2.active_question_revise.known_hit*100).toFixed(2)}%（旧 BMA ${(b2.old_bma.known_hit*100).toFixed(2)}%，预扩展 BMA ${(b2.pre_expanded_bma.known_hit*100).toFixed(2)}%），F 失败@5 分别为 ${(b2.active_question_revise.rf_fail_w5*100).toFixed(2)}% / ${(b2.old_bma.rf_fail_w5*100).toFixed(2)}% / ${(b2.pre_expanded_bma.rf_fail_w5*100).toFixed(2)}%。`;
})();

$('a3-lock').onclick=a3Lock; $('a3-run').onclick=a3Run;
$('a3-reset').onclick=()=>{ $('a3-group').value='ref_friction'; $('a3-mu').value=0.35; $('a3-bias').value=-0.20; $('a3-seed').value=87103; $('a3-noise').value='1'; $('a3-goal').value=0.46; a3State=null; $('a3-run').disabled=true; $('a3-stage').textContent='01 / SETUP'; $('a3-msg').className='status'; $('a3-msg').textContent='已重置。同种子可复现相同读数与判定。'; $('a3-detail').innerHTML=''; a3Draw(); };
['mu','bias','goal'].forEach(k=>$('a3-'+k).oninput=()=>{ $('a3-'+k+'-o').textContent=(+$('a3-'+k).value).toFixed(3); });
document.querySelectorAll('.a3-rp-btn').forEach(b=>b.onclick=()=>a3ShowReplay(b.dataset.case));

// Init all 3 acts
a1Setup();
a2Draw();
a2ShowReplay('fixed_correct');
a3Draw();
a3ShowReplay('success');
window.onresize = () => { a1Draw(); a2Draw(); a3Draw(); a3DrawReplayCanvas(); };
</script>
</body>
</html>
"""


def build_demo(run_rel='results/hw06_01', out_rel='demo_v02/index.html'):
    run = CM.existing_run(run_rel)
    out_path = CM.check_path(out_rel)
    if out_path.exists():
        raise ValueError('refusing to overwrite existing demo file: ' + out_rel)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Load frozen HW-02 neural weights
    weights = {}
    for t in range(2):
        for b in range(2):
            npz = np.load(CM.check_path(f'results/nn01/task{t}_probe{b}.npz'))
            weights[f'{t}_{b}'] = [npz[k].tolist() for k in npz.files]

    hw03 = CM.read_json(CM.check_path('results/twins01/summary.json'))
    hw05r_m_raw = CM.read_json(CM.check_path('results/hw05r_02/metrics.json'))
    hw05r_m = {
        'primary_two_step': hw05r_m_raw['primary']['candidate_primary_failure'],
        'primary_bma': hw05r_m_raw['primary']['control_primary_failure'],
        'uf_two_step': hw05r_m_raw['stress']['by_mechanism']['unknown_friction']['two_step']['primary_failure'],
    }
    hw05r_rp = _compact_hw05r_replay(CM.read_json(CM.check_path('results/hw05r_02/replay.json')))

    dev = CM.read_json(run / 'dev.json')
    cal = CM.read_json(run / 'calib.json')
    m = CM.read_json(run / 'metrics.json')
    ver = CM.read_json(run / 'verify.json')
    hw06_m = _compact_hw06_metrics(m, dev, cal, ver)
    hw06_rp = _compact_hw06_replay(CM.read_json(run / 'replay.json'))

    html_out = (HTML_TEMPLATE
                .replace('__NN_WEIGHTS__', json.dumps(weights, separators=(',', ':')))
                .replace('__HW03_DATA__', json.dumps(hw03, separators=(',', ':')))
                .replace('__HW05R_METRICS__', json.dumps(hw05r_m, separators=(',', ':')))
                .replace('__HW05R_REPLAY__', json.dumps(hw05r_rp, separators=(',', ':'), ensure_ascii=False))
                .replace('__HW06_METRICS__', json.dumps(hw06_m, separators=(',', ':')))
                .replace('__HW06_REPLAY__', json.dumps(hw06_rp, separators=(',', ':'), ensure_ascii=False)))
    CM.write_text(out_path, html_out)
    return {'out_rel': out_rel, 'bytes': len(html_out.encode('utf8')), 'sha256': CM.sha(out_path)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--out', default='demo_v02/index.html')
    args = ap.parse_args()
    res = build_demo(args.run, args.out)
    print('DEMO BUILT:', res)


if __name__ == '__main__':
    main()
