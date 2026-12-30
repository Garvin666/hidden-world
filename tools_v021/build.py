"""Build demo_v021/index.html (single-file offline three-act lab, v0.2.1).

Reads read-only (derived evidence only; never reads the 135 MB actions.jsonl):
  - results/nn01/task{0,1}_probe{0,1}.npz (frozen HW-02 neural weights for Act 1)
  - results/twins01/summary.json (HW-03 verified stats)
  - results/hw05r_02/metrics.json & replay.json (HW-05R stats & replay excerpts)
  - results/hw06_01/metrics.json, dev.json, calib.json, verify.json (HW-06 summary)
  - results/v021_01/audit.json (dual-caliber audit: groups, cases, case checks)

Writes ONLY the requested output file with exclusive mode ('x').
Usage (from the project root):
  python -B -X utf8 tools_v021/build.py --out demo_v021/index.html
"""
import argparse
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from hw06 import common as CM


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
<title>HIDDEN WORLD · 隐界 v0.2.1｜三幕离线实验台</title>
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
.subtab{border:1px solid var(--line);background:var(--card);color:var(--text);padding:9px 14px;border-radius:10px;cursor:pointer;font-size:13px;font-weight:600}
.subtab:hover{border-color:var(--cyan)}
.subtab.active{background:var(--cyan);color:#08222b;border-color:var(--cyan)}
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
  <div class="brand"><em>◒</em> LATENT &nbsp;·&nbsp; HIDDEN WORLD <em>v0.2.1</em></div>
  <div class="badges">
    <span class="badge nn">● 实时神经预测 (仅第一幕 · HW-02 冻结权重)</span>
    <span class="badge sim">● 机制演示 · 实时解析仿真/贝叶斯推断</span>
    <span class="badge rep">● 正式记录回放 · 只读 HW-06 日志</span>
    <span class="badge lim">▲ 一维合成仿真 · 非实物实测</span>
  </div>
</header>

<h1>当世界模型不能确信自己，它该如何<em>质疑与求证</em>？</h1>
<p class="lead">
  A World Model That Knows When to Question Itself · v0.2.1 三幕离线实验台。第三幕把「机制演示」与「正式记录回放」明确分开：
  机制演示用同一初始条件下的无噪声配对反证（F 摩擦变化 vs B 相机平移）展示共同预测、独立复验与暂停行动；正式结论只来自冻结日志。
  所有动作预测均在揭示真值前封存，所有数字可回溯到证据文件与分母，保留全部负结果与未达标项。
</p>

<nav class="tabs" role="tablist">
  <button class="tab active" data-act="1">第一幕 · 隐藏参数与信息上界<small>HW-02/03 · 实时神经预测</small></button>
  <button class="tab" data-act="2">第二幕 · 物理变化 vs 相机漂移<small>HW-05/05R · 解析仿真与盲测回放</small></button>
  <button class="tab" data-act="3">第三幕 · 共同预测与独立复验<small>HW-06 · 机制演示与冻结日志分离</small></button>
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
        <button class="cta" id="a2-probe-btn" disabled>2) 执行试探并比较修正（每次封存仅 1 次）</button>
        <button id="a2-reset">重置</button>
      </div>
      <p style="font-size:12px;color:var(--muted);margin:10px 0 0">
        每次封存只允许 1 次试探。改变原因、试探类别、种子、噪声或目标会立即作废旧封存并重新开始，不能把多次试探合并为一次。
      </p>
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
  <div class="subtabs" role="tablist" style="display:flex;gap:10px;flex-wrap:wrap;margin-bottom:14px">
    <button class="subtab active" data-sub="demo" id="a3-sub-demo">① 机制演示 · 共同预测 → 独立复验 → 评分</button>
    <button class="subtab" data-sub="replay" id="a3-sub-replay">② 正式记录回放 · 冻结 HW-06 日志（含 #190 / #640）</button>
  </div>

  <div id="a3-panel-demo">
    <div class="grid">
      <aside class="panel">
        <h2>设定隐藏场景 <span class="badge sim">机制演示</span></h2>
        <div class="btn-row" style="margin-bottom:4px">
          <button id="a3-preset-f" class="cta">配对 F：摩擦 μ=0.35</button>
          <button id="a3-preset-b">配对 B：相机平移</button>
          <button id="a3-preset-c">自定义</button>
        </div>
        <p style="font-size:12px;color:var(--muted);margin:4px 0 8px" id="a3-preset-info"></p>
        <label for="a3-group">隐藏场景</label>
        <select id="a3-group">
          <option value="ref_friction">参考摩擦变化 F（μ_ref: 0.25 → μ_new）</option>
          <option value="camera_shift">相机平移反例 B（a = bias, s = 1）</option>
          <option value="wall_change">挡板变弱 W（e₁ = 0.55，已知假设内）</option>
          <option value="camera_scale">相机缩放 S（绕 L₀，已知假设内）</option>
          <option value="normal">正常 N（μ_ref = 0.25）</option>
        </select>
        <div id="a3-mu-wrap">
          <label>新参考摩擦 μ_new <output id="a3-mu-o">0.350</output></label>
          <input type="range" id="a3-mu" min="0.30" max="0.40" step="0.005" value="0.35">
        </div>
        <div id="a3-bias-wrap" style="display:none">
          <label>相机平移 bias / m <output id="a3-bias-o">-0.157143（精确值）</output></label>
          <input type="range" id="a3-bias" min="-0.30" max="0.30" step="0.01" value="-0.16">
        </div>
        <label for="a3-seed">确定性噪声种子</label>
        <input type="number" id="a3-seed" value="1" min="1" max="999999">
        <label for="a3-noise">传感噪声（σ=0.045 m）</label>
        <select id="a3-noise"><option value="0">关闭（配对预设为无噪声）</option><option value="1">开启（同种子可复现）</option></select>
        <label>独立工件目标 / m <output id="a3-goal-o">0.460</output></label>
        <input type="range" id="a3-goal" min="0.25" max="0.76" step="0.005" value="0.46">
        <div class="btn-row"><button class="cta" id="a3-seal">1) 封存共同预测 0.550 ± 0.099 m</button></div>
        <div class="btn-row">
          <button class="cta" id="a3-reveal" disabled>2) 揭示同一自由观测（唯一探针 1/1）</button>
          <button id="a3-next" disabled>3) 读取下一次常规碰撞</button>
        </div>
        <div class="btn-row"><button id="a3-reset">重置</button></div>
        <p style="font-size:12px;color:var(--muted);margin:10px 0 0">
          封存后修改场景/参数/噪声/种子/目标即作废并禁用执行，旧分数清空；重新封存才开启下一轮。每轮只允许 1 次探针。
          J★ = m₀√(2μ₀gL₀) ≈ 1.6425 N·s。推断只读取公开观测；独立工件评分的 task_mu=0.24 不被修正。
        </p>
      </aside>
      <div class="panel grad">
        <h2>共同预测 · 独立复验 · 暂停或修正 <span class="mono" id="a3-stage">01 / SETUP</span></h2>
        <canvas id="a3-canvas" class="short"></canvas>
        <div class="status" id="a3-msg"></div>
        <div id="a3-detail"></div>
        <div id="a3-truth"></div>
      </div>
    </div>
  </div>

  <div id="a3-panel-replay" style="display:none">
    <div class="panel">
      <h2>HW-06 冻结单次盲测结果（768 序列 · budget=1） <span class="badge rep">results/v021_01/audit.json + results/hw06_01/</span></h2>
      <div class="kpis" id="a3-kpis"></div>
      <div class="status" id="a3-verdict"></div>
      <p class="mono" id="a3-audit-line" style="font-size:12px;color:var(--muted)"></p>
      <div class="scroll-x" id="a3-table-wrap"></div>
      <p style="font-size:12px;color:var(--muted);margin:6px 0 0" id="a3-b2-note"></p>

      <h3>正式日志案例回放（#512 #515 #519 #640 / 误写 #143 / 失去区分 #190） <span class="badge rep">逐行来自 actions.jsonl · 由 audit.json 导出</span></h3>
      <div class="btn-row" style="margin-bottom:8px">
        <button class="a3-rp-btn" data-case="512">成功 #512</button>
        <button class="a3-rp-btn" data-case="515">失败 #515</button>
        <button class="a3-rp-btn" data-case="519">边界 #519</button>
        <button class="a3-rp-btn" data-case="640">反例 #640</button>
        <button class="a3-rp-btn" data-case="143">误写 #143</button>
        <button class="a3-rp-btn" data-case="190">失去区分 #190</button>
      </div>
      <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-bottom:6px">
        <span style="font-size:12px;color:var(--muted)">展示方法：</span>
        <select id="a3-rp-method" style="max-width:300px">
          <option value="active_question_revise">active_question_revise（候选）</option>
          <option value="old_bma">old_bma（旧闭集 BMA）</option>
        </select>
      </div>
      <div id="a3-rp-info" class="mono" style="font-size:12px;color:var(--muted);margin-bottom:6px"></div>
      <canvas id="a3-rp-canvas" class="short"></canvas>
      <div class="mini-table" id="a3-rp-table"></div>
    </div>
  </div>
</section>

<footer>
  数据与代码隔离说明：本页面完全离线运行，无联网请求、无外部字体或 CDN、无宿主绝对路径。第一幕仅使用已冻结的 HW-02 NumPy 权重 (<code>results/nn01/</code>)；第二、三幕为纯前端解析仿真与贝叶斯推断，未接入神经网络，不挂神经预测标签。第三幕「机制演示」只展示共同预测、独立复验与简化评分，不冒充完整线上策略；所有正式结论只来自冻结日志回放（由 <code>results/v021_01/audit.json</code> 导出，双口径并列）。所有实验均为一维合成动力学，未开展真实桌面器材实测。
</footer>
</main>

<script>
const NN_WEIGHTS = __NN_WEIGHTS__;
const HW03_DATA = __HW03_DATA__;
const HW05R_METRICS = __HW05R_METRICS__;
const HW05R_REPLAY = __HW05R_REPLAY__;
const HW06_METRICS = __HW06_METRICS__;
const AUDIT_DATA = __AUDIT_DATA__;

const G = 9.81, M0 = 1.0, MU0 = 0.25, E0 = 0.65, L0 = 0.55, J0 = 3.3, SIG = 0.045;
const TERM_WALL = 0.90, TERM_TIME = 1.40, TOL = 0.085;
const TASK_M = 1.05, TASK_MU = 0.24;
const C_OOD = 2.2, C_VER = 2.5;
const J_ANCHOR = M0 * Math.sqrt(2 * MU0 * G * L0);
const PAIR_B_BIAS = L0 * (MU0 / 0.35 - 1);   // exact: 0.55*(0.25/0.35-1), never rounded by the 0.01 m slider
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
let a2State = null, a2RoundId = 0, a2Busy = false;
function a2ProbeMean(pr, eTrue, aTrue, sTrue){
  if (pr==='calibrate') return aTrue;
  const wall = pr==='move_low' ? 0.20 : L0;
  return aTrue + sTrue * stopX(M0, MU0, eTrue, J0, wall)[0];
}
function a2Invalidate(reason){
  const had = !!a2State;
  a2State = null; a2Busy = false;
  $('a2-probe-btn').disabled = true;
  if (had){
    $('a2-stage').textContent = '01 / SETUP · 旧封存作废';
    $('a2-msg').innerHTML = `<b>旧封存已作废。</b>${reason} 必须重新点击「1) 封存预测并读常规值」开始新对照；同一轮只允许 1 次试探，多次试探不能合并为一次。`;
  }
  $('a2-comp-wrap').innerHTML='';
  a2Draw();
}
function a2Lock(){
  const cause=$('a2-cause').value, seed=+$('a2-seed').value||2026, noisy=$('a2-noise').value==='1';
  const goal=+$('a2-goal').value; $('a2-goal-o').textContent=goal.toFixed(3);
  const round=++a2RoundId;
  const rng=mulberry32(seed);
  const e1=0.55, [aS,sS]=camForScale(e1);
  const eTrue = cause==='W'?e1:E0;
  const aTrue = cause==='S'?aS:0.0, sTrue = cause==='S'?sS:1.0;
  const y0 = stopX(M0,MU0,E0,J0,L0)[0];
  const off = cause==='O' ? (stopX(M0,MU0,e1,J0,L0)[0] - y0) : 0;
  const yReg = aTrue + sTrue*stopX(M0,MU0,eTrue,J0,L0)[0] + off + (noisy?randn(rng)*SIG:0);
  const prior = [1/3, ...Array(12).fill(1/36), ...Array(12).fill(1/36)];
  const means = [y0, ...DELTAS.map(d=>stopX(M0,MU0,E0-d,J0,L0)[0]), ...DELTAS.map(d=>{const [a,s]=camForScale(E0-d); return a+s*y0;})];
  let post = prior.map((p,i)=>p*Math.exp(-0.5*((yReg-means[i])/SIG)**2));
  const ps=post.reduce((a,b)=>a+b,0); post=post.map(v=>v/ps);
  a2State={round,cause,seed,noisy,goal,e1,eTrue,aTrue,sTrue,y0,yReg,post,rng,probeDone:false,probeName:null,zProbe:null};
  $('a2-stage').textContent='02 / SEALED (round '+round+')'; $('a2-probe-btn').disabled=false;
  const pN=post[0], pW=post.slice(1,13).reduce((a,b)=>a+b,0), pS=post.slice(13).reduce((a,b)=>a+b,0);
  $('a2-msg').innerHTML = `第 ${round} 轮封存：常规预测 <b>${y0.toFixed(3)} m</b>；实测 <b>${yReg.toFixed(3)} m</b>（残差 ${(yReg-y0).toFixed(3)} m）。仅凭单次同墙读数后验：<code>pW=${pW.toFixed(2)}, pS=${pS.toFixed(2)}, pN=${pN.toFixed(2)}</code>。理想无噪声时 W(e=0.55) 与 S 读数完全相同（差 &lt; 10⁻¹⁵ m）。本轮只剩 1 次试探。`;
  $('a2-comp-wrap').innerHTML='';
  a2Draw();
}
function a2Probe(){
  if (!a2State || a2State.probeDone || a2Busy) return;
  a2Busy = true;
  const st = a2State;
  st.probeDone = true;               // synchronous guard: a second click can never spend another probe
  $('a2-probe-btn').disabled = true;
  const pr=$('a2-probe').value;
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
  st.probeName=pr; st.zProbe=z; st.post2=[pN,pW,pS];
  $('a2-stage').textContent='03 / PROBED · 预算 0/1';
  $('a2-msg').innerHTML = `第 ${st.round} 轮试探 <code>${pr}</code> 实测 <b>${z.toFixed(3)} m</b> → 更新后验：<code>pW=${pW.toFixed(2)}, pS=${pS.toFixed(2)}, pN=${pN.toFixed(2)}</code>。${pr==='retest'?'同墙复测后 W 与 S 仍然无法分辨。':pr==='calibrate'?'静态原点校准打破了对称性。':'移墙改变锚点位置打破了对称性。'} 本轮探针已耗尽；换试探类别或参数必须重新封存。`;
  $('a2-comp-wrap').innerHTML = `<table><thead><tr><th>修正策略 (工件 m=1.05, μ=0.24, 目标真值 ${st.goal.toFixed(3)} m)</th><th class="num">估计目标 / m</th><th class="num">冲量 / N·s</th><th class="num">真值落点 / m</th><th>结果</th></tr></thead><tbody>${rowsHtml}</tbody></table>`;
  a2Busy=false;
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
  c.fillText(a2State?(a2State.probeDone?`试探 ${a2State.probeName} 后的假设后验（已耗尽本轮预算）`:'仅常规读数后的假设后验（本轮剩 1 次试探）'):'点击左侧“封存预测并读常规值”开始', 16, 26);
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
$('a2-lock').onclick=a2Lock;
$('a2-probe-btn').onclick=a2Probe;
$('a2-cause').addEventListener('change', ()=>a2Invalidate('（隐藏原因改变）'));
$('a2-probe').addEventListener('change', ()=>a2Invalidate('（试探类别改变）'));
$('a2-seed').addEventListener('input', ()=>a2Invalidate('（噪声种子改变）'));
$('a2-noise').addEventListener('change', ()=>a2Invalidate('（噪声开关改变）'));
$('a2-goal').addEventListener('input', ()=>{ $('a2-goal-o').textContent=(+$('a2-goal').value).toFixed(3); a2Invalidate('（工件目标改变）'); });
$('a2-reset').onclick=()=>{ $('a2-cause').value='S'; $('a2-probe').value='retest'; $('a2-seed').value=2026; $('a2-noise').value='1'; $('a2-goal').value=0.345; $('a2-goal-o').textContent='0.345'; a2State=null; a2Busy=false; $('a2-probe-btn').disabled=true; $('a2-stage').textContent='01 / SETUP'; $('a2-msg').className='status'; $('a2-msg').textContent='已重置。先封存预测，再执行本轮唯一一次试探；换试探类别须重新封存。'; $('a2-comp-wrap').innerHTML=''; a2Draw(); };
document.querySelectorAll('.a2-rp-btn').forEach(b=>b.onclick=()=>a2ShowReplay(b.dataset.case));

// ================= ACT 3 (HW-06) =================
// Sub-tabs: mechanism demo vs formal record replay must never be mixed.
document.querySelectorAll('.subtab').forEach(btn=>{
  btn.onclick=()=>{
    document.querySelectorAll('.subtab').forEach(b=>b.classList.remove('active'));
    btn.classList.add('active');
    const sub=btn.dataset.sub;
    $('a3-panel-demo').style.display = (sub==='demo') ? '' : 'none';
    $('a3-panel-replay').style.display = (sub==='replay') ? '' : 'none';
    if (sub==='demo') a3Draw(); else { a3DrawReplay(); a3DrawReplayCanvas(); }
  };
});

// ---- Environment (hidden world): generates public observations only ----
function freeStop(m, mu, J){ return (J*J)/(2*m*m*mu*G); }
function createA3World(p){
  let muRef=MU0, eTrue=E0, aTrue=0, sTrue=1;
  if (p.group==='ref_friction') muRef=p.muNew;
  if (p.group==='wall_change') eTrue=0.55;
  if (p.group==='camera_scale'){ const [a,s]=camForScale(0.55); aTrue=a; sTrue=s; }
  if (p.group==='camera_shift'){ aTrue=p.bias; sTrue=1; }
  const rng=mulberry32(p.seed>>>0 || 1);
  const noisy=y=> p.noise ? (y + randn(rng)*SIG) : y;
  return {
    observeFree(){ return noisy(aTrue + sTrue*freeStop(M0, muRef, J_ANCHOR)); },
    observeRegular(){ return noisy(aTrue + sTrue*stopX(M0, muRef, eTrue, J0, L0)[0]); },
    truth(){ return {group:p.group, mu_ref:muRef, e:eTrue, a:aTrue, s:sTrue, seed:p.seed, noise:p.noise, goal:p.goal}; }
  };
}

// ---- Inference (public observations only; task_mu never appears here) ----
function inferAnchor(yFree){
  const resid=yFree-L0, bound=C_OOD*SIG;
  if (Math.abs(resid)<=bound) return {kind:'within', yFree, resid, bound};
  if (resid<0 && yFree>0.10){
    const muRaw=MU0*L0/yFree;
    const muHat=Math.min(0.55, Math.max(0.26, muRaw));
    const sigMu=muRaw*SIG/yFree;
    const dHat=freeStop(M0, muHat, J0);
    const yPred=dHat>L0 ? (L0 - E0*E0*(dHat-L0)) : dHat;
    const dydmu=dHat>L0 ? (E0*E0*dHat/muHat) : (-dHat/muHat);
    const vBound=C_VER*Math.sqrt(SIG*SIG + (dydmu*sigMu)**2);
    return {kind:'ood_low', yFree, resid, bound, muHat, sigMu, yPred, vBound};
  }
  return {kind:'ood_high', yFree, resid, bound};
}
function decideAfterRegular(anchor, yReg){
  if (anchor.kind==='within') return {status:'within_old'};
  if (anchor.kind==='ood_high') return {status:'unresolved_abstain', reason:'positive_shift'};
  const vResid=Math.abs(yReg-anchor.yPred);
  if (vResid<=anchor.vBound) return {status:'revised', verifyResid:vResid, verifyBound:anchor.vBound};
  return {status:'unresolved_abstain', reason:'verify_failed', verifyResid:vResid, verifyBound:anchor.vBound};
}

// ---- Independent artifact scoring (task_mu fixed at 0.24; never touched by mu_ref) ----
function planForClosedSet(yReg){
  const y0=stopX(M0,MU0,E0,J0,L0)[0];
  const means=[y0, ...DELTAS.map(d=>stopX(M0,MU0,E0-d,J0,L0)[0]), ...DELTAS.map(d=>{const [a,s]=camForScale(E0-d); return a+s*y0;})];
  let post=[1/3, ...Array(12).fill(1/36), ...Array(12).fill(1/36)].map((p,i)=>p*Math.exp(-0.5*((yReg-means[i])/SIG)**2));
  const z=post.reduce((a,b)=>a+b,0); post=post.map(v=>v/z);
  const pW=post.slice(1,13).reduce((a,b)=>a+b,0), pS=post.slice(13).reduce((a,b)=>a+b,0);
  const eW=pW>1e-9 ? post.slice(1,13).reduce((s,v,i)=>s+(v/pW)*(E0-DELTAS[i]),0) : E0;
  const sS=pS>1e-9 ? post.slice(13).reduce((s,v,i)=>s+(v/pS)*((E0-DELTAS[i])/E0)**2,0) : 1.0;
  return {pW:pW, eW:eW, a:pS*L0*(1-sS), s:pS*sS+(1-pS)};
}
function scoreWorkpiece(decision, yReg, goalCam, goalPhys, eTrue){
  const out={oldBma:null, active:null};
  const mOld=planForClosedSet(yReg);
  const gOld=(goalCam-mOld.a)/Math.max(mOld.s,1e-6);
  const [,jOld]=planAction(mOld, gOld, TASK_M, TASK_MU);
  const [xOld,hOld]=forward(TASK_M, TASK_MU, eTrue, jOld, TERM_WALL, TERM_TIME);
  out.oldBma={action:jOld, x:xOld, hit: !!(hOld && Math.abs(xOld-goalPhys)<=TOL)};
  if (decision.status==='unresolved_abstain'){
    out.active={abstain:true, hit:false, action:null, x:null};
  } else {
    const mod=decision.status==='revised' ? {pW:0, eW:E0, a:0, s:1} : planForClosedSet(yReg);
    const gAct=(goalCam-mod.a)/Math.max(mod.s,1e-6);
    const [,j]=planAction(mod, gAct, TASK_M, TASK_MU);
    const [x,h]=forward(TASK_M, TASK_MU, eTrue, j, TERM_WALL, TERM_TIME);
    out.active={abstain:false, action:j, x:x, hit: !!(h && Math.abs(x-goalPhys)<=TOL)};
  }
  return out;
}

// ---- Mechanism state machine: seal -> reveal (one probe) -> next regular reading ----
let a3Mode='pairF', a3Round=null, a3RoundSeq=0, a3Busy=false;
function a3ParamsFromUI(){
  if (a3Mode==='pairF') return {group:'ref_friction', muNew:0.35, bias:0, seed:1, noise:false, goal:0.46, label:'配对 F（无噪声，μ=0.35 精确值）'};
  if (a3Mode==='pairB') return {group:'camera_shift', muNew:0.25, bias:PAIR_B_BIAS, seed:1, noise:false, goal:0.46, label:'配对 B（无噪声，b 为精确值）'};
  return {group:$('a3-group').value, muNew:+$('a3-mu').value, bias:+$('a3-bias').value,
          seed:Math.max(1, Math.floor(+$('a3-seed').value||1)), noise:$('a3-noise').value==='1',
          goal:+$('a3-goal').value, label:'自定义'};
}
function a3Hint(){
  if (a3Mode==='pairF') return '当前为<b>无噪声配对 F</b>（参考摩擦 μ=0.35，精确值）。点击「1) 封存共同预测」开始：先封存，再揭示同一个自由观测。';
  if (a3Mode==='pairB') return '当前为<b>无噪声配对 B</b>（μ=0.25，相机平移 b=0.55×(0.25/0.35−1)='+PAIR_B_BIAS.toFixed(6)+' m，内部精确值）。它与 F 给出相同的自由观测，但下一次常规读数不同。';
  return '当前为<b>自定义场景</b>。点击「1) 封存共同预测」开始；封存后改任何参数都会作废本轮并清空旧分数。';
}
function a3SyncUI(){
  const p=a3ParamsFromUI();
  const isPreset=(a3Mode!=='custom');
  $('a3-group').value=p.group;
  $('a3-group').disabled=isPreset;
  $('a3-mu').value=(p.group==='ref_friction') ? p.muNew : 0.35;
  $('a3-mu-o').textContent=(p.group==='ref_friction') ? p.muNew.toFixed(3) : '（本组未使用 μ_new）';
  $('a3-bias').value=Number(p.bias.toFixed(2));
  $('a3-bias-o').textContent=(p.group==='camera_shift')
      ? (a3Mode==='pairB' ? p.bias.toFixed(6)+'（精确值，非滑条舍入）' : p.bias.toFixed(3))
      : '（本组未使用 bias）';
  $('a3-seed').value=p.seed;
  $('a3-noise').value=p.noise ? '1' : '0';
  $('a3-goal').value=p.goal; $('a3-goal-o').textContent=p.goal.toFixed(3);
  $('a3-mu-wrap').style.display=(p.group==='ref_friction') ? '' : 'none';
  $('a3-bias-wrap').style.display=(p.group==='camera_shift') ? '' : 'none';
  $('a3-preset-f').classList.toggle('cta', a3Mode==='pairF');
  $('a3-preset-b').classList.toggle('cta', a3Mode==='pairB');
  $('a3-preset-c').classList.toggle('cta', a3Mode==='custom');
  $('a3-preset-info').textContent = isPreset ? (p.label + ' · 目标 0.460 m · 种子 1 · 噪声关') : '自定义：按显示步长取值（bias 滑条 0.01 m 步长，仅自定义场景使用）。';
}
function a3SetMode(mode){
  a3Mode=mode;
  a3SyncUI();
  a3Invalidate('（切换了配对预设/自定义场景）');
}
function a3Invalidate(reason){
  const had=!!a3Round;
  a3Round=null; a3Busy=false;
  $('a3-reveal').disabled=true; $('a3-next').disabled=true;
  $('a3-detail').innerHTML=''; $('a3-truth').innerHTML='';
  $('a3-stage').textContent='01 / SETUP';
  if (had){
    $('a3-msg').className='status warn';
    $('a3-msg').innerHTML='<b>封存已作废：</b>'+reason+' 旧分数已清空，执行按钮已禁用。请重新点击「1) 封存共同预测」开始新的一轮（每轮仅 1 次探针）。';
  } else {
    $('a3-msg').className='status';
    $('a3-msg').innerHTML=a3Hint();
  }
  a3Draw();
}
function a3Seal(){
  a3Busy=false;
  const p=a3ParamsFromUI();
  const world=createA3World(p);
  a3Round={id:++a3RoundSeq, params:p, world:world, phase:'sealed', budgetUsed:false,
           yFree:null, anchor:null, yReg:null, decision:null, scores:null, truth:null};
  $('a3-reveal').disabled=false; $('a3-next').disabled=true;
  $('a3-detail').innerHTML=''; $('a3-truth').innerHTML='';
  $('a3-msg').className='status';
  $('a3-msg').innerHTML='第 '+a3Round.id+' 轮已封存：所有旧解释 N / W / S 对无墙自由滑行 J★='+J_ANCHOR.toFixed(4)+' N·s 的共同预测均为 <b>0.550 m ± 0.099 m</b>（区间 ['+(L0-C_OOD*SIG).toFixed(3)+', '+(L0+C_OOD*SIG).toFixed(3)+'] m）。尚未读取任何新观测。';
  $('a3-stage').textContent='02 / SEALED';
  a3Draw();
}
function a3Reveal(){
  if (!a3Round || a3Round.phase!=='sealed' || a3Round.budgetUsed) return;
  const st=a3Round;
  st.budgetUsed=true; st.phase='free';   // synchronous guard: rapid double click spends only one probe
  $('a3-reveal').disabled=true;
  const yFree=st.world.observeFree(); st.yFree=yFree;
  const anchor=inferAnchor(yFree); st.anchor=anchor;
  $('a3-stage').textContent='03 / FREE OBSERVED · probe 1/1';
  let msg;
  if (anchor.kind==='within'){
    msg='唯一探针读数 <b>'+yFree.toFixed(6)+' m</b>，|残差|='+Math.abs(anchor.resid).toFixed(6)+' ≤ '+anchor.bound.toFixed(3)+' m → <b>未触发假设外</b>：继续闭集 BMA（保留漏检）。本轮预算已用 1/1。';
  } else if (anchor.kind==='ood_low'){
    msg='读数 <b>'+yFree.toFixed(6)+' m</b>，残差 '+anchor.resid.toFixed(6)+' m 超出 ±'+anchor.bound.toFixed(3)+' m → <b>触发质疑</b>。仅由公开读数反演 μ̂='+anchor.muHat.toFixed(4)+'，预测下一次常规读数 <b>'+anchor.yPred.toFixed(6)+' m</b>，复验容差 ±'+anchor.vBound.toFixed(6)+' m。<b>暂缓行动</b>，等待独立复验。本轮预算已用 1/1。';
  } else {
    msg='读数 <b>'+yFree.toFixed(6)+' m</b>，残差 +'+anchor.resid.toFixed(6)+' m 超出 +'+anchor.bound.toFixed(3)+' m → 与“更高摩擦”方向矛盾（疑似相机正向平移等），无法归因，将暂停行动。本轮预算已用 1/1。';
  }
  $('a3-msg').className='status '+(anchor.kind==='within'?'':'warn');
  $('a3-msg').innerHTML=msg;
  $('a3-next').disabled=false;
  a3Draw();
}
function a3Next(){
  if (!a3Round || a3Round.phase!=='free') return;
  const st=a3Round; st.phase='verifying';   // guard against double click
  $('a3-next').disabled=true;
  const yReg=st.world.observeRegular(); st.yReg=yReg;
  const decision=decideAfterRegular(st.anchor, yReg); st.decision=decision;
  const truth=st.world.truth(); st.truth=truth;
  const goalCam=truth.a + truth.s*truth.goal;
  const scores=scoreWorkpiece(decision, yReg, goalCam, truth.goal, truth.e); st.scores=scores;
  st.phase='done';
  let msg='', cls='';
  if (decision.status==='revised'){
    cls='ok';
    msg='<b>独立复验通过 → 只修正参考摩擦。</b> 常规读数 '+yReg.toFixed(6)+' m 与摩擦预测 '+st.anchor.yPred.toFixed(6)+' m 差 '+decision.verifyResid.toFixed(6)+' ≤ 容差 '+decision.verifyBound.toFixed(6)+' m。写入 μ_ref='+st.anchor.muHat.toFixed(4)+'；工件评分的 task_mu='+TASK_MU.toFixed(2)+' 保持不变。';
  } else if (decision.status==='unresolved_abstain' && decision.reason==='verify_failed'){
    cls='warn';
    msg='<b>独立复验失败 → 拒绝摩擦归因，暂停行动（拒答）。</b> 常规读数 '+yReg.toFixed(6)+' m 与摩擦预测 '+st.anchor.yPred.toFixed(6)+' m 相差 '+decision.verifyResid.toFixed(6)+' > 容差 '+decision.verifyBound.toFixed(6)+' m。读数与“单纯更高摩擦”矛盾；<b>仅说明较高摩擦这一单一解释证据不足，并未唯一识别相机平移</b>。';
  } else if (decision.status==='unresolved_abstain'){
    cls='warn';
    msg='<b>无法归因 → 暂停行动（拒答）。</b> 锚点读数为正向偏移，与“更高摩擦”方向相反；不写入任何摩擦修正。';
  } else {
    msg='<b>未触发假设外 → 沿用闭集 BMA（保留漏检）。</b> 自由观测 '+st.yFree.toFixed(6)+' m 在共同预测区间内；本轮不产生修正。';
  }
  $('a3-msg').className='status '+cls; $('a3-msg').innerHTML=msg;
  $('a3-stage').textContent='04 / DECISION + TRUTH REVEALED';
  const decTxt=decision.status==='revised' ? '修正参考摩擦 μ_ref='+st.anchor.muHat.toFixed(4)+'（未改 task_mu）'
             : decision.status==='unresolved_abstain' ? '暂停行动（拒答）'
             : '沿用闭集 BMA';
  $('a3-detail').innerHTML='<table><thead><tr><th>对比方法（同一新工件 m='+TASK_M.toFixed(2)+', μ='+TASK_MU.toFixed(2)+'，目标 '+truth.goal.toFixed(3)+' m）</th><th>动作</th><th>结果</th></tr></thead><tbody>'
    +'<tr><td>旧闭集 BMA（同一常规读数 '+yReg.toFixed(3)+' m）</td><td class="mono">'+scores.oldBma.action.toFixed(2)+' N·s → '+scores.oldBma.x.toFixed(3)+' m</td><td class="'+(scores.oldBma.hit?'ok-t':'bad-t')+'">'+(scores.oldBma.hit?'命中':'未中')+'</td></tr>'
    +'<tr><td>主动锚点质疑 + 复验（机制版：'+decTxt+'）</td><td class="mono">'+(scores.active.abstain?'拒答（暂停行动）':scores.active.action.toFixed(2)+' N·s → '+scores.active.x.toFixed(3)+' m')+'</td><td class="'+(scores.active.abstain?'warn-t':(scores.active.hit?'ok-t':'bad-t'))+'">'+(scores.active.abstain?'拒答（计未命中）':(scores.active.hit?'命中':'未中'))+'</td></tr>'
    +'</tbody></table>';
  const rows=[['场景 group', truth.group], ['参考摩擦 μ_ref', truth.mu_ref.toFixed(3)], ['挡板恢复系数 e', truth.e.toFixed(3)]];
  if (truth.group==='camera_shift' || truth.group==='camera_scale') rows.push(['相机 a / s', truth.a.toFixed(6)+' / '+truth.s.toFixed(6)]);
  rows.push(['种子 / 噪声', truth.seed+' / '+(truth.noise?'开 σ=0.045':'关')]);
  rows.push(['工件目标（物理）', truth.goal.toFixed(3)+' m']);
  rows.push(['工件 task_m / task_mu', TASK_M.toFixed(2)+' / '+TASK_MU.toFixed(2)+'（固定，未被修正）']);
  $('a3-truth').innerHTML='<h3>真值揭晓（仅此刻之后显示当前组实际生效的参数，未使用字段不显示）</h3><table><tbody>'+rows.map(([k,v])=>'<tr><td>'+k+'</td><td class="mono">'+v+'</td></tr>').join('')+'</tbody></table>';
  a3Draw();
}
function a3Draw(){
  const cv=$('a3-canvas'), w=cv.clientWidth||700, H=cv.clientHeight||185, r=devicePixelRatio||1;
  cv.width=w*r; cv.height=H*r; const c=cv.getContext('2d'); c.scale(r,r);
  c.clearRect(0,0,w,H);
  const lo=-0.42, hi=0.72, X=x=>34+(x-lo)/(hi-lo)*(w-68);
  const bound=C_OOD*SIG, y=62;
  c.fillStyle='#dceae9'; c.font='bold 13px sans-serif'; c.textAlign='left';
  c.fillText('共同预测区间与两次公开观测（机制演示）', 16, 24);
  c.fillStyle='#1b292e'; c.fillRect(X(lo), y, X(hi)-X(lo), 34);
  c.fillStyle='rgba(120,220,255,0.22)'; c.fillRect(X(L0-bound), y+2, X(L0+bound)-X(L0-bound), 30);
  c.strokeStyle='#78dcff'; c.lineWidth=1.5; c.strokeRect(X(L0-bound), y+2, X(L0+bound)-X(L0-bound), 30);
  c.fillStyle='#b6f18e'; c.fillRect(X(L0)-1, y-4, 2, 42);
  c.fillStyle='#b6f18e'; c.font='11.5px Consolas,monospace'; c.textAlign='center';
  c.fillText('封存预测 0.550 ± 0.099', X(L0), y-10);
  for (let x=-0.4; x<=0.701; x+=0.1){ c.fillStyle='#6f888d'; c.fillRect(X(x), y+44, 1, 6); c.fillStyle='#8da4a7'; c.font='10.5px Consolas,monospace'; c.fillText(x.toFixed(1), X(x), y+66); }
  const st=a3Round;
  if (st && st.anchor){
    const yF=st.yFree, px=X(Math.max(lo, Math.min(hi, yF)));
    c.fillStyle = st.anchor.kind==='within' ? '#b6f18e' : (st.anchor.kind==='ood_low' ? '#ffad60' : '#ff7f6e');
    c.beginPath(); c.arc(px, y+17, 8, 0, Math.PI*2); c.fill();
    c.font='bold 11.5px Consolas,monospace'; c.textAlign='center';
    c.fillText('自由观测 '+yF.toFixed(3), px, y+92);
    if (st.anchor.kind==='ood_low'){
      const a=Math.max(lo, st.anchor.yPred-st.anchor.vBound), b=Math.min(hi, st.anchor.yPred+st.anchor.vBound);
      c.fillStyle='rgba(182,241,142,0.14)'; c.fillRect(X(a), y-2, X(b)-X(a), 2);
      c.strokeStyle='#b6f18e'; c.setLineDash([4,3]); c.strokeRect(X(a), y-2, X(b)-X(a), 42); c.setLineDash([]);
      c.fillStyle='#b6f18e'; c.font='10.5px Consolas,monospace';
      c.fillText('摩擦预测 '+st.anchor.yPred.toFixed(3)+' ± '+st.anchor.vBound.toFixed(3), X(Math.max(lo,Math.min(hi,st.anchor.yPred))), y+58);
    }
  }
  if (st && st.yReg!==null && st.yReg!==undefined){
    const yR=st.yReg, px=X(Math.max(lo, Math.min(hi, yR)));
    const col = st.decision && st.decision.status==='revised' ? '#b6f18e' : (st.decision && st.decision.status==='unresolved_abstain' ? '#ff7f6e' : '#78dcff');
    c.fillStyle=col;
    c.beginPath(); c.moveTo(px, y+9); c.lineTo(px+8, y+17); c.lineTo(px, y+25); c.lineTo(px-8, y+17); c.closePath(); c.fill();
    c.font='bold 11.5px Consolas,monospace'; c.textAlign='center';
    c.fillText('常规观测 '+yR.toFixed(3), px, y+112);
  }
}

// ---- Formal record replay (frozen audit.json only; never re-simulates history) ----
let a3CurCase='512', a3RpMethod='active_question_revise';
function a3ShowReplay(seqKey){
  a3CurCase=String(seqKey);
  a3DrawReplay();
  a3DrawReplayCanvas();
}
function a3DrawReplay(){
  const c=AUDIT_DATA.cases[String(a3CurCase)];
  if (!c) return;
  const md=c.methods[a3RpMethod];
  const s=md.summary || {};
  const other=a3RpMethod==='active_question_revise' ? c.methods.old_bma.summary : c.methods.active_question_revise.summary;
  const otherName=a3RpMethod==='active_question_revise' ? 'old_bma' : 'active_question_revise';
  const vtxt=s.first_verify_pass!=null ? ('复验通过@'+s.first_verify_pass)
            : (s.first_verify_fail!=null ? ('复验失败@'+s.first_verify_fail) : '无复验');
  $('a3-rp-info').innerHTML='<b>#'+c.seq+' · '+c.group+' · τ='+c.tau+'</b> · '+c.role
    +'<br>当前方法 <code>'+a3RpMethod+'</code>：窗口命中 '+s.hit_win5+'/'+s.n_win5+' · 执行/拒答 '+s.exec_win5+'/'+s.abstain_win5
    +' · 全序列命中 '+s.hit_all+'/'+s.n_all+' · 首事件 '+(s.first_event==null?'无':s.first_event)
    +' · 首探针 '+(s.first_probe==null?'—':s.first_probe)+' · '+vtxt
    +' · 归因 '+(s.attributed?'是':'否')+' · μ̂ '+(s.mu_hat_final==null?'—':s.mu_hat_final.toFixed(4))+' · 探针 '+s.probes
    +'　｜　对照 <code>'+otherName+'</code>：窗口命中 '+other.hit_win5+'/'+other.n_win5+' · 全序列 '+other.hit_all+'/'+other.n_all+' · 归因 '+(other.attributed?'是':'否');
  const rows=md.rows || [];
  $('a3-rp-table').innerHTML='<table><thead><tr><th>t</th><th class="num">y</th><th>探针 / 读数</th><th>OOD事件 / 持续标志</th><th>复验</th><th>归因</th><th class="num">μ̂</th><th class="num">预算</th><th>状态</th><th>命中</th><th>高置信错</th></tr></thead><tbody>'
    +rows.map(r=>{
      const isTau=(r.step===c.tau);
      const st = r.abstained ? '拒答' : (r.hit?'命中':'未中');
      return '<tr'+(isTau?' style="background:#203036"':'')+'><td>'+r.step+'</td><td class="num">'+r.y.toFixed(3)+'</td><td class="mono">'+(r.probe==='skip'?'—':r.probe+(r.probe_reading==null?'':' '+r.probe_reading.toFixed(3)))+'</td><td>'+(r.ood_event_now?'事件@'+r.step:(r.ood_flagged?'持续':(r.ood_unresolved?'未决':'—')))+'</td><td>'+(r.verified_now?(r.verify_passed===true?'通过':'失败'):'—')+'</td><td>'+(r.friction_attributed?'是':'—')+'</td><td class="num">'+(r.mu_hat_active==null?'—':r.mu_hat_active.toFixed(4))+'</td><td class="num">'+r.budget_remaining+'</td><td class="'+(r.abstained?'warn-t':(r.hit?'ok-t':'bad-t'))+'">'+st+'</td><td class="'+(r.hit?'ok-t':'bad-t')+'">'+(r.hit?'1':'0')+'</td><td>'+(r.high_conf_error?'⚠':'')+'</td></tr>';
    }).join('')+'</tbody></table>';
}
function a3DrawReplayCanvas(){
  const cv=$('a3-rp-canvas'); if (!cv) return;
  const w=cv.clientWidth||700, H=cv.clientHeight||185, r=devicePixelRatio||1;
  cv.width=w*r; cv.height=H*r; const c=cv.getContext('2d'); c.scale(r,r);
  c.clearRect(0,0,w,H);
  const ce=AUDIT_DATA.cases[String(a3CurCase)];
  if (!ce) return;
  const md=ce.methods[a3RpMethod]; const rows=md.rows||[];
  if (!rows.length) return;
  const ys=rows.map(x=>x.y);
  const lo=Math.min(-0.40, ...ys)-0.04, hi=Math.max(0.40, ...ys)+0.04;
  const X=t=>36+(t-12)/(79-12)*(w-52), Y=y=>24+(hi-y)/(hi-lo)*(H-86);
  c.strokeStyle='#ffad60'; c.setLineDash([4,4]); c.beginPath(); c.moveTo(X(ce.tau),18); c.lineTo(X(ce.tau),H-52); c.stroke(); c.setLineDash([]);
  c.fillStyle='#ffad60'; c.font='11px Consolas,monospace'; c.textAlign='left'; c.fillText('τ='+ce.tau, X(ce.tau)+4, 28);
  c.strokeStyle='#78dcff'; c.lineWidth=1.5; c.beginPath();
  rows.forEach((x,i)=>{ if (i===0) c.moveTo(X(x.step),Y(x.y)); else c.lineTo(X(x.step),Y(x.y)); });
  c.stroke();
  rows.forEach(x=>{
    if (x.probe!=='skip'){ c.fillStyle='#c4a7ff'; c.beginPath(); c.moveTo(X(x.step),Y(x.y)-8); c.lineTo(X(x.step)+6,Y(x.y)-16); c.lineTo(X(x.step)-6,Y(x.y)-16); c.closePath(); c.fill(); }
    if (x.ood_event_now){ c.fillStyle='#ff7f6e'; c.beginPath(); c.arc(X(x.step),Y(x.y),5,0,Math.PI*2); c.fill(); }
    if (x.verified_now){ c.fillStyle=x.verify_passed?'#b6f18e':'#ff7f6e'; c.fillRect(X(x.step)-4,Y(x.y)-4,8,8); }
    c.fillStyle = x.abstained ? '#ffad60' : (x.hit ? '#b6f18e' : '#ff7f6e');
    c.fillRect(X(x.step)-2.5, H-46, 5, 10);
  });
  c.fillStyle='#9cb0b1'; c.font='11px sans-serif'; c.textAlign='left';
  c.fillText('紫三角=探针  红圆=OOD事件  方框=独立复验  底部色条：绿=命中 红=未中 橙=拒答  白线=y 读数', 12, H-8);
}

// Render formal summary from AUDIT_DATA (dual-caliber counts) + HW06_METRICS (verdicts/params)
(function(){
  const A=AUDIT_DATA, M=HW06_METRICS, G=A.groups, K=A.known_group_summary;
  const ac=G.active_question_revise, rf=ac.ref_friction, cs=ac.camera_shift;
  const v=M.verdicts;
  $('a3-kpis').innerHTML=[
    ['质疑门 · F 严格检出@5', (rf.strict_win5_rate*100).toFixed(2)+'%', rf.strict_win5_count+'/128；旧口径 '+rf.legacy_win5_count+'/128', ''],
    ['已知组最高误报（全序列）', (K.active_question_revise.known_max_full_seq_fp_rate*100).toFixed(2)+'%', 'wall_change 6/128；门槛 ≤5%', ''],
    ['F 失败率@5 降幅', '+'+((M.paired.old_bma_minus_active.diff)*100).toFixed(2)+'pp', '49.22% → 21.09%', 'cyan'],
    ['已知组总命中变化 (budget=1)', '-'+((v.recovery.known_hit_drop)*100).toFixed(2)+'pp', '超 1pp 限（未过）', 'bad'],
  ].map(([k,val,s,cls])=>'<div class="kpi"><span>'+k+'</span><b class="'+cls+'">'+val+'</b><span>'+s+'</span></div>').join('');
  const pf=M.paired.fixed_probe_minus_active, pe=M.paired.pre_expanded_bma_minus_active;
  $('a3-verdict').className='status warn';
  $('a3-verdict').innerHTML='<b>分层裁决（证据复核 '+(M.verify_passed?'PASS':'FAIL')+' · 旧口径对账 max_diff='+M.verify_max_diff.toExponential(0)+' · 自检 '+M.selftest+'）：</b> '
    +'① 质疑门 <span class="ok-t">通过</span>（已知组全序列误报 ≤4.69%，F 严格检出 103/128=80.47%）；'
    +'② 恢复门 <span class="bad-t">未通过</span>（F 失败率降 28.13pp，但 budget=1 下唯一探针被 <code>free_anchor</code> 占用，已知组总命中降 6.87pp，超 1pp 限）；'
    +'③a 对 <code>fixed_probe</code> <span class="bad-t">CI 跨 0</span>（+'+((pf.diff)*100).toFixed(2)+'pp ['+((pf.ci95[0])*100).toFixed(2)+', '+((pf.ci95[1])*100).toFixed(2)+']pp）；'
    +'③b 对 <code>pre_expanded_bma</code> <span class="bad-t">CI 跨 0</span>（+'+((pe.diff)*100).toFixed(2)+'pp ['+((pe.ci95[0])*100).toFixed(2)+', '+((pe.ci95[1])*100).toFixed(2)+']pp）。'
    +'<b>互补发现：</b>相机平移反例上本方法 117/128 严格检出并拒答（误归因 0），旧闭集 BMA 高置信错 '+(cs.hc_win5_err)+'/'+(cs.hc_win5_n)+'；预扩展 BMA 仍高置信错 516/555。';
  const rc=A.reproduction_vs_metrics||{};
  $('a3-audit-line').textContent='双口径审计：'+A.integrity.counts.lines.toLocaleString()+' 行 / '+A.integrity.counts.method_group_cells+' 个方法×组单元 / 违规 '+A.integrity.violations_total
    +'；旧口径对账 '+(rc.fields_compared||0)+' 字段，不符 '+(rc.mismatches||0)+'，最大差 '+(rc.max_abs_diff||0)
    +'；快照断言 '+(Object.values(A.snapshot_assertions).filter(x=>x.passed).length)+'/'+Object.keys(A.snapshot_assertions).length
    +' 通过；内存测试 '+(A.unit_tests.all_passed?'4/4 通过':'失败')
    +'。严格检出=首个 OOD 事件落在 [τ,τ+5)；旧口径=窗口内持续标志为真（含提前触发）。';
  const names=[['old_bma','旧闭集 BMA'],['alarm_abstain','报警即拒答'],['fixed_probe','固定时机试探 (t=22)'],['pre_expanded_bma','预扩展 BMA'],['active_question_revise','主动锚点质疑+复验']];
  $('a3-table-wrap').innerHTML='<table><thead><tr><th>方法 (budget=1)</th><th class="num">F 失败@5<br>(seqmean)</th><th class="num">F 严格检出<br>(旧口径)</th><th class="num">F 提前</th><th class="num">F 高置信错@5</th><th class="num">B 严格检出<br>(旧口径)</th><th class="num">B 高置信错@5</th><th class="num">B 未决拒答</th><th class="num">B 误归因</th><th class="num">已知总命中</th><th class="num">已知最大FP<br>(全序列)</th></tr></thead><tbody>'
    +names.map(([k,lbl])=>{
      const d=G[k], fr=d.ref_friction, bs=d.camera_shift;
      return '<tr><td>'+lbl+'</td><td class="num">'+(fr.fail_win5_seqmean*100).toFixed(2)+'%</td><td class="num">'+fr.strict_win5_count+' ('+fr.legacy_win5_count+')</td><td class="num">'+fr.early_trigger_count+'</td><td class="num">'+(fr.hc_win5_err_rate==null?'—':(fr.hc_win5_err_rate*100).toFixed(2)+'%')+' ('+fr.hc_win5_err+'/'+fr.hc_win5_n+')</td><td class="num">'+bs.strict_win5_count+' ('+bs.legacy_win5_count+')</td><td class="num">'+(bs.hc_win5_err_rate==null?'—':(bs.hc_win5_err_rate*100).toFixed(2)+'%')+' ('+bs.hc_win5_err+'/'+bs.hc_win5_n+')</td><td class="num">'+bs.unresolved_count+'</td><td class="num">'+bs.wrong_attr_count+'</td><td class="num">'+(K[k].known_overall_hit_all_seqmean*100).toFixed(2)+'%</td><td class="num">'+(K[k].known_max_full_seq_fp_rate*100).toFixed(2)+'%</td></tr>';
    }).join('')+'</tbody></table>';
  const b2=M.budget2_secondary;
  $('a3-b2-note').textContent='次要敏感性 budget=2（单列，不混入主检验）：主动质疑+二次校准已知总命中升至 '+(b2.active_question_revise.known_hit*100).toFixed(2)+'%（旧 BMA '+(b2.old_bma.known_hit*100).toFixed(2)+'%，预扩展 BMA '+(b2.pre_expanded_bma.known_hit*100).toFixed(2)+'%），F 失败@5 分别为 '+(b2.active_question_revise.rf_fail_w5*100).toFixed(2)+'% / '+(b2.old_bma.rf_fail_w5*100).toFixed(2)+'% / '+(b2.pre_expanded_bma.rf_fail_w5*100).toFixed(2)+'%。';
})();

// ---- Mechanism controls ----
$('a3-preset-f').onclick=()=>a3SetMode('pairF');
$('a3-preset-b').onclick=()=>a3SetMode('pairB');
$('a3-preset-c').onclick=()=>a3SetMode('custom');
$('a3-seal').onclick=a3Seal;
$('a3-reveal').onclick=a3Reveal;
$('a3-next').onclick=a3Next;
$('a3-group').addEventListener('change', ()=>{ a3SyncUI(); a3Invalidate('（隐藏场景改变）'); });
$('a3-mu').addEventListener('input', ()=>{ if (a3Mode!=='custom') a3Mode='custom'; a3SyncUI(); a3Invalidate('（参考摩擦 μ_new 改变）'); });
$('a3-bias').addEventListener('input', ()=>{ if (a3Mode!=='custom') a3Mode='custom'; a3SyncUI(); a3Invalidate('（相机平移 bias 改变）'); });
$('a3-seed').addEventListener('input', ()=>{ if (a3Mode!=='custom') a3Mode='custom'; a3SyncUI(); a3Invalidate('（噪声种子改变）'); });
$('a3-noise').addEventListener('change', ()=>{ if (a3Mode!=='custom') a3Mode='custom'; a3SyncUI(); a3Invalidate('（噪声开关改变）'); });
$('a3-goal').addEventListener('input', ()=>{ if (a3Mode!=='custom') a3Mode='custom'; a3SyncUI(); a3Invalidate('（工件目标改变）'); });
$('a3-reset').onclick=()=>{
  a3Mode='pairF'; a3Round=null; a3RoundSeq=0; a3Busy=false;
  document.querySelectorAll('.subtab').forEach(b=>b.classList.remove('active'));
  $('a3-sub-demo').classList.add('active');
  $('a3-panel-demo').style.display=''; $('a3-panel-replay').style.display='none';
  $('a3-reveal').disabled=true; $('a3-next').disabled=true;
  $('a3-detail').innerHTML=''; $('a3-truth').innerHTML='';
  $('a3-stage').textContent='01 / SETUP';
  $('a3-msg').className='status'; $('a3-msg').innerHTML=a3Hint();
  a3SyncUI();
  a3Draw();
};
$('a3-rp-method').addEventListener('change', ()=>{ a3RpMethod=$('a3-rp-method').value; a3DrawReplay(); a3DrawReplayCanvas(); });
document.querySelectorAll('.a3-rp-btn').forEach(b=>b.onclick=()=>a3ShowReplay(b.dataset.case));
window.__a3State=function(){
  if (!a3Round) return null;
  const st=a3Round;
  return {id:st.id, phase:st.phase, budgetUsed:st.budgetUsed, mode:a3Mode, params:st.params,
          yFree:st.yFree, yReg:st.yReg, anchor:st.anchor, decision:st.decision, scores:st.scores, truth:st.truth};
};

// Init all 3 acts
a1Setup();
a2Draw();
a2ShowReplay('fixed_correct');
a3SyncUI();
$('a3-msg').className='status'; $('a3-msg').innerHTML=a3Hint();
a3Draw();
a3ShowReplay('512');
window.onresize = () => { a1Draw(); a2Draw(); a3Draw(); a3DrawReplayCanvas(); };

</script>
</body>
</html>
"""


def _compact_audit(a):
    """Derived evidence only: metrics groups + case rows, no raw actions.jsonl needed."""
    keep = ('step', 'y', 'alarm', 'probe', 'probe_reading', 'ood_event_now', 'ood_flagged',
            'ood_unresolved', 'verified_now', 'verify_passed', 'friction_attributed',
            'mu_hat_active', 'budget_remaining', 'abstained', 'hit', 'high_conf_error')
    cases = {}
    for k, c in a['cases'].items():
        methods = {}
        for m, md in c['methods'].items():
            methods[m] = {
                'summary': md['summary'],
                'rows': [{kk: r[kk] for kk in keep if kk in r} for r in md['rows']],
            }
        cases[k] = {'seq': c['seq'], 'group': c['group'], 'tau': c['tau'],
                    'role': c['role'], 'methods': methods}
    return {
        'generated_at': a['generated_at'],
        'inputs': a['inputs'],
        'definitions': a['definitions'],
        'integrity': a['integrity'],
        'reproduction_vs_metrics': a['reproduction_vs_metrics'],
        'groups': a['groups'],
        'known_group_summary': a['known_group_summary'],
        'snapshot_assertions': a['snapshot_assertions'],
        'cases': cases,
        'case_checks': a['case_checks'],
        'unit_tests': a['unit_tests'],
    }


def build_demo(out_rel='demo_v021/index.html', audit_rel='results/v021_01/audit.json',
               run_rel='results/hw06_01'):
    run = CM.existing_run(run_rel)
    out_path = CM.check_path(out_rel)
    if out_path.exists():
        raise ValueError('refusing to overwrite existing demo file: ' + out_rel)

    # Derived evidence must be complete and self-consistent before embedding.
    audit = CM.read_json(CM.check_path(audit_rel))
    if not audit['integrity']['passed']:
        raise ValueError('audit integrity did not pass; refusing to build demo')
    if not all(v['passed'] for v in audit['snapshot_assertions'].values()):
        raise ValueError('audit snapshot assertions failed; refusing to build demo')
    if not all(audit['case_checks'].values()):
        raise ValueError('audit case checks failed; refusing to build demo')
    if not audit['unit_tests']['all_passed']:
        raise ValueError('audit in-memory tests failed; refusing to build demo')

    # Load frozen HW-02 neural weights (required Act 1 inputs)
    weights = {}
    for t in range(2):
        for b in range(2):
            npz_path = CM.check_path(f'results/nn01/task{t}_probe{b}.npz')
            if not npz_path.is_file():
                raise FileNotFoundError('missing frozen weight file: ' + str(npz_path))
            with np.load(npz_path) as npz:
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
    audit_c = _compact_audit(audit)

    html_out = (HTML_TEMPLATE
                .replace('__NN_WEIGHTS__', json.dumps(weights, separators=(',', ':')))
                .replace('__HW03_DATA__', json.dumps(hw03, separators=(',', ':')))
                .replace('__HW05R_METRICS__', json.dumps(hw05r_m, separators=(',', ':')))
                .replace('__HW05R_REPLAY__', json.dumps(hw05r_rp, separators=(',', ':'), ensure_ascii=False))
                .replace('__HW06_METRICS__', json.dumps(hw06_m, separators=(',', ':')))
                .replace('__AUDIT_DATA__', json.dumps(audit_c, separators=(',', ':'), ensure_ascii=False)))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    CM.write_text(out_path, html_out)
    return {'out_rel': out_rel, 'bytes': len(html_out.encode('utf8')), 'sha256': CM.sha(out_path)}


def main():
    ap = argparse.ArgumentParser(description='Build the v0.2.1 offline three-act demo (single file).')
    ap.add_argument('--out', default='demo_v021/index.html')
    ap.add_argument('--audit', default='results/v021_01/audit.json')
    ap.add_argument('--run', default='results/hw06_01')
    args = ap.parse_args()
    res = build_demo(args.out, args.audit, args.run)
    print('DEMO BUILT:', res)


if __name__ == '__main__':
    main()
