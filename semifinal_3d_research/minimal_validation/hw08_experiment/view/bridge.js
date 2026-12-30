/* HW-08 view/bridge.js — the ONLY door between exported Python data and the UI.
 *
 * It accepts only the anonymous history, candidate predictions and calibration
 * outputs exported by tasks/HW08_01/view/export_scenes.py (embedded once as
 * window.__HW08_DATA__).  No network, no async loading, no live policy:
 *
 *   - 冻结策略回放 (episodes): all AI decisions are frozen Python outputs.
 *   - 教学夹具 / 手动试探: fixture worlds + precomputed probe means only.
 *
 * Stage-gated accessors keep truth (group, parameters, future readings, branch
 * outcomes) out of the DOM before the reveal stage.  A single HTML file cannot
 * hide data from someone reading source, so this is interface isolation only.
 */
(function (global) {
  'use strict';
  var DATA = global.__HW08_DATA__ || { scenes: [], text: {} };
  var TEXT = DATA.text || {};
  var PH = global.HW08Physics;

  function byId(id) {
    for (var i = 0; i < DATA.scenes.length; i++) if (DATA.scenes[i].id === id) return DATA.scenes[i];
    return null;
  }

  function listPublic() {
    return DATA.scenes.map(function (s, i) {
      return { id: s.id, kind: s.kind, label: s.kind === 'episode' ? (s.label || ('案例 ' + (i + 1))) : s.label };
    });
  }

  function isNum(v) { return typeof v === 'number' && isFinite(v); }
  function isNumArr(a, n) {
    if (!Array.isArray(a) || a.length !== n) return false;
    for (var i = 0; i < n; i++) if (!isNum(a[i])) return false;
    return true;
  }

  /* Structural validation.  Returns an array of human-readable problems (empty = ok). */
  function validate(scene) {
    var errs = [];
    if (!scene || typeof scene !== 'object') return ['场景对象为空'];
    if (scene.kind === 'episode') {
      var p = scene.public, t = scene.truth, f = scene.future;
      if (!p || typeof p !== 'object') { errs.push('缺少 public'); return errs; }
      if (!p.anonymous_history || !isNum(p.anonymous_history.y1) || !isNum(p.anonymous_history.y2)) errs.push('历史读数无效');
      if (!isNumArr(p.D, 5) || !isNumArr(p.Q, 5) || !isNumArr(p.U, 5)) errs.push('D/Q/U 长度或数值无效');
      if (!Array.isArray(p.pred_ranges) || p.pred_ranges.length !== 5) errs.push('候选读数区间缺失');
      else {
        for (var i = 0; i < 5; i++) {
          var r = p.pred_ranges[i];
          if (!r || !isNum(r.lo) || !isNum(r.hi) || !isNum(r.mean) || r.lo > r.hi) { errs.push('候选区间第 ' + (i + 1) + ' 项无效'); break; }
        }
      }
      if (!p.seal || !isNum(p.seal.lo) || !isNum(p.seal.hi) || p.seal.lo > p.seal.hi) errs.push('封存区间无效');
      if (!isNum(p.threshold) || p.threshold <= 0) errs.push('报警阈值无效');
      if (p.xstar !== -1 && !(p.xstar >= 0 && p.xstar <= 4)) errs.push('x* 越界');
      if (p.budget_total !== 1) errs.push('预算不为 1/1');
      if (!p.choice_full || !isNumArr(p.choice_full.D, 5) || !isNumArr(p.choice_full.Q, 5) || !isNum(p.choice_full.w)) errs.push('全精度选择输入缺失');
      if (!p.workpiece || !isNum(p.workpiece.task_m) || !isNum(p.workpiece.task_mu) || !isNum(p.workpiece.goal_cam)) errs.push('工件信息无效');
      if (!t || typeof t !== 'object' || !isNum(t.mu_ref) || !isNum(t.e_true) || !isNum(t.a_true) || !isNum(t.s_true) || !isNum(t.goal_phys) || !isNum(t.terminal_e)) errs.push('真值记录无效');
      if (!f || !f.branches) errs.push('分支记录缺失');
      else {
        var keys = ['-1', '0', '1', '2', '3', '4'];
        for (var k = 0; k < keys.length; k++) {
          var b = f.branches[keys[k]];
          if (!b || !isNum(b.T) || typeof b.alarm !== 'boolean' || typeof b.executed !== 'boolean' || typeof b.hit !== 'boolean') { errs.push('分支 ' + keys[k] + ' 无效'); break; }
          if (b.executed && !isNum(b.J)) { errs.push('分支 ' + keys[k] + ' 已执行但缺少 J'); break; }
        }
      }
      if (!errs.length && p.choice_full) {
        var d = PH ? PH.deriveAction(p.choice_full.D, p.choice_full.Q, p.choice_full.w, p.choice_full.severe) : null;
        if (d && d.xstar !== p.xstar) errs.push('冻结选择与全精度 D/Q/w 不一致');
      }
    } else if (scene.kind === 'fixture_fb') {
      var fx = scene.fixture;
      if (!fx || !fx.FB || !fx.four_causes) return ['教学夹具数据缺失'];
      var fb = fx.FB, fc = fx.four_causes;
      ['J_anchor', 'mu_f', 'shift_b', 'free_reading_F', 'free_reading_B', 'regular_reading_F', 'regular_reading_B'].forEach(function (k) {
        if (!isNum(fb[k])) errs.push('HW-06 配对字段 ' + k + ' 无效');
      });
      ['W', 'S', 'B', 'F'].forEach(function (c) {
        if (!fc.worlds || !fc.worlds[c]) errs.push('四因世界 ' + c + ' 缺失');
        if (!fc.probe_pred || !isNumArr(fc.probe_pred[c], 5)) errs.push('四因预测 ' + c + ' 无效');
      });
    } else {
      errs.push('未知场景类型 ' + scene.kind);
    }
    return errs;
  }

  function history(scene) {
    var h = scene.public.anonymous_history;
    return { y1: h.y1, y2: h.y2 };
  }

  /* Pre-seal candidates: predicted range + D + Q only (no U / w / x* / motivation). */
  function candidates(scene) {
    var p = scene.public, out = [];
    for (var i = 0; i < 5; i++) {
      var r = p.pred_ranges[i];
      out.push({ idx: i, x: r.x, mean: r.mean, sd: r.sd, lo: r.lo, hi: r.hi, D: p.D[i], Q: p.Q[i] });
    }
    return out;
  }

  function sealed(scene) {
    var p = scene.public;
    var cf = p.choice_full;
    return {
      xstar: p.xstar, x: p.xstar >= 0 ? p.probe.x : null, probeJ: p.xstar >= 0 ? p.probe.J : null,
      motivation: p.motivation, contested: p.contested, gap: p.gap, maxU: p.maxU,
      w: cf.w, a0: cf.a0, severe: cf.severe, U: p.U, D: p.D, Q: p.Q,
      xD: p.xD, xQ: p.xQ, D_full: cf.D, Q_full: cf.Q, U_full: cf.U,
      seal: { mean: p.seal.mean, sd: p.seal.sd, lo: p.seal.lo, hi: p.seal.hi },
      threshold: p.threshold, probeCost: p.probe_cost, kTol: p.k_tol, qWindow: p.q_window,
      budgetTotal: p.budget_total, budgetUsed: p.budget_used,
      qSens: { 30: p.Qsens30, 50: p.Qsens50 }
    };
  }

  function workpiece(scene) { return scene.public.workpiece; }

  function recheck(scene) {
    var p = scene.public;
    return {
      y3: p.y3, a1: p.a1, a2: p.a2, T: p.T, threshold: p.threshold,
      intervalMiss: p.interval_miss, alarm: p.alarm, revision: p.revision,
      executed: p.executed, pauseReason: p.pause_reason, J: p.J, hit: p.hit,
      mapClass: p.map_class, conf: p.conf, mapExec: p.map_exec, confExec: p.conf_exec
    };
  }

  function truth(scene) { return scene.truth; }

  function fixture(scene) { return scene.fixture; }

  function branch(scene, action) {
    var b = scene.future.branches[String(action)];
    return b || null;
  }

  function branchOrder(scene) { return scene.future.branch_order.slice(); }

  /* Consistency self-check for one episode (used by UI and tests). */
  function choiceCheck(scene) {
    if (!scene || scene.kind !== 'episode') return { ok: false, reasons: ['非回合场景'] };
    var p = scene.public, cf = p.choice_full;
    var d = PH.deriveAction(cf.D, cf.Q, cf.w, cf.severe);
    var reasons = [];
    if (d.xstar !== p.xstar) reasons.push('x* 不一致');
    var expectUsed = p.xstar >= 0 ? 1 : 0;
    if (p.budget_used !== expectUsed) reasons.push('预算与动作不一致');
    return {
      ok: reasons.length === 0, reasons: reasons,
      derived: { xstar: d.xstar, maxU: d.maxU, xD: d.xD, xQ: d.xQ, motivation: d.motivation },
      frozen: { xstar: p.xstar, maxU: p.maxU, xD: p.xD, xQ: p.xQ, motivation: p.motivation },
      budgetUsed: p.budget_used
    };
  }

  global.HW08Bridge = {
    data: DATA, text: TEXT, list: listPublic, get: byId, validate: validate,
    history: history, candidates: candidates, sealed: sealed, workpiece: workpiece,
    recheck: recheck, truth: truth, fixture: fixture, branch: branch,
    branchOrder: branchOrder, choiceCheck: choiceCheck
  };
})(window);
