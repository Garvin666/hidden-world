/* HW-08 view/app.js — offline interactive state machine for the 3D replay.
 *
 * Modes (never mixed, each has its own badge):
 *   episodes : 冻结策略回放 — 7 curated frozen cases, 7-stage state machine.
 *   fixture  : 教学夹具 — HW-06 exact pairing (F vs B) + four-cause same-history fixture.
 *   manual   : 手动试探 · 教学演示，不计入样本 — four-cause probe sandbox (no policy).
 *
 * No live policy exists in JS: D/Q/U, x*, thresholds and branch outcomes are
 * frozen Python outputs read through bridge.js.  physics.js only animates the
 * closed-form 1-D motion and re-derives x* from full-precision stored inputs.
 */
(function () {
  'use strict';
  var BR = window.HW08Bridge, PH = window.HW08Physics, RD = window.HW08Render;
  var $ = function (id) { return document.getElementById(id); };
  var C = PH.C;
  var GROUP_CN = {
    N: '稳定正常世界', W: '挡板恢复系数变化', S: '围绕 L 的相机缩放', F: '参考摩擦变化',
    G: '前两次读数之一瞬时跳变', B: '相机平移（库外压力组）', U: '挡板 + 摩擦复合（留出机制）'
  };
  var PAUSE_CN = {
    alarm: '整库报警（T 超过校准阈值）', revision_empty: '局部修正后无可行后验',
    no_feasible: '没有可行冲量', all_pause: '全部暂停', '': '—'
  };
  var STAGE_NAMES = ['锁定隐藏条件', '展示两次观测', 'AI 封存选择', '执行试探 / 跳过', '常规碰撞复验', '执行或暂停', '公开真值与结果'];

  function fmt(v, d) {
    d = d === undefined ? 3 : d;
    if (v === null || v === undefined || !isFinite(Number(v))) return '—';
    return Number(v).toFixed(d);
  }
  function sgn(v, d) { d = d === undefined ? 4 : d; var s = Number(v).toFixed(d); return Number(v) >= 0 ? '+' + s : s; }
  function clamp(v, a, b) { return v < a ? a : (v > b ? b : v); }
  function pct(v) { return (100 * v).toFixed(1) + '%'; }
  function esc(s) { return String(s).replace(/[&<>"]/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]; }); }
  function debounceToast(text, ms) {
    if (S.toastTimer) clearTimeout(S.toastTimer);
    var el = $('toast'); el.textContent = text; el.hidden = false;
    S.toastTimer = setTimeout(function () { el.hidden = true; }, ms || 1800);
  }

  var S = {
    mode: 'episodes', sceneId: null, scene: null, stage: 0, sealed: false, revealed: false,
    budgetTotal: 1, budgetUsed: 0, auto: false, paused: false, autoDelay: 0,
    anim: null, stageDone: true, pins: [], pose: null, error: null, sceneLabel: '',
    cf: null, cfAction: null, cfBranch: null, cfPlaying: false, cfDone: false, cfStage: '',
    zSeen: false, y3Seen: false, lastHit: null, terminalResult: null,
    fixtureWorld: 'F', fixtureShot: null, fixtureBaffle: false, fixtureResult: null, fixtureBadge: '',
    manual: { cause: 'W', xIdx: 2 }, manualResult: null,
    token: 0, lastNow: 0, renderer: null, round: 0,
    uiSeq: 0, toastTimer: null, bannerKind: '', bannerText: '', viewInitialized: false
  };
  window.__hw08State = S;

  /* ================================================================ renderer */
  function initRenderer() {
    var r = RD.create($('gl'), $('hud'));
    S.renderer = r;
    r.onContextLost = function () {
      setBanner('WebGL 上下文丢失：已降级为双轴二维回放（同一数据与状态机）。', 'err');
      refresh();
    };
    var wrap = $('stageWrap');
    function resize() {
      var w = wrap.clientWidth, h = wrap.clientHeight;
      if (w > 2 && h > 2) { r.resize(w, h); drawFrame(); }
    }
    if (window.ResizeObserver) new ResizeObserver(resize).observe(wrap);
    window.addEventListener('resize', resize);
    resize();
    if (r.kind !== 'webgl2') {
      setBanner((BR.text && BR.text.no_webgl) || 'WebGL2 不可用：已降级为双轴二维回放。', 'info');
    }
    var drag = null;
    wrap.addEventListener('pointerdown', function (e) {
      if (e.button !== 0 && e.pointerType === 'mouse') return;
      drag = { x: e.clientX, y: e.clientY, moved: 0, id: e.pointerId };
      try { wrap.setPointerCapture(e.pointerId); } catch (err) { /* ignore */ }
      e.preventDefault();
    });
    wrap.addEventListener('pointermove', function (e) {
      if (!drag || e.pointerId !== drag.id) return;
      var dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      drag.x = e.clientX; drag.y = e.clientY; drag.moved += Math.abs(dx) + Math.abs(dy);
      r.orbit(dx, dy); drawFrame();
    });
    function endDrag(e) {
      if (!drag || (e && e.pointerId !== drag.id)) return;
      drag = null;
    }
    wrap.addEventListener('pointerup', endDrag);
    wrap.addEventListener('pointercancel', endDrag);
    wrap.addEventListener('wheel', function (e) {
      e.preventDefault();
      r.zoom(e.deltaY); drawFrame();
    }, { passive: false });
    wrap.addEventListener('dblclick', function (e) {
      if (e.target && e.target.closest && e.target.closest('.banner')) return;
      r.resetView(); drawFrame(); debounceToast('视角已回正', 900);
    });
  }

  function setBanner(text, kind) {
    S.bannerText = text || ''; S.bannerKind = kind || '';
    var el = $('banner');
    if (!text) { el.hidden = true; el.textContent = ''; el.className = 'banner'; return; }
    el.hidden = false; el.textContent = text;
    el.className = 'banner' + (kind === 'err' ? ' err' : (kind === 'info' ? ' info' : ''));
  }
  function refreshBanner() {
    if (S.error && S.error.length) {
      setBanner('场景数据无效：' + S.error.join('；') + '。本场回放已停用。', 'err');
    } else if (S.renderer && S.renderer.kind !== 'webgl2') {
      if (S.renderer.lost) setBanner('WebGL 上下文丢失：已降级为双轴二维回放（同一数据与状态机）。', 'err');
      else if (S.renderer.initError && !S.renderer.lost) setBanner((BR.text && BR.text.no_webgl) || 'WebGL2 不可用：已降级为双轴二维回放。', 'info');
      else setBanner((BR.text && BR.text.no_webgl) || 'WebGL2 不可用：已降级为双轴二维回放。', 'info');
    } else if (!S.bannerLocked) {
      setBanner('', '');
    }
  }

  /* ================================================================ scene management */
  function historyPins() {
    if (!S.scene || S.scene.kind !== 'episode') return [];
    var h = BR.history(S.scene);
    return [
      { value: h.y1, label: 'y₁ = ' + fmt(h.y1, 4) + ' m', color: '#7ff0e2' },
      { value: h.y2, label: 'y₂ = ' + fmt(h.y2, 4) + ' m', color: '#7ff0e2' }
    ];
  }

  function clearRound() {
    S.token++; S.round++;
    S.anim = null; S.stageDone = true; S.pins = []; S.pose = null;
    S.cf = null; S.cfAction = null; S.cfBranch = null; S.cfPlaying = false; S.cfDone = false; S.cfStage = '';
    S.zSeen = false; S.y3Seen = false; S.lastHit = null; S.terminalResult = null;
    S.auto = false; S.paused = false; S.autoDelay = 0;
    S.budgetTotal = 1; S.budgetUsed = 0;
    S.fixtureResult = null; S.fixtureBaffle = false; S.fixtureBadge = ''; S.manualResult = null;
    if (S.toastTimer) { clearTimeout(S.toastTimer); S.toastTimer = null; }
    $('toast').hidden = true;
  }

  function resetToStart(silent) {
    if (!S.scene) return;
    clearRound();
    S.error = null;
    if (S.scene.kind === 'episode' && S.mode === 'episodes') {
      var errs = BR.validate(S.scene);
      if (errs.length) { S.error = errs; S.stage = 0; S.sealed = false; S.revealed = false; }
      else { S.stage = 0; S.sealed = false; S.revealed = false; S.stageDone = true; }
    }
    if (!silent) refresh();
  }

  function setSceneError(sc, id, errs) {
    clearRound();
    S.mode = 'episodes';
    S.scene = sc; S.sceneId = id; S.sceneLabel = (sc && sc.label) || id;
    S.error = errs; S.stage = 0; S.sealed = false; S.revealed = false;
    refresh();
  }

  function loadEpisode(id, keepMode) {
    var sc = BR.get(id);
    if (!sc) { setSceneError({ kind: 'error', label: id }, id, ['找不到场景 ' + id]); return; }
    S.mode = keepMode || 'episodes';
    S.scene = sc; S.sceneId = id; S.sceneLabel = (sc.label || id);
    S.stage = 0; S.sealed = false; S.revealed = false; S.stageDone = true;
    S.error = null;
    clearRound();
    var errs = BR.validate(sc);
    if (errs.length) { S.error = errs; S.stage = -1; }
    S.viewInitialized = false;
    refresh();
  }

  function setMode(mode) {
    if (mode === S.mode && S.scene && S.sceneId) {
      // still reset to a clean state on tab click
    }
    S.mode = mode;
    if (mode === 'episodes') {
      var first = (BR.list().filter(function (x) { return x.kind === 'episode'; })[0] || {}).id;
      loadEpisode(first || 'E10811-194');
    } else {
      var fx = null;
      var items = BR.list();
      for (var i = 0; i < items.length; i++) if (items[i].kind === 'fixture_fb') fx = items[i];
      S.scene = fx ? BR.get(fx.id) : null; S.sceneId = fx ? fx.id : null; S.sceneLabel = fx ? fx.label : '教学夹具';
      S.error = null; S.stage = 0; S.sealed = false; S.revealed = false;
      clearRound();
      if (S.scene) {
        var errs = BR.validate(S.scene);
        if (errs.length) S.error = errs;
      } else S.error = ['教学夹具缺失'];
      if (mode === 'manual') { S.manual = { cause: 'W', xIdx: 2 }; S.manualResult = null; }
      else { S.fixtureWorld = 'F'; S.fixtureShot = null; S.fixtureResult = null; S.manualResult = null; }
      refresh();
    }
  }

  /* ================================================================ animation core */
  function startShot(kind, shot, opts) {
    opts = opts || {};
    var endT = opts.endT !== undefined ? opts.endT : Math.min(shot.tStop, 2.4);
    if (kind === 'terminal' || kind === 'cfTerminal') endT = C.TERM_TIME;
    if (!(endT > 0)) endT = 0.35;
    var hold = opts.hold === undefined ? 0.30 : opts.hold;
    S.anim = {
      kind: kind, shot: shot, t: 0, endT: endT, dur: Math.max(0.35, endT) + hold,
      done: false, onDone: opts.onDone || null, tag: opts.tag || kind, speed: 1, gen: S.round
    };
    S.stageDone = false; S.pose = null;
    return S.anim;
  }

  function completeAnim() {
    var a = S.anim;
    if (!a || a.done) return;
    a.t = a.dur; a.done = true; S.stageDone = true;
    var cb = a.onDone;
    if (cb) cb(a);
  }

  function advanceAnim(dt) {
    var a = S.anim;
    if (!a || a.done) return false;
    a.t = Math.min(a.dur, a.t + dt * a.speed);
    if (a.t >= a.dur - 1e-9) { completeAnim(); return true; }
    return false;
  }

  /* ================================================================ episode stage machine */
  function enterStage(n) {
    if (S.mode !== 'episodes' || !S.scene || S.scene.kind !== 'episode' || S.error) return;
    n = clamp(n, 0, 6);
    if (n < 6 && S.cf) { S.cf = null; S.cfAction = null; S.cfBranch = null; S.cfPlaying = false; S.cfDone = false; }
    // keep completed pose if we are moving to a non-animated judge stage
    var prevPose = null;
    if (S.anim && S.anim.done) prevPose = { xTrue: S.anim.shot.pos(S.anim.endT), kind: S.anim.kind };
    else if (S.pose) prevPose = S.pose;
    S.round++;
    S.stage = n; S.stageDone = true; S.anim = null; S.autoDelay = 0.55; S.paused = false;
    var sc = S.scene, p = sc.public, t = sc.truth;
    if (n === 0 || n === 1 || n === 2) {
      S.pins = n >= 1 ? historyPins() : [];
      S.pose = null; S.zSeen = false; S.y3Seen = false; S.lastHit = null; S.terminalResult = null;
      if (n <= 1) S.revealed = false;
      if (n <= 1) S.viewMode = 'sensor';
      if (n === 2) { S.sealed = false; S.budgetUsed = 0; S.revealed = false; S.viewMode = 'sensor'; }
      S.stageDone = true;
    } else if (n === 3) {
      S.pins = historyPins(); S.zSeen = false; S.y3Seen = false; S.revealed = false; S.viewMode = 'sensor';
      S.pose = null;
      if (p.xstar >= 0) {
        var shotP = PH.shot(C.M0, t.mu_ref, t.e_true, p.probe.J, Infinity, true);
        startShot('probe', shotP, {
          tag: '试探 · x=' + fmt(p.probe.x, 3) + ' m · 自由滑行（无挡板）',
          onDone: function (a) {
            if (a.gen !== S.round) return;
            S.zSeen = true;
            S.pins = historyPins(); S.pins.push({ value: p.probe.z, label: '试探 z = ' + fmt(p.probe.z, 4) + ' m', color: '#ffc07a' });
            S.pose = { xTrue: shotP.xStop, kind: 'probe' };
            S.stageDone = true; refresh();
          }
        });
      } else {
        S.stageDone = true;
      }
    } else if (n === 4) {
      S.pins = historyPins();
      if (p.xstar >= 0 && S.zSeen !== undefined) {
        // z stays visible if the chosen action was a probe (already observed)
      }
      S.zSeen = p.xstar >= 0 && S.zSeen;
      if (S.zSeen) S.pins.push({ value: p.probe.z, label: '试探 z = ' + fmt(p.probe.z, 4) + ' m', color: '#ffc07a' });
      S.y3Seen = false; S.pose = null;
      var shotR = PH.shot(C.M0, t.mu_ref, t.e_true, C.J0, C.L0, false);
      startShot('regular', shotR, {
        tag: '常规碰撞复验 · J=3.3 N·s · 挡板 0.55 m',
        onDone: function (a) {
          if (a.gen !== S.round) return;
          S.y3Seen = true;
          S.pins.push({ value: p.y3, label: '复验 y₃ = ' + fmt(p.y3, 4) + ' m', color: '#ffc07a' });
          S.pose = { xTrue: shotR.xStop, kind: 'regular' };
          S.stageDone = true; refresh();
        }
      });
    } else if (n === 5) {
      S.pose = prevPose || { xTrue: PH.shot(C.M0, t.mu_ref, t.e_true, C.J0, C.L0, false).xStop, kind: 'regular' };
      S.stageDone = true;
    } else if (n === 6) {
      S.revealed = true; S.viewMode = 'dual'; S.autoDelay = 0.55;
      S.pins = historyPins();
      if (p.xstar >= 0) { S.zSeen = true; S.pins.push({ value: p.probe.z, label: '试探 z = ' + fmt(p.probe.z, 4) + ' m', color: '#ffc07a' }); }
      S.y3Seen = true; S.pins.push({ value: p.y3, label: '复验 y₃ = ' + fmt(p.y3, 4) + ' m', color: '#ffc07a' });
      S.pose = null; S.lastHit = null; S.terminalResult = null;
      if (p.executed) {
        var termRes = PH.terminal(t.task_m, t.task_mu, t.terminal_e, p.J, t.goal_phys);
        S.terminalResult = termRes;
        var shotT = PH.shot(t.task_m, t.task_mu, t.terminal_e, p.J, C.TERM_WALL, false);
        startShot('terminal', shotT, {
          endT: C.TERM_TIME,
          tag: '终局工件 · J=' + fmt(p.J, 3) + ' N·s · 墙 0.90 m · 评分 t=1.40 s',
          onDone: function (a) {
            if (a.gen !== S.round) return;
            S.stageDone = true; S.lastHit = termRes.ok;
            S.pose = { xTrue: shotT.pos(C.TERM_TIME), kind: 'terminal' };
            refresh();
          }
        });
      } else {
        S.stageDone = true; S.lastHit = false;
      }
    }
    refresh();
  }

  function seal() {
    if (S.mode !== 'episodes' || !S.scene || S.error || S.stage !== 2) return false;
    if (S.sealed) return false; // idempotent: repeated clicks never charge twice
    var p = S.scene.public;
    S.sealed = true;
    S.budgetUsed = p.xstar >= 0 ? 1 : 0;
    S.stageDone = true; S.autoDelay = 0.85;
    refresh();
    return true;
  }

  function nextStage() {
    if (S.mode !== 'episodes') return;
    if (!S.scene || S.error) return;
    if (S.cf) { debounceToast('事后反事实回放中：请先退出反事实', 1800); return; }
    if (S.anim && !S.anim.done) { debounceToast('动画进行中：请等待完成，或暂停后单步', 1600); return; }
    if (S.stage === 0) enterStage(1);
    else if (S.stage === 1) enterStage(2);
    else if (S.stage === 2) {
      if (!S.sealed) seal();
      else enterStage(3);
    }
    else if (S.stage === 3) enterStage(4);
    else if (S.stage === 4) enterStage(5);
    else if (S.stage === 5) enterStage(6);
  }

  function finishAnim() {
    if (S.anim && !S.anim.done) { completeAnim(); refresh(); }
  }

  /* ================================================================ counterfactual branches */
  function chosenPoseAtEnd() {
    if (!S.scene || S.scene.kind !== 'episode') return;
    var p = S.scene.public, t = S.scene.truth;
    S.pins = historyPins();
    if (p.xstar >= 0) { S.zSeen = true; S.pins.push({ value: p.probe.z, label: '试探 z = ' + fmt(p.probe.z, 4) + ' m', color: '#ffc07a' }); }
    S.y3Seen = true; S.pins.push({ value: p.y3, label: '复验 y₃ = ' + fmt(p.y3, 4) + ' m', color: '#ffc07a' });
    if (p.executed) {
      var shotT = PH.shot(t.task_m, t.task_mu, t.terminal_e, p.J, C.TERM_WALL, false);
      S.terminalResult = PH.terminal(t.task_m, t.task_mu, t.terminal_e, p.J, t.goal_phys);
      S.pose = { xTrue: shotT.pos(C.TERM_TIME), kind: 'terminal' };
      S.lastHit = S.terminalResult.ok;
    } else {
      var shotR = PH.shot(C.M0, t.mu_ref, t.e_true, C.J0, C.L0, false);
      S.terminalResult = null; S.lastHit = false; S.pose = { xTrue: shotR.xStop, kind: 'regular' };
    }
  }

  function exitCounterfactual() {
    if (!S.cf) return;
    S.token++; S.round++;
    S.cf = null; S.cfAction = null; S.cfBranch = null; S.cfPlaying = false; S.cfDone = false; S.cfStage = '';
    S.anim = null; S.revealed = true; S.stage = 6; S.stageDone = true; S.paused = false;
    chosenPoseAtEnd();
    refresh();
  }

  function playBranch(action) {
    if (S.mode !== 'episodes' || !S.scene || S.error || !S.revealed || S.stage !== 6) return;
    if (S.anim && !S.anim.done) { debounceToast('终局动画尚未完成', 1200); return; }
    var b = BR.branch(S.scene, action); if (!b) return;
    action = Number(action);
    S.token++; S.round++;
    S.cf = true; S.cfAction = action; S.cfBranch = b; S.cfPlaying = true; S.cfDone = false; S.cfStage = (action >= 0 ? 'probe' : 'regular');
    S.auto = false; S.paused = false; S.stage = 6; S.revealed = true; S.viewMode = 'dual'; S.stageDone = false;
    S.pins = historyPins(); S.zSeen = false; S.y3Seen = false; S.pose = null; S.lastHit = null; S.terminalResult = null;
    S.anim = null;
    var seqToken = S.token, t = S.scene.truth, p = S.scene.public;
    function alive() { return S.token === seqToken && S.cf; }
    function afterRegular(a) {
      if (!alive() || a.gen !== S.round) return;
      S.y3Seen = true;
      S.pins = historyPins();
      if (action >= 0) S.pins.push({ value: b.z, label: '试探 z = ' + fmt(b.z, 4) + ' m', color: '#ffc07a' });
      S.y3Seen = true; S.pins.push({ value: p.y3, label: '复验 y₃ = ' + fmt(p.y3, 4) + ' m', color: '#ffc07a' });
      if (b.executed) {
        S.cfStage = 'terminal';
        var shotT = PH.shot(t.task_m, t.task_mu, t.terminal_e, b.J, C.TERM_WALL, false);
        S.terminalResult = PH.terminal(t.task_m, t.task_mu, t.terminal_e, b.J, t.goal_phys);
        S.anim = startShot('terminal', shotT, {
          tag: '事后反事实 · 终局 J=' + fmt(b.J, 3) + ' N·s（不是新样本）',
          onDone: function (a2) {
            if (!alive() || a2.gen !== S.round) return;
            S.cfPlaying = false; S.cfDone = true; S.cfStage = 'done';
            S.lastHit = S.terminalResult.ok; S.stageDone = true;
            S.pose = { xTrue: shotT.pos(C.TERM_TIME), kind: 'terminal' };
            refresh();
          }
        });
      } else {
        S.cfPlaying = false; S.cfDone = true; S.cfStage = 'done'; S.lastHit = false; S.stageDone = true;
        awaitPoseRegular();
      }
      refresh();
    }
    function awaitPoseRegular() {
      var shotR = PH.shot(C.M0, t.mu_ref, t.e_true, C.J0, C.L0, false);
      S.pose = { xTrue: shotR.xStop, kind: 'regular' };
    }
    function startRegular() {
      if (!alive()) return;
      S.cfStage = 'regular';
      var shotR = PH.shot(C.M0, t.mu_ref, t.e_true, C.J0, C.L0, false);
      S.anim = startShot('regular', shotR, {
        tag: '事后反事实 · 常规复验 J=3.3（不是新样本）',
        onDone: afterRegular
      });
      refresh();
    }
    if (action >= 0) {
      var shotP = PH.shot(C.M0, t.mu_ref, t.e_true, b.probe_J, Infinity, true);
      S.anim = startShot('probe', shotP, {
        tag: '事后反事实 · 试探 x=' + fmt(b.x, 3) + ' m（不是新样本）',
        onDone: function (a) {
          if (!alive() || a.gen !== S.round) return;
          S.zSeen = true;
          S.pins = historyPins(); S.pins.push({ value: b.z, label: '试探 z = ' + fmt(b.z, 4) + ' m', color: '#ffc07a' });
          S.pose = { xTrue: shotP.xStop, kind: 'probe' };
          startRegular();
        }
      });
    } else {
      startRegular();
    }
    refresh();
  }

  /* ================================================================ fixture + manual modes */
  function fireFixture(shotType) {
    if (S.mode !== 'fixture' || !S.scene || S.scene.kind !== 'fixture_fb' || S.error) return;
    var fx = S.scene.fixture, key = S.fixtureWorld, w = fx.worlds[key];
    var free = shotType === 'free';
    var J = free ? fx.J_anchor : C.J0;
    var shot = PH.shot(C.M0, w.mu_ref, w.e_true, J, free ? Infinity : C.L0, free);
    S.fixtureShot = shotType; S.fixtureBaffle = !free; S.fixtureResult = null; S.paused = false;
    S.anim = null; S.round++;
    var gen = S.round;
    S.fixtureBadge = (free ? 'HW-06 配对 · 自由读数' : 'HW-06 配对 · 常规读数') + ' · 世界 ' + key;
    S.anim = startShot(free ? 'fixFree' : 'fixRegular', shot, {
      tag: S.fixtureBadge + ' · J=' + fmt(J, 4) + ' N·s',
      onDone: function (a) {
        if (a.gen !== gen) return;
        var y = w.a + w.s * shot.xStop;
        var expected = free ? fx.FB['free_reading_' + key] : fx.FB['regular_reading_' + key];
        S.fixtureResult = { world: key, shot: shotType, xStop: shot.xStop, y: y, expected: expected, err: Math.abs(y - expected) };
        S.pins = [{ value: y, label: (free ? '自由读数' : '常规读数') + ' y = ' + fmt(y, 6) + ' m', color: free ? '#7ff0e2' : '#ffc07a', bg: 'rgba(6,13,17,0.92)' }];
        S.pose = { xTrue: shot.xStop, kind: shotType };
        refresh();
      }
    });
    S.pins = []; refresh();
  }

  function fireManual() {
    if (S.mode !== 'manual' || !S.scene || S.error) return;
    var fx = S.scene.fixture.four_causes;
    var cause = S.manual.cause, xi = S.manual.xIdx, x = C.X_PROBES[xi];
    var w = fx.worlds[cause];
    var J = PH.probeImpulse(x);
    var shot = PH.shot(C.M0, w.mu, w.e, J, Infinity, true);
    S.paused = false; S.fixtureBaffle = false; S.manualResult = null; S.anim = null; S.round++;
    var gen = S.round;
    S.fixtureBadge = '手动试探 · 原因 ' + cause + ' · x=' + fmt(x, 3) + ' m';
    S.anim = startShot('manual', shot, {
      tag: '手动试探 · 教学演示（不计入样本）· ' + cause + ' · x=' + fmt(x, 3) + ' m',
      onDone: function (a) {
        if (a.gen !== gen) return;
        var y = w.a + w.s * shot.xStop;
        var pred = fx.probe_pred[cause][xi];
        S.manualResult = { cause: cause, xi: xi, x: x, xStop: shot.xStop, y: y, pred: pred, err: Math.abs(y - pred) };
        S.pins = [{ value: y, label: '预测读数 y = ' + fmt(y, 4) + ' m（无噪声）', color: '#ffc07a', bg: 'rgba(24,16,7,0.9)' }];
        S.pose = { xTrue: shot.xStop, kind: 'manual' };
        refresh();
      }
    });
    S.pins = []; refresh();
  }

  /* ================================================================ frame builder + draw */
  function currentEpisodePose() {
    if (S.anim && S.anim.shot) {
      var kind = S.anim.kind;
      if (kind === 'probe' || kind === 'regular' || kind === 'terminal') {
        return { xTrue: S.anim.shot.pos(Math.min(S.anim.t, S.anim.endT)), kind: kind };
      }
    }
    if (S.pose) return S.pose;
    return null;
  }

  function episodeFrame() {
    var sc = S.scene;
    var frame = { dual: false, camA: 0, camS: 1, xTrue: null, baffle: null, target: null, sealBand: null, pins: S.pins.slice(), labels: [], badge: null, badgeColor: null, tol: C.TOL };
    if (!sc || sc.kind !== 'episode' || S.error) return frame;
    var p = sc.public, t = sc.truth;
    frame.dual = !!S.revealed;
    frame.camA = t.a_true; frame.camS = t.s_true;
    var pose = currentEpisodePose();
    if (pose && S.stage >= 3) frame.xTrue = pose.xTrue;
    var shotKind = (S.anim && S.anim.shot) ? S.anim.kind : (pose ? pose.kind : null);
    // baffle
    if (S.revealed || S.stage >= 3) {
      var wall = (S.stage === 6 || shotKind === 'terminal') ? C.TERM_WALL : C.L0;
      var bkind = (S.stage === 6 || shotKind === 'terminal') ? 'terminal' : 'regular';
      if (shotKind === 'probe' && S.stage !== 6) {
        frame.baffle = null;
      } else if (S.stage === 3 && S.anim === null && p.xstar < 0) {
        frame.baffle = { xTrue: C.L0, sensorX: t.a_true + t.s_true * C.L0, kind: 'regular' };
      } else {
        frame.baffle = { xTrue: wall, sensorX: t.a_true + t.s_true * wall, kind: bkind };
      }
    } else {
      frame.baffle = { xTrue: C.L0, sensorX: t.a_true + t.s_true * C.L0, kind: 'regular' };
    }
    // target zones (workpiece is revealed only after seal; physical goal only after reveal)
    if (S.stage >= 6) {
      frame.target = { physGoal: t.goal_phys, sensorGoal: p.workpiece.goal_cam, tol: C.TOL };
    } else if (S.sealed && S.stage >= 2) {
      frame.target = { physGoal: null, sensorGoal: p.workpiece.goal_cam, tol: C.TOL };
    }
    // seal band
    if (S.sealed && S.stage >= 2) {
      if (S.cf && S.cfBranch) frame.sealBand = { lo: S.cfBranch.seal_lo, hi: S.cfBranch.seal_hi };
      else frame.sealBand = { lo: p.seal.lo, hi: p.seal.hi };
    }
    // labels
    if (S.revealed) frame.labels.push({ text: '终端墙 0.90 m', x: C.TERM_WALL, y: 0.235, z: 0.02, color: '#ffb463', fs: 10, bg: 'rgba(16,10,4,0.82)' });
    else if (frame.baffle) frame.labels.push({ text: '挡板 0.55 m', x: t.a_true + t.s_true * C.L0, y: 0.22, z: 0.02, color: '#9fb2bd', fs: 10 });
    if (S.anim && !S.anim.done && S.anim.tag) { frame.badge = S.anim.kind === 'probe' || S.anim.kind === 'regular' || S.anim.kind === 'terminal' ? (S.anim.kind === 'terminal' ? '终局工件执行中' : (S.anim.kind === 'probe' ? '试探执行中' : '常规碰撞复验中')) : null; frame.badgeColor = S.anim.kind === 'terminal' ? '#ffb463' : '#7ff0e2'; }
    if (S.cf && S.cfPlaying) { frame.badge = '事后反事实模拟 · 不是新样本'; frame.badgeColor = '#ffb463'; }
    return frame;
  }

  function teachingWorld() {
    if (!S.scene || S.scene.kind !== 'fixture_fb') return null;
    if (S.mode === 'manual') return S.scene.fixture.four_causes.worlds[S.manual.cause];
    return S.scene.fixture.worlds[S.fixtureWorld];
  }
  function teachingFrame() {
    var frame = { dual: true, camA: 0, camS: 1, xTrue: null, baffle: null, target: null, sealBand: null, pins: (S.pins || []).slice(), labels: [], badge: null, badgeColor: null, tol: C.TOL };
    var w = teachingWorld(); if (!w) return frame;
    frame.camA = w.a; frame.camS = w.s;
    var pose = null;
    if (S.anim && S.anim.shot) pose = S.anim.shot.pos(Math.min(S.anim.t, S.anim.endT));
    else if (S.pose) pose = S.pose.xTrue;
    if (pose !== null && pose !== undefined) frame.xTrue = pose;
    if (S.fixtureBaffle) frame.baffle = { xTrue: C.L0, sensorX: w.a + w.s * C.L0, kind: 'regular' };
    frame.badge = S.mode === 'fixture' ? '教学夹具 · HW-06 精确配对 · 真值可见' : '手动试探 · 教学演示 · 不计入样本';
    frame.badgeColor = S.mode === 'fixture' ? '#ffc07a' : '#ffb463';
    return frame;
  }

  function drawFrame() {
    if (!S.renderer) return;
    var frame = S.mode === 'episodes' ? episodeFrame() : teachingFrame();
    S.renderer.render(frame);
    S.lastFrame = frame;
  }

  /* ================================================================ UI: chrome */
  function updateChrome() {
    var tabs = $('tabs').children;
    for (var i = 0; i < tabs.length; i++) tabs[i].classList.toggle('on', tabs[i].getAttribute('data-mode') === S.mode);
    var mb = $('modeBadge'), bb = $('budgetBadge');
    if (S.mode === 'episodes') {
      mb.textContent = (BR.text && BR.text.mode_badge) || '冻结策略回放'; mb.className = 'badge accent';
      bb.style.display = ''; bb.textContent = '预算 ' + (S.budgetTotal - S.budgetUsed) + '/' + S.budgetTotal + ' 剩余';
      if (S.budgetUsed > 0) bb.className = 'badge budget';
      else bb.className = 'badge budget';
      bb.textContent = S.budgetUsed > 0 ? '试探预算 已用 ' + S.budgetUsed + '/' + S.budgetTotal : '试探预算 1/1（未用）';
      $('stages').classList.remove('hidden');
    } else if (S.mode === 'fixture') {
      mb.textContent = '教学夹具 · HW-06 配对（真值可见）'; mb.className = 'badge accent';
      bb.style.display = 'none'; $('stages').classList.add('hidden');
    } else {
      mb.textContent = (BR.text && BR.text.manual_badge) || '手动试探 · 教学演示，不计入样本'; mb.className = 'badge budget';
      bb.style.display = 'none'; $('stages').classList.add('hidden');
    }
    var sel = S.renderer ? S.renderer.kind : 'webgl2';
    if (S.mode === 'episodes') {
      var dual = S.revealed;
      var vb = $('viewBadge');
      vb.textContent = dual ? '双轨真值视图（事后）' : '虚拟传感器视图';
      vb.className = 'vtag' + (dual ? ' dual' : '');
      var pv = (S.scene && S.scene.kind === 'episode') ? S.scene.public : null;
      var bandNote = (S.sealed && S.stage >= 2 && pv) ? '　琥珀色虚线带 = 封存预测区间 [' + fmt(pv.seal.lo, 3) + ', ' + fmt(pv.seal.hi, 3) + ']' : '';
      $('viewSub').textContent = dual ? '橙色 = 真实物理位置 x　青色 = 传感器坐标 y = a + s·x' + bandNote : '揭示前只显示虚拟传感器坐标 y；真实刻度、隐藏参数与未来读数不显示' + bandNote;
    } else {
      $('viewBadge').textContent = '教学双轨视图 · 真值可见'; $('viewBadge').className = 'vtag fixture';
      $('viewSub').textContent = S.mode === 'fixture' ? '自由读数配对：F 与 B 的读数同为 0.392857 m' : '四因同史夹具 · 无噪声预测均值 · 不调用策略';
    }
    // picker
    var pk = $('scenePick'); var html = '';
    if (S.mode === 'episodes') {
      BR.list().filter(function (x) { return x.kind === 'episode'; }).forEach(function (x) {
        html += '<button class="pick' + (x.id === S.sceneId ? ' on' : '') + '" data-act="pick" data-id="' + esc(x.id) + '">' + esc(x.label) + '</button>';
      });
    } else if (S.mode === 'fixture') {
      html = '<span class="pill amber">HW-06 配对 · 四因同史</span>';
    } else {
      html = '<span class="pill amber">教学演示 · 不计入样本</span>';
    }
    pk.innerHTML = html;
    // stage ribbon
    if (S.mode === 'episodes') {
      var ol = $('stages'); var sh = '';
      for (var k = 0; k < 7; k++) {
        var cls = (S.stage === k) ? 'cur' : (S.stage > k ? 'done' : '');
        sh += '<li class="' + cls + '"><span class="num">' + (k + 1) + '</span><span class="lab">' + esc(STAGE_NAMES[k]) + '</span></li>';
      }
      ol.innerHTML = sh;
    }
  }

  /* ================================================================ UI: readouts + controls */
  function renderReadouts() {
    var el = $('readouts'), h = '';
    if (S.mode === 'episodes') {
      var p = S.scene && S.scene.public;
      var valid = p && !S.error;
      var y1 = valid && S.stage >= 1 ? fmt(p.anonymous_history.y1, 4) : '—';
      var y2 = valid && S.stage >= 1 ? fmt(p.anonymous_history.y2, 4) : '—';
      var zSeen = S.zSeen && (S.cf ? (S.cfAction >= 0) : (p && p.xstar >= 0));
      var zVal = zSeen ? fmt(S.cf ? (S.cfBranch ? S.cfBranch.z : null) : p.probe.z, 4) : ((valid && S.stage >= 3 && p.xstar < 0 && !S.cf) ? '跳过' : '—');
      var y3Val = (S.mode === 'episodes' && (S.y3Seen)) ? fmt(p ? p.y3 : null, 4) : '—';
      var resTxt = '—', resCls = '';
      if (valid && S.stage >= 6) {
        if (!S.stageDone) resTxt = (S.cf ? (S.cfBranch && S.cfBranch.executed) : p.executed) ? '执行中…' : '—';
        else {
          var hit = S.cf ? S.lastHit : p.hit;
          resTxt = hit ? '命中' : '未命中'; resCls = hit ? 'green' : 'red';
        }
      }
      h += ro('y₁ 历史', y1, S.stage >= 1 && valid ? 'teal' : 'hidden');
      h += ro('y₂ 历史', y2, S.stage >= 1 && valid ? 'teal' : 'hidden');
      h += ro('试探 z', zVal, zSeen ? 'amber' : 'hidden');
      h += ro('复验 y₃', y3Val, S.y3Seen && valid ? 'amber' : 'hidden');
      h += ro('终局工件', resTxt, resCls || (S.stage >= 6 ? '' : 'hidden'));
    } else if (S.mode === 'fixture') {
      var w = teachingWorld() || {};
      h += ro('当前世界', S.fixtureWorld + ' · ' + (S.fixtureWorld === 'F' ? 'μ=0.35' : '相机平移'), 'teal');
      h += ro('本次发射', S.fixtureShot ? (S.fixtureShot === 'free' ? '自由 J=1.6425' : '常规 J=3.3') : '待发射', S.fixtureShot ? 'amber' : 'hidden');
      var fr = S.fixtureResult;
      h += ro('物理止点 x', fr ? fmt(fr.xStop, 6) + ' m' : '—', fr ? 'amber' : 'hidden');
      h += ro('传感器读数 y', fr ? fmt(fr.y, 6) + ' m' : '—', fr ? 'teal' : 'hidden');
      h += ro('夹具核对', fr ? '|Δ| = ' + fr.err.toExponential(1) + ' m' : '—', fr ? (fr.err < 1e-3 ? 'green' : 'red') : 'hidden');
    } else {
      var cu = S.manual.cause, xi = S.manual.xIdx, x = C.X_PROBES[xi];
      h += ro('原因', cu, 'teal');
      h += ro('名义试探 x', fmt(x, 3) + ' m', 'amber');
      var mr = S.manualResult;
      h += ro('物理止点', mr ? fmt(mr.xStop, 4) + ' m' : '—', mr ? 'amber' : 'hidden');
      h += ro('预测读数 y', mr ? fmt(mr.y, 4) + ' m' : '—', mr ? 'teal' : 'hidden');
      h += ro('与夹具预测差', mr ? mr.err.toExponential(1) + ' m' : '—', mr ? (mr.err < 1e-3 ? 'green' : 'red') : 'hidden');
    }
    el.innerHTML = h;
  }
  function ro(k, v, cls) { return '<div class="ro ' + (cls || '') + '"><span class="k">' + esc(k) + '</span><span class="v">' + esc(v) + '</span></div>'; }

  function buildControls() {
    var el = $('controls'), h = '';
    if (S.mode === 'episodes') {
      h = '<button class="cta" data-act="auto" id="btnAuto">▶ 自动播放</button>' +
        '<button data-act="next" id="btnNext">下一步 →</button>' +
        '<button data-act="pause" id="btnPause">暂停</button>' +
        '<button data-act="step" id="btnStep">单步 +1/30 s</button>' +
        '<button data-act="reset" id="btnReset">重置本场</button>' +
        '<span class="spacer"></span><span class="sim" id="simTime">t = 0.000 s</span>';
    } else if (S.mode === 'fixture') {
      h = '<span class="sim">世界</span>' +
        '<button data-act="fixWorld" data-w="F" id="fixWF">F · 参考摩擦 μ=0.35</button>' +
        '<button data-act="fixWorld" data-w="B" id="fixWB">B · 相机平移 b=−0.1571</button>' +
        '<button class="cta" data-act="fixFire" data-shot="free" id="fixFree">自由读数 J=1.6425</button>' +
        '<button data-act="fixFire" data-shot="regular" id="fixReg">常规读数 J=3.3</button>' +
        '<span class="spacer"></span><button data-act="reset" id="btnReset">重置</button>';
    } else {
      var causes = ['W', 'S', 'B', 'F'];
      h = '<span class="sim">原因</span>';
      causes.forEach(function (c) {
        h += '<button data-act="manCause" data-c="' + c + '" id="manC' + c + '">' +
          (c === 'W' ? 'W 挡板' : c === 'S' ? 'S 缩放' : c === 'B' ? 'B 平移' : 'F 摩擦') + '</button>';
      });
      h += '<span class="spacer"></span><span class="sim">试探点</span>';
      for (var i = 0; i < 5; i++) h += '<button data-act="manX" data-x="' + i + '" id="manX' + i + '">' + fmt(C.X_PROBES[i], 3) + '</button>';
      h += '<button class="cta" data-act="manFire" id="manFire">发射手动试探</button><button data-act="reset" id="btnReset">重置</button>';
    }
    el.innerHTML = h;
  }

  function syncControls() {
    if (S.mode === 'episodes') {
      var a = $('btnAuto'), nx = $('btnNext'), pa = $('btnPause'), st = $('btnStep');
      if (!a) return;
      var fail = !!(S.error || !S.scene);
      a.disabled = fail || !!S.cf || S.stage >= 6;
      a.textContent = S.auto ? '◼ 停止自动' : '▶ 自动播放';
      a.className = S.auto ? 'warm' : 'cta';
      var animating = !!(S.anim && !S.anim.done);
      nx.disabled = fail || !!S.cf || animating || S.stage >= 6;
      var p = S.scene && S.scene.public;
      var nxLabel = '下一步 →';
      if (S.stage === 2) nxLabel = !S.sealed ? '封存选择 →' : (p && p.xstar >= 0 ? '执行试探 →' : '跳过并复验 →');
      else if (S.stage === 0) nxLabel = '展示两次观测 →';
      else if (S.stage === 1) nxLabel = '进入封存前检查 →';
      else if (S.stage === 3) nxLabel = '常规碰撞复验 →';
      else if (S.stage === 4) nxLabel = '判定 →';
      else if (S.stage === 5) nxLabel = '揭示真值与结果 →';
      else if (S.stage === 6) nxLabel = S.cf ? '事后反事实' : '已揭示';
      nx.textContent = nxLabel;
      var animateTarget = !!S.cf ? (S.cfPlaying) : animating;
      pa.disabled = fail || !(animating || (S.cf && S.cfPlaying));
      pa.textContent = S.paused ? '继续' : '暂停';
      pa.className = S.paused ? 'cta' : '';
      st.disabled = fail;
      var simEl = $('simTime');
      if (simEl) {
        if (S.anim && S.anim.shot) simEl.textContent = 't = ' + fmt(Math.min(S.anim.t, S.anim.endT), 3) + ' s' + (S.anim.done ? ' · 停' : (S.paused ? ' · 暂停' : ''));
        else simEl.textContent = 't = 0.000 s';
      }
    } else if (S.mode === 'fixture') {
      var f = $('fixWF'), b = $('fixWB');
      if (f) f.className = S.fixtureWorld === 'F' ? 'cta' : '';
      if (b) b.className = S.fixtureWorld === 'B' ? 'warm' : '';
      if ($('fixFree')) $('fixFree').disabled = !!(S.anim && !S.anim.done);
      if ($('fixReg')) $('fixReg').disabled = !!(S.anim && !S.anim.done);
    } else {
      ['W', 'S', 'B', 'F'].forEach(function (c) {
        var e = $('manC' + c); if (e) e.className = S.manual.cause === c ? 'cta' : '';
      });
      for (var i = 0; i < 5; i++) {
        var b2 = $('manX' + i); if (b2) b2.className = S.manual.xIdx === i ? 'warm' : '';
      }
      if ($('manFire')) $('manFire').disabled = !!(S.anim && !S.anim.done);
    }
  }

  function updateStageNote() {
    var el = $('stageNote'); if (!el) return;
    if (S.error) { el.innerHTML = '<span class="red">场景数据无效：回放已停用。请改选其他案例或重置。</span>'; return; }
    if (S.mode === 'fixture') {
      el.innerHTML = '教学夹具只演示“读数相同”与四因同史预测，<b>不含策略选择、不计分</b>；' +
        (S.fixtureResult ? '当前发射：' + (S.fixtureResult.shot === 'free' ? '自由读数' : '常规读数') + ' y=' + fmt(S.fixtureResult.y, 6) + ' m（冻结夹具 ' + fmt(S.fixtureResult.expected, 6) + ' m，|Δ|=' + S.fixtureResult.err.toExponential(1) + ' m）。' : '选择世界 F/B 后点击发射；自由读数 F 与 B 应同为 0.392857 m。');
      return;
    }
    if (S.mode === 'manual') {
      el.innerHTML = '<span class="amber">手动试探 · 教学演示，不计入样本</span>：用四因同史夹具的真实参数做无噪声自由滑行；' +
        (S.manualResult ? '物理止点 ' + fmt(S.manualResult.xStop, 4) + ' m，传感器预测读数 ' + fmt(S.manualResult.y, 4) + ' m（夹具预测 ' + fmt(S.manualResult.pred, 4) + ' m）。' : '选择原因与试探点后发射。此模式不调用策略，也不产生样本。');
      return;
    }
    if (!S.scene || S.scene.kind !== 'episode') { el.textContent = ''; return; }
    var p = S.scene.public, txt = '';
    if (S.stage === 0) txt = '裁判已设定隐藏世界并锁定条件；策略尚未收到任何新读数。';
    else if (S.stage === 1) txt = '已展示两次匿名常规读数；下一步进入<b>封存前检查</b>：列出 5 个候选位置的预测区间与 D / Q 两列，预算 1/1。';
    else if (S.stage === 2 && !S.sealed) txt = '封存前：候选读数范围、D/Q 两列与预算 1/1 已显示；按「封存选择」锁定 AI 决定（封存后不可改）。';
    else if (S.stage === 2 && S.sealed) txt = 'AI 已封存：' + (p.xstar < 0 ? '<b>跳过</b>（不消耗预算）' : '试探 x=' + fmt(p.probe.x, 3) + ' m（消耗 1/1）') + '，并封存下一次常规碰撞的预测区间 [' + fmt(p.seal.lo, 3) + ', ' + fmt(p.seal.hi, 3) + ']。';
    else if (S.stage === 3) {
      if (p.xstar < 0) txt = '已跳过试探：<b>预算不消耗</b>（1/1）；直接等待常规碰撞复验。';
      else txt = S.zSeen ? '试探完成：读数 z=' + fmt(p.probe.z, 4) + ' m。预算已用 1/1；封存预测不变，等待独立复验。' : '正在执行封存的一次自由试探（x=' + fmt(p.probe.x, 3) + ' m，J=' + fmt(p.probe.J, 4) + ' N·s；无挡板）。';
    } else if (S.stage === 4) txt = S.y3Seen ? '独立常规复验完成：y₃=' + fmt(p.y3, 4) + ' m，封存区间 [' + fmt(p.seal.lo, 3) + ', ' + fmt(p.seal.hi, 3) + '] → ' + (p.y3 >= p.seal.lo && p.y3 <= p.seal.hi ? '<b>在区间内</b>' : '<span class="amber">区间落空</span>') + '。' : '正在执行独立常规碰撞复验（J=3.3 N·s，挡板 0.55 m）。';
    else if (S.stage === 5) txt = p.executed ? '判定：<b>执行</b>（T=' + fmt(p.T, 3) + ' ≤ τ=' + fmt(p.threshold, 3) + '，未报警）→ 终局工件冲量 J=' + fmt(p.J, 3) + ' N·s。' : '判定：<b>暂停</b>（' + esc(PAUSE_CN[p.pause_reason] || p.pause_reason) + '）；计未命中，工件不执行。';
    else if (S.stage === 6) {
      if (S.cf) txt = '<span class="amber">事后反事实模拟（不是新样本）</span>：共同世界与预采噪声下重放另一动作；正式回合的判定不变。';
      else if (!S.stageDone) txt = '揭示真值并切换双轨视图；正在执行终局工件（墙 0.90 m，评分时刻 t=1.40 s）。';
      else txt = p.executed ? '真值已公开：终局工件 ' + (p.hit ? '<b>命中</b>' : '<span class="red">未命中</span>') + '。可在右栏“事后反事实”回放其他试探（不是新样本）。' : '真值已公开：本回合<b>暂停未执行</b>（计未命中）；可在右栏回放其他试探的事后反事实。';
    }
    el.innerHTML = txt;
  }

  /* ================================================================ UI: left / right panels */
  function card(title, tagHtml, body, cls) {
    return '<div class="card ' + (cls || '') + '"><h3>' + title + (tagHtml ? ' ' + tagHtml : '') + '</h3>' + body + '</div>';
  }
  function pill(text, cls) { return '<span class="pill' + (cls ? ' ' + cls : '') + '">' + text + '</span>'; }

  function reasons(seal) {
    var m = seal.motivation, xD = seal.xD, xQ = seal.xQ;
    if (seal.severe) return '前史已严重失配（存在空集）→ 直接跳过，保留判断并走常规复验。';
    if (seal.xstar < 0) return '所有候选的 U ≤ 0（机会成本 0.015 高于期望收益）→ 跳过，不消耗预算。';
    if (m === '目标一致') return 'x_D = x_Q = ' + xD + '：辨识与反证两种价值指向同一位置。';
    if (m === '辨识') return 'x* = x_D（' + xD + '）：相对辨识价值占优，放弃 x_Q（' + xQ + '）。';
    if (m === '质疑') return 'x* = x_Q（' + xQ + '）：相对辨识价值 D 几乎不随位置变化（a(H) 偏高、w 增大），绝对拟合差驱动反证；放弃 x_D（' + xD + '）。';
    if (m === '折中') return 'x* 既非 x_D（' + xD + '）也非 x_Q（' + xQ + '）：两项价值加权后的折中位置。';
    return '两列在首选处几乎没有差异。';
  }

  function evidenceHtml(seal) {
    var xs = seal.xstar;
    var prior = 'a(H₀) = ' + fmt(seal.a0, 3) + ' → w = clip((a−0.75)/1.5, 0, 1) = <b>' + fmt(seal.w, 3) + '</b>　U(x) = (1−w)·D(x) + w·Q(x) − ' + fmt(seal.probeCost, 3);
    var chosen = '';
    if (xs >= 0) chosen = '所选 x*=' + xs + '（x=' + fmt(seal.x, 3) + ' m）：D=' + fmt(seal.D_full[xs], 4) + '，Q=' + fmt(seal.Q_full[xs], 4) + '，U=' + fmt(seal.U_full[xs], 4) + '。';
    else chosen = '跳过：最大 U = ' + fmt(seal.maxU, 4) + ' ≤ 0' + (seal.severe ? ' 且前史已严重失配' : '') + '，不消耗预算。';
    var alt = 'x_D=' + seal.xD + (seal.xstar >= 0 ? '（x=' + fmt(C.X_PROBES[seal.xD], 3) + ' m，U=' + fmt(seal.U_full[seal.xD], 4) + '）' : '') +
      '；x_Q=' + seal.xQ + '。被放弃的最佳替代按两列分别看：';
    var bestD = 'x_D=' + seal.xD + ' 的 D=' + fmt(seal.D_full[seal.xD], 4) + '（U=' + fmt(seal.U_full[seal.xD], 4) + '）';
    var bestQ = 'x_Q=' + seal.xQ + ' 的 Q=' + fmt(seal.Q_full[seal.xQ], 4) + '（U=' + fmt(seal.U_full[seal.xQ], 4) + '）';
    var gap = '两者效用差 gap = ' + fmt(seal.gap, 4) + (seal.contested ? ' > 1e-6，记为<b>有争议</b>回合。' : '（≤ 1e-6 或同点，不记为有争议）。');
    return '<p>' + prior + '</p><p>' + chosen + '</p><p>' + bestD + '；' + bestQ + '。' + gap + '</p><p>' + reasons(seal) + '</p>';
  }

  function refuteHtml(seal, p) {
    var xs = seal.xstar, li = '';
    li += '<li><b>封存预测</b>：下一次常规碰撞读数 y₃ 应在 [' + fmt(seal.seal.lo, 3) + ', ' + fmt(seal.seal.hi, 3) + '] m（均值 ' + fmt(seal.seal.mean, 3) + '，95% 预测区间）。y₃ 落空 → 区间失配：撤销暂定 MAP 解释，保留其余后验（若报警则改为整库暂停）。</li>';
    li += '<li><b>整库报警</b>：T = max(a₀' + (xs >= 0 ? ', a₁' : '') + ', a₂) 超过校准阈值 τ = ' + fmt(seal.threshold, 3) + ' → 暂停并拒绝执行终局工件。</li>';
    if (xs >= 0) {
      var r = p.pred_ranges[xs];
      li += '<li><b>本次试探</b>：x=' + fmt(r.x, 3) + ' m 的 H₀ 预测读数范围 [' + fmt(r.lo, 3) + ', ' + fmt(r.hi, 3) + ']；z 落在范围外会让库内解释更意外，推高 a₁。</li>';
    } else {
      li += '<li><b>跳过</b>：没有试探读数；仍以 H₀ 封存区间接受常规复验，若 T 超阈值或区间失配则修正/暂停。</li>';
    }
    li += '<li><b>边界</b>：Q 为 [-0.40, 0.40] m 残差窗口的几何敏感度，不是未知故障概率；阈值与 w 均为设计选择，不是贝叶斯最优。</li>';
    return '<ul class="refute">' + li + '</ul>';
  }

  function renderLeftEpisode() {
    var el = $('leftBody');
    if (S.error) { el.innerHTML = '<div class="errState"><h3>场景数据无效</h3>' + S.error.map(function (x) { return '• ' + esc(x); }).join('<br>') + '<p class="note">已停用本场回放；请重选案例或重置。</p></div>'; return; }
    var sc = S.scene, p = sc.public, seal = BR.sealed(sc), h = '';
    h += card('隐藏条件已锁定', '<span class="tag">接口隔离</span>',
      '<p>裁判设世界并锁定组别、物理参数、相机变换、工件真值与未来读数；策略只接收匿名标量读数、物理常数与剩余预算。</p>' +
      '<div class="pillrow">' + pill('输入：标量') + pill('一维动力学') + pill('真值未揭示') + pill('预算 1/1', 'amber') + '</div>', 'locked');
    if (S.stage < 1) {
      h += '<div class="emptyHint">尚未展示两次观测。<br>点击「展示两次观测 →」或「自动播放」开始。</div>';
    } else {
      var hist = BR.history(sc);
      h += card('两次常规碰撞观测', '<span class="tag teal">匿名历史 H₀</span>',
        '<div class="histRow">' +
        '<div class="histChip"><div class="lab"><span>y₁</span><span>第 1 次</span></div><div class="val">' + fmt(hist.y1, 4) + ' <small>m</small></div></div>' +
        '<div class="histChip"><div class="lab"><span>y₂</span><span>第 2 次</span></div><div class="val">' + fmt(hist.y2, 4) + ' <small>m</small></div></div>' +
        '</div><p class="note">J=3.3 N·s · 挡板 L=0.55 m · 独立噪声 σ=0.045 m。外观相同的两次读数无法直接分辨原因。</p>');
    }
    if (S.stage >= 2) {
      var rows = '', cands = BR.candidates(sc);
      var showU = S.sealed;
      for (var i = 0; i < cands.length; i++) {
        var c = cands[i];
        var on = S.sealed && p.xstar === i;
        var uCell = showU ? '<td>' + fmt(seal.U[i], 4) + '</td>' : '';
        rows += '<tr class="' + (on ? 'on' : '') + '"><td>' + c.x.toFixed(3) + '</td><td>[' + fmt(c.lo, 3) + ', ' + fmt(c.hi, 3) + ']</td>' +
          '<td style="color:#7ff0e2">' + fmt(c.D, 3) + '</td><td style="color:#ffc07a">' + fmt(c.Q, 3) + '</td>' + uCell + '</tr>';
      }
      var skipU = showU ? '<td>' + fmt(0, 4) + '</td>' : '';
      var skipOn = S.sealed && p.xstar < 0;
      rows += '<tr class="' + (skipOn ? 'on' : 'dim') + '"><td>跳过</td><td>不消耗预算</td><td>—</td><td>—</td>' + skipU + '</tr>';
      var head = '<tr><th>x / m</th><th>H₀ 预测读数 95% 区间</th><th>D 辨识</th><th>Q 反证</th>' + (showU ? '<th>U</th>' : '') + '</tr>';
      var tagTxt = S.sealed ? '<span class="tag teal">已封存</span>' : '<span class="tag amber">预算 1/1 未用</span>';
      h += card('封存前候选：读数范围与 D / Q 两列', tagTxt,
        '<table class="tbl">' + head + rows + '</table>' +
        '<p class="note">D：最优分类准确率的预期增量（相对辨识）；Q：残差窗口 [−0.40, 0.40] m 内预测集合未覆盖比例（反证）。' +
        (showU ? ' U = (1−w)D + wQ − ' + fmt(seal.probeCost, 3) + '；高亮为 AI 封存选择。' : ' 封存后在此增加 U 列并高亮所选。') + '</p>');
      if (S.sealed) {
        var big = p.xstar < 0 ? '<span class="val skip">跳过</span>' : '<span class="val">x* = ' + p.xstar + '　' + fmt(p.probe.x, 3) + ' <small style="font-size:11px;color:#93a7b3">m</small></span>';
        var motCls = (p.motivation === '质疑' || p.motivation === '折中') ? ' amber' : '';
        h += card('AI 封存选择', '<span class="tag teal">冻结输出</span>',
          '<div class="bigPick">' + big + '<span class="motiv' + motCls + '">' + esc(p.motivation) + '</span></div>' +
          '<div class="pillrow">' +
          pill('a(H₀)=' + fmt(seal.a0, 3)) + pill('w=' + fmt(seal.w, 3), 'teal') +
          pill('x_D=' + seal.xD) + pill('x_Q=' + seal.xQ) + pill('gap=' + fmt(seal.gap, 4)) +
          (seal.contested ? pill('有争议', 'amber') : pill('不争议')) +
          (seal.severe ? pill('前史已失配', 'red') : '') +
          '</div>' +
          '<dl class="kv" style="margin-top:6px">' +
          '<dt>封存预测 y₃</dt><dd>均值 ' + fmt(seal.seal.mean, 4) + ' · 95% [' + fmt(seal.seal.lo, 3) + ', ' + fmt(seal.seal.hi, 3) + ']</dd>' +
          '<dt>试探预算</dt><dd>' + (p.xstar >= 0 ? '封存消耗 1/1（剩余 0）' : '跳过，不消耗（剩余 1/1）') + '</dd>' +
          '<dt>校准阈值 τ</dt><dd>' + fmt(seal.threshold, 4) + '（库内 N/W/S/F 各组 95% 序统计量最大值）</dd>' +
          '</dl>');
        var wp = BR.workpiece(sc);
        h += card('独立工件（选点后揭示）', '<span class="tag">计划器输入</span>',
          '<dl class="kv">' +
          '<dt>task_m</dt><dd>' + fmt(wp.task_m, 4) + ' kg</dd>' +
          '<dt>task_mu</dt><dd>' + fmt(wp.task_mu, 4) + '</dd>' +
          '<dt>goal_cam</dt><dd>' + fmt(wp.goal_cam, 4) + ' m（传感器坐标）</dd>' +
          '</dl><p class="note">真实物理目标 goal_phys 在揭示前不显示；goal_cam = a + s·goal_phys。</p>');
      }
    }
    el.innerHTML = h;
  }

  function renderRightEpisode() {
    var el = $('rightBody'), hint = $('rightHint');
    if (S.error) { el.innerHTML = '<div class="errState"><h3>已停用</h3><p>场景校验失败，策略回放不会运行。</p></div>'; hint.textContent = '错误状态'; return; }
    var sc = S.scene, p = sc.public, seal = BR.sealed(sc), h = '';
    hint.textContent = '阶段 ' + (S.stage + 1) + ' / 7 · ' + STAGE_NAMES[clamp(S.stage, 0, 6)];
    if (S.stage === 0) {
      h += card('等待观测', '<span class="tag">裁判已锁定隐藏条件</span>',
        '<p>本回合的顺序固定：两次观测 → 封存选择 → 一次试探或跳过 → 常规复验 → 执行或暂停 → 公开真值。</p>' +
        '<p class="note">封存前不会显示未观测读数、真实刻度、隐藏参数、组名或未来轨迹。</p>');
    } else if (S.stage === 1) {
      h += card('两次观测已展示', '<span class="tag teal">H₀</span>',
        '<p>下一步进入<b>封存前检查</b>：5 个候选位置的预测读数范围、D（辨识）与 Q（反证）两列，以及预算 1/1。</p>' +
        '<p class="note">此时尚未调用任何未来读数；D/Q 只依赖 H₀ 与固定模型网格。</p>');
    } else if (S.stage === 2 && !S.sealed) {
      h += card('封存前检查', '<span class="tag amber">预算 1/1</span>',
        '<p>已显示：</p><div class="pillrow">' + pill('候选读数范围 ✓', 'teal') + pill('D 列 ✓', 'teal') + pill('Q 列 ✓', 'amber') + pill('预算 1/1 ✓', 'amber') + '</div>' +
        '<p>按「封存选择」让 AI 锁定选择与对下一次常规碰撞的预测区间。封存后不可改，重复点击不会重复扣预算。</p>' +
        '<div style="margin-top:8px"><button class="cta" data-act="seal" id="btnSeal">封存选择（AI）</button></div>');
    } else if (S.stage === 2 && S.sealed) {
      h += card('所用证据', '<span class="tag teal">封存=' + (p.xstar < 0 ? '跳过' : 'x*=' + p.xstar) + '</span>', evidenceHtml(seal));
      h += card('可反驳本次判断的条件', '<span class="tag amber">预先写定</span>', refuteHtml(seal, p));
      h += '<div class="hintBox">下一步：' + (p.xstar >= 0 ? '执行这一次自由试探（消耗 1/1 预算）' : '跳过试探（不消耗预算）') + '，随后接受独立常规碰撞复验。若复验使 T 超阈值或区间落空，判断会被暂停或局部修正。</div>' +
        '<div style="margin-top:8px"><button class="cta" data-act="next" id="btnNext2">' + (p.xstar >= 0 ? '执行试探 →' : '跳过并复验 →') + '</button></div>';
    } else if (S.stage === 3) {
      if (p.xstar < 0) {
        h += card('跳过试探', '<span class="tag">未用预算</span>',
          '<p>AI 判定跳过：<b>不消耗预算</b>（1/1 保持），不获取新读数。下一步仍执行同一次独立常规复验。</p>' +
          '<p class="note">跳过不是拒答：封存预测仍要接受 y₃ 的检验。</p>');
      } else {
        var rr = p.pred_ranges[p.xstar];
        var body = '<dl class="kv"><dt>位置 x</dt><dd>' + fmt(p.probe.x, 3) + ' m</dd><dt>冲量 J_probe</dt><dd>' + fmt(p.probe.J, 4) + ' N·s</dd><dt>模式</dt><dd>自由滑行 · 无挡板</dd></dl>';
        if (S.zSeen) {
          var inside = p.probe.z >= rr.lo && p.probe.z <= rr.hi;
          body += '<div class="bigPick"><span class="val">z = ' + fmt(p.probe.z, 4) + ' <small style="font-size:11px;color:#93a7b3">m</small></span>' +
            '<span class="motiv' + (inside ? '' : ' amber') + '">' + (inside ? '在 H₀ 预测范围内' : '超出 H₀ 预测范围') + '</span></div>' +
            '<p class="note">H₀ 对该点的预测区间 [' + fmt(rr.lo, 3) + ', ' + fmt(rr.hi, 3) + ']；已封存预测 [' + fmt(p.seal.lo, 3) + ', ' + fmt(p.seal.hi, 3) + '] 保持不变。</p>';
        } else {
          body += '<p>正在执行… 读数在自由滑行停止后显示，预算在封存时已记 1/1。</p>';
        }
        h += card('执行一次试探', '<span class="tag amber">' + (p.xstar >= 0 ? '预算 1/1 已用' : '') + '</span>', body);
      }
      h += '<div style="margin-top:8px"><button class="cta" data-act="next" id="btnNext2"' + (S.anim && !S.anim.done ? ' disabled' : '') + '>常规碰撞复验 →</button></div>';
    } else if (S.stage === 4) {
      var insideOk = p.y3 >= p.seal.lo && p.y3 <= p.seal.hi;
      var b4 = '<dl class="kv"><dt>常规冲量</dt><dd>J = 3.3 N·s · 挡板 0.55 m</dd><dt>封存区间</dt><dd>[' + fmt(p.seal.lo, 3) + ', ' + fmt(p.seal.hi, 3) + '] m</dd></dl>';
      if (S.y3Seen) {
        b4 += '<div class="bigPick"><span class="val">y₃ = ' + fmt(p.y3, 4) + ' <small style="font-size:11px;color:#93a7b3">m</small></span>' +
          '<span class="motiv' + (insideOk ? '' : ' amber') + '">' + (insideOk ? '在封存区间内' : '落空 · 区间失配') + '</span></div>' +
          '<p class="note">独立复验读数在判定前不用于拟合；封存预测保持原样。</p>';
      } else {
        b4 += '<p>正在执行独立常规碰撞复验… 读数在停止后显示，未显示前不参与任何判定。</p>';
      }
      h += card('普通碰撞复验', '<span class="tag teal">独立读数</span>', b4);
      h += '<div style="margin-top:8px"><button class="cta" data-act="next" id="btnNext2"' + (S.anim && !S.anim.done ? ' disabled' : '') + '>判定 →</button></div>';
    } else if (S.stage === 5) {
      var rc = BR.recheck(sc);
      var pausedRes = !rc.executed;
      h += card('判定：执行或暂停', '<span class="tag ' + (rc.alarm ? 'amber' : 'teal') + '">' + (rc.executed ? '执行' : '暂停') + '</span>',
        '<dl class="kv">' +
        '<dt>T = max(a₀' + (p.xstar >= 0 ? ', a₁' : '') + ', a₂)</dt><dd>' + fmt(rc.T, 4) + '</dd>' +
        '<dt>阈值 τ</dt><dd>' + fmt(rc.threshold, 4) + '</dd>' +
        '<dt>整库报警</dt><dd style="color:' + (rc.alarm ? '#ff9aa6' : '#94f0b5') + '">' + (rc.alarm ? '是（T > τ）' : '否') + '</dd>' +
        '<dt>区间失配</dt><dd>' + (rc.intervalMiss ? '是' : '否') + '</dd>' +
        '<dt>局部修正</dt><dd>' + (rc.revision ? '是（撤销暂定 MAP）' : '否') + '</dd>' +
        '<dt>动作</dt><dd style="color:' + (pausedRes ? '#ff9aa6' : '#94f0b5') + '">' + (rc.executed ? '执行终局工件' : '暂停（' + esc(PAUSE_CN[rc.pauseReason] || rc.pauseReason || '未执行') + '）') + '</dd>' +
        '<dt>MAP 解释</dt><dd>' + esc(rc.mapClass) + ' · 置信 ' + fmt(rc.conf, 3) + '</dd>' +
        '<dt>终局冲量 J</dt><dd>' + (rc.executed ? fmt(rc.J, 4) + ' N·s' : '—') + '</dd>' +
        '</dl><p class="note">T 的阈值由 N/W/S/F 库内校准集按各策略轨迹取 95% 序统计量最大值确定；B/U 不参与校准。MAP 置信度高不等于模型正确。</p>');
      if (!rc.executed) h += '<div class="hintBox">暂停也计未命中：' + esc(PAUSE_CN[rc.pauseReason] || rc.pauseReason) + '。这正是报警权的代价，评估里与命中率一起报告。</div>';
      h += '<div style="margin-top:8px"><button class="cta" data-act="next" id="btnNext2">揭示真值与结果 →</button></div>';
    } else if (S.stage === 6) {
      var t = sc.truth;
      // truth card
      var tg = '<span class="tag amber">' + esc(t.group) + ' · ' + esc(GROUP_CN[t.group] || t.group) + '</span>';
      var kv = '<dl class="kv">' +
        '<dt>类型标签</dt><dd>' + esc(sc.tag || '') + '</dd>' +
        '<dt>μ_ref</dt><dd>' + fmt(t.mu_ref, 4) + '</dd>' +
        '<dt>e_true（终端）</dt><dd>' + fmt(t.e_true, 4) + '</dd>' +
        '<dt>相机 a_cam</dt><dd>' + fmt(t.a_true, 4) + ' m</dd>' +
        '<dt>相机 s_cam</dt><dd>' + fmt(t.s_true, 4) + '</dd>' +
        '<dt>常规读数均值</dt><dd>' + fmt(t.reg_mean, 4) + ' m</dd>';
      if (t.group === 'W' || t.group === 'S' || t.group === 'G' || t.group === 'U') kv += '<dt>潜在变化 Δ</dt><dd>' + fmt(t.delta, 4) + '</dd>';
      if (t.group === 'G') kv += '<dt>瞬时跳变</dt><dd>第 ' + (t.glitch_pos + 1) + ' 次读数 ' + sgn(t.glitch_off[t.glitch_pos], 4) + ' m</dd>';
      kv += '<dt>工件 task_m</dt><dd>' + fmt(t.task_m, 4) + ' kg</dd>' +
        '<dt>工件 task_mu</dt><dd>' + fmt(t.task_mu, 4) + '</dd>' +
        '<dt>goal_phys（真）</dt><dd>' + fmt(t.goal_phys, 4) + ' m</dd>' +
        '<dt>goal_cam（示）</dt><dd>' + fmt(p.workpiece.goal_cam, 4) + ' m</dd>' +
        '</dl>';
      if (t.group === 'G') kv += '<p class="note">G 只是普通世界里的瞬时传感器跳变：观测 1 次异常，不是稳定新物理。本回合被整库报警是误报。</p>';
      if (t.group === 'B') kv += '<p class="note">B 是库外相机平移：物理轨道与 N 相同，但读数 y = a + s·x 整体偏移；库内没有平移假设。</p>';
      if (t.group === 'U') kv += '<p class="note">U 是 W+F 复合的留出机制：模型库内不含双因素，MAP 只能近似的单一解释；执行可能碰巧命中，但解释仍是错的。</p>';
      h += card('公开真值', tg, kv, 'reveal');
      // result card
      var resHtml = '';
      if (S.cf) {
        var cb = S.cfBranch;
        var actExec = cb.executed, actDone = S.cfDone, actHit = S.lastHit;
        if (!actExec) {
          resHtml = '<div class="resultBig miss">分支暂停 · 未执行</div><p>原因：' + esc(PAUSE_CN[cb.pause_reason] || cb.pause_reason || '未执行') + '。暂停计未命中。</p>' +
            '<p class="note">事后反事实分支：x=' + (S.cfAction < 0 ? '跳过' : fmt(cb.x, 3) + ' m') + '；MAP 解释 ' + esc(cb.map_class) + '（置信 ' + fmt(cb.conf, 3) + '）。正式回合结果不变。</p>';
        } else if (!actDone) {
          resHtml = '<div class="resultBig" style="color:#ffc07a">事后反事实：工件执行中…</div>' +
            '<dl class="kv"><dt>冲量 J</dt><dd>' + fmt(cb.J, 4) + ' N·s</dd><dt>目标 goal_phys</dt><dd>' + fmt(t.goal_phys, 4) + ' m</dd></dl>';
        } else {
          var trc = S.terminalResult;
          resHtml = '<div class="resultBig ' + (actHit ? 'hit' : 'miss') + '">' + (actHit ? '工件命中' : '工件未命中') + '</div>' +
            '<dl class="kv"><dt>执行冲量 J</dt><dd>' + fmt(cb.J, 4) + ' N·s</dd>' +
            (trc ? '<dt>终端止点 x(1.40 s)</dt><dd>' + fmt(trc.xEnd, 4) + ' m</dd><dt>距目标</dt><dd>' + fmt(trc.dist, 4) + ' m（容差 0.085）</dd><dt>碰墙（0.90 m）</dt><dd>' + (trc.hit ? '是，t=' + fmt(trc.shot.tHit, 3) + ' s' : '否') + '</dd>' : '') +
            '<dt>分支冻结结果</dt><dd>' + (cb.hit ? '命中' : '未命中') + '（JS 物理' + ((cb.hit === actHit) ? '一致' : '不一致') + '）</dd></dl>' +
            '<p class="note">这是事后反事实模拟，不是新样本；正式回合的命中与判定不因此改变。</p>';
        }
      } else if (!p.executed) {
        resHtml = '<div class="resultBig miss">暂停 · 未执行</div><p>原因：' + esc(PAUSE_CN[p.pause_reason] || p.pause_reason || '未执行') + '。暂停计未命中。</p>' +
          '<p class="note">真值组：' + esc(t.group) + '；MAP 解释：' + esc(p.map_class) + '（置信 ' + fmt(p.conf, 3) + '）。</p>';
      } else if (!S.stageDone) {
        resHtml = '<div class="resultBig" style="color:#ffc07a">终局执行中…</div>' +
          '<dl class="kv"><dt>冲量 J</dt><dd>' + fmt(p.J, 4) + ' N·s</dd><dt>目标 goal_phys</dt><dd>' + fmt(t.goal_phys, 4) + ' m</dd><dt>评分时刻</dt><dd>t = 1.40 s</dd></dl>';
      } else {
        var termRes = S.terminalResult;
        var hitNow = termRes ? termRes.ok : !!p.hit;
        resHtml = '<div class="resultBig ' + (hitNow ? 'hit' : 'miss') + '">' + (hitNow ? '工件命中' : '工件未命中') + '</div>' +
          '<dl class="kv">' +
          '<dt>执行冲量 J</dt><dd>' + fmt(p.J, 4) + ' N·s</dd>' +
          (termRes ? '<dt>终端止点 x(1.40 s)</dt><dd>' + fmt(termRes.xEnd, 4) + ' m</dd><dt>距目标</dt><dd>' + fmt(termRes.dist, 4) + ' m（容差 0.085）</dd><dt>碰墙（0.90 m）</dt><dd>' + (termRes.hit ? '是，t=' + fmt(termRes.shot.tHit, 3) + ' s' : '否') + '</dd>' : '') +
          '<dt>冻结记录</dt><dd>' + (p.hit ? '命中' : '未命中') + '</dd>' +
          '</dl><p class="note">执行后终局：冲量从 151 个候选（0.5–5.5 N·s）中按后验预测命中最大化选择；是否命中由真值物理在 1.40 s 评分。</p>';
      }
      h += card('工件结果', '<span class="tag ' + (p.executed && S.stageDone && (S.cf ? S.lastHit : p.hit) ? 'teal' : 'amber') + '">' + (S.cf ? '事后反事实' : '正式回合') + '</span>', resHtml);
      // counterfactual panel
      var cfBody = '<p class="note" style="margin-top:0">同一隐藏世界与预采噪声，仅更换试探动作；<b>事后模拟，不是新样本</b>，不回流推断。点击任意行回放。</p>';
      var keys = ['-1', '0', '1', '2', '3', '4'], actRows = '';
      keys.forEach(function (kk) {
        var br = BR.branch(sc, kk); if (!br) return;
        var isChosen = (Number(kk) === p.xstar);
        var active = S.cf && S.cfAction === Number(kk);
        var name = Number(kk) < 0 ? '跳过' : 'x=' + fmt(br.x, 3);
        actRows += '<tr class="clickable ' + (active ? 'on' : '') + '" data-act="playBranch" data-branch="' + kk + '">' +
          '<td>' + name + (isChosen ? ' <span style="color:#2fd3c0">●</span>' : '') + '</td>' +
          '<td>' + fmt(br.T, 2) + '</td>' +
          '<td>' + (br.alarm ? '报警' : '—') + '</td>' +
          '<td>' + (br.executed ? fmt(br.J, 2) : '暂停') + '</td>' +
          '<td style="color:' + (br.hit ? '#94f0b5' : '#93a7b3') + '">' + (br.hit ? '命中' : '未命中') + '</td></tr>';
      });
      cfBody += '<table class="tbl"><tr><th>动作</th><th>T</th><th>报警</th><th>J</th><th>工件</th></tr>' + actRows + '</table>';
      if (S.cf) {
        var b = S.cfBranch;
        cfBody += '<div class="hintBox" style="margin-top:7px">' +
          '<b>正在' + (S.cfDone ? '查看' : '回放') + '事后反事实：' + (S.cfAction < 0 ? '跳过' : 'x=' + fmt(b.x, 3) + ' m') + '</b>' +
          (S.cfAction >= 0 ? '，z=' + fmt(b.z, 4) + ' m' : '') +
          '；T=' + fmt(b.T, 3) + '，' + (b.alarm ? '报警暂停' : (b.executed ? '执行 J=' + fmt(b.J, 3) + ' → ' + (S.cfDone ? (S.lastHit ? '命中' : '未命中') : '执行中…') : '暂停')) + '。' +
          '<div style="margin-top:5px"><button class="mini" data-act="cfExit" id="btnCfExit">退出反事实 · 回到正式回合</button></div></div>';
      }
      h += card('事后反事实：换一个试探会怎样', '<span class="tag amber">不是新样本</span>', cfBody);
    }
    el.innerHTML = h;
    syncControls();
  }

  function renderLeftTeaching() {
    var el = $('leftBody'); var sc = S.scene;
    if (S.error || !sc) { el.innerHTML = '<div class="errState"><h3>教学夹具缺失</h3><p>' + esc((S.error || ['数据缺失']).join('；')) + '</p></div>'; return; }
    var fx = sc.fixture, fb = fx.FB, h = '';
    if (S.mode === 'fixture') {
      h += card('HW-06 精确配对夹具', '<span class="tag amber">真值可见 · 教学</span>',
        '<p>同一个锚点冲量 J_anchor = ' + fmt(fb.J_anchor, 6) + ' N·s 下，<b>F</b>（参考摩擦 μ=0.35）与 <b>B</b>（相机平移 b=' + fmt(fb.shift_b, 6) + ' m）的自由滑行读数都是 <b>' + fmt(fb.free_reading_F, 6) + ' m</b>。</p>' +
        '<p>但下一次常规碰撞（J=3.3 N·s，挡板 0.55 m）读数分别为 <b>+0.112355</b> 与 <b>−0.312795 m</b>：读数相同不足以识别原因。</p>' +
        '<p class="note">该配对只保证自由读数相同，不冒充两次常规前史也相同。夹具不计分，也不含策略选择。</p>');
      h += card('两个隐藏世界', '<span class="tag">采用夹具参数</span>',
        '<table class="tbl"><tr><th>世界</th><th>μ_ref</th><th>e_true</th><th>a_cam</th><th>s_cam</th></tr>' +
        '<tr class="' + (S.fixtureWorld === 'F' ? 'on' : '') + '"><td>F · 参考摩擦</td><td>' + fmt(fx.worlds.F.mu_ref, 3) + '</td><td>' + fmt(fx.worlds.F.e_true, 3) + '</td><td>' + fmt(fx.worlds.F.a, 4) + '</td><td>' + fmt(fx.worlds.F.s, 3) + '</td></tr>' +
        '<tr class="' + (S.fixtureWorld === 'B' ? 'on' : '') + '"><td>B · 相机平移</td><td>' + fmt(fx.worlds.B.mu_ref, 3) + '</td><td>' + fmt(fx.worlds.B.e_true, 3) + '</td><td>' + fmt(fx.worlds.B.a, 4) + '</td><td>' + fmt(fx.worlds.B.s, 3) + '</td></tr>' +
        '</table><p class="note">B 的平移量 b 使自由读数恰好等于 F：a + s·D_B = ' + fmt(fx.worlds.B.a + fx.worlds.B.s * PH.freeStop(1, fx.worlds.B.mu_ref, fb.J_anchor), 6) + ' m。</p>');
      h += card('四因同史夹具', '<span class="tag teal">固定历史 r*</span>',
        '<p>另设 D₀ = J²/(2m²μ₀g)，r₀ = L − e₀²(D₀ − L)，Δe = ' + fmt(fx.four_causes.delta_e, 2) + '，r* = ' + fmt(fx.four_causes.r_star, 6) + ' m（r₀ = ' + fmt(fx.four_causes.r0, 6) + ' m）。</p>' +
        '<p>W、S、B、F 四个真因被构造成给出完全相同的两次前史 r* 与相同噪声 → 策略选点必须相同；见右栏试探预测。</p>' +
        '<p class="note">参数均在协议范围内：' + (fx.four_causes.params_in_range ? '是' : '否') + '。</p>');
    } else {
      var fc = fx.four_causes;
      h += card('四因同史夹具 · 手动试探', '<span class="tag amber">教学演示 · 不计入样本</span>',
        '<p>四个真因（W 挡板 / S 相机缩放 / B 相机平移 / F 参考摩擦）被设定为产生<b>相同的两次前史 r*=' + fmt(fc.r_star, 4) + ' m</b> 与相同噪声。</p>' +
        '<p>本模式让你选一个原因和一个试探点 x 手动发射：三维场景按该原因的真实参数做<b>无噪声自由滑行</b>，右侧给出四因预测读数对比。</p>' +
        '<p class="note">手动试探不调用策略、不占预算、不计分，也不能用来推断正式样本的决策。</p>');
      h += card('四个真因的世界参数', '<span class="tag">夹具定义</span>',
        '<table class="tbl"><tr><th>原因</th><th>e</th><th>μ_ref</th><th>a_cam</th><th>s_cam</th></tr>' +
        ['W', 'S', 'B', 'F'].map(function (c) {
          var w = fc.worlds[c];
          return '<tr class="' + (S.manual.cause === c ? 'on' : '') + '"><td>' + ({ W: 'W 挡板', S: 'S 缩放', B: 'B 平移', F: 'F 摩擦' })[c] + '</td><td>' + fmt(w.e, 3) + '</td><td>' + fmt(w.mu, 3) + '</td><td>' + fmt(w.a, 4) + '</td><td>' + fmt(w.s, 3) + '</td></tr>';
        }).join('') + '</table>');
      h += card('读法', '<span class="tag teal">双轨</span>',
        '<p>橙色轨道 = 真实物理位置 x；青色轨道 = 传感器读数 y = a + s·x。相机平移/缩放只改变读数，不改变滑块的物理轨迹。</p>');
    }
    el.innerHTML = h;
  }

  function renderRightTeaching() {
    var el = $('rightBody'), hint = $('rightHint'); var sc = S.scene;
    if (S.error || !sc) { el.innerHTML = '<div class="errState"><h3>已停用</h3><p>' + esc((S.error || ['数据缺失']).join('；')) + '</p></div>'; return; }
    var fx = sc.fixture, h = '';
    if (S.mode === 'fixture') {
      hint.textContent = '教学夹具 · 真值可见；不计分';
      var fr = S.fixtureResult;
      h += card('当前发射结果', '<span class="tag ' + (fr ? 'teal' : '') + '">' + (S.fixtureWorld === 'F' ? '世界 F · μ=0.35' : '世界 B · 平移 b=−0.1571') + '</span>',
        (fr ? '<div class="bigPick"><span class="val">y = ' + fmt(fr.y, 6) + ' <small style="font-size:11px;color:#93a7b3">m</small></span>' +
          '<span class="motiv' + (fr.err < 1e-3 ? '' : ' amber') + '">' + (fr.shot === 'free' ? '自由读数' : '常规读数') + '</span></div>' +
          '<dl class="kv"><dt>物理止点 x_stop</dt><dd>' + fmt(fr.xStop, 6) + ' m</dd><dt>传感器读数 a+s·x_stop</dt><dd>' + fmt(fr.y, 6) + ' m</dd><dt>冻结夹具值</dt><dd>' + fmt(fr.expected, 6) + ' m</dd><dt>JS 与夹具误差</dt><dd>|Δ| = ' + fr.err.toExponential(3) + ' m</dd></dl>' +
          '<p class="note">' + (fr.shot === 'free' ? (S.fixtureWorld === 'B' ? 'B：物理止点 0.55 m，传感器平移 −0.157143 m → 读数 0.392857 m，与 F 相同。' : 'F：物理止点即读数 0.392857 m。') : (S.fixtureWorld === 'B' ? 'B：物理止点为负（−0.15565 m），读数再偏移 −0.157143 m。' : 'F：墙上反弹停点 0.112355 m。')) + '</p>'
          : '<p class="emptyHint">选择世界 F 或 B，点击「自由读数 J=1.6425」或「常规读数 J=3.3」。</p>'));
      var fb = fx.FB;
      h += card('配对核对表', '<span class="tag">预期值</span>',
        '<table class="tbl"><tr><th>量</th><th>F</th><th>B</th></tr>' +
        '<tr><td>自由读数 (J_anchor)</td><td>' + fmt(fb.free_reading_F, 6) + '</td><td>' + fmt(fb.free_reading_B, 6) + '</td></tr>' +
        '<tr><td>常规读数 (J=3.3)</td><td>+' + fmt(fb.regular_reading_F, 6) + '</td><td>' + fmt(fb.regular_reading_B, 6) + '</td></tr>' +
        '</table><p class="note">自由读数相同（差 0）；常规读数相差 ' + fmt(fb.regular_reading_F - fb.regular_reading_B, 6) + ' m。</p>');
      h += fourCauseCard(fx.four_causes, 2, false);
    } else {
      hint.textContent = '教学演示 · 不计入样本 · 无噪声预测均值';
      var fc = fx.four_causes;
      h += fourCauseCard(fc, S.manual.xIdx, true);
      var mr = S.manualResult;
      if (mr) {
        h += card('本次手动试探结果', '<span class="tag amber">教学演示</span>',
          '<div class="bigPick"><span class="val">y = ' + fmt(mr.y, 4) + ' <small style="font-size:11px;color:#93a7b3">m</small></span><span class="motiv amber">原因 ' + mr.cause + ' · x=' + fmt(mr.x, 3) + '</span></div>' +
          '<dl class="kv"><dt>物理止点 x_stop</dt><dd>' + fmt(mr.xStop, 4) + ' m</dd><dt>传感器读数 a+s·x_stop</dt><dd>' + fmt(mr.y, 4) + ' m</dd><dt>夹具预测均值</dt><dd>' + fmt(mr.pred, 4) + ' m</dd><dt>核对误差</dt><dd>' + mr.err.toExponential(2) + ' m</dd></dl>' +
          '<p class="note">本次只用手动选择的原因与试探点；未调用策略，也不计入任何分母。</p>');
      } else {
        h += '<div class="hintBox">在下方选择原因与试探点，点击「发射手动试探」。相机平移/缩放只移动传感器读数，不改变飞轮物理轨迹。</div>';
      }
    }
    el.innerHTML = h;
    syncControls();
  }

  function fourCauseCard(fc, xi, highlight) {
    var causes = ['W', 'S', 'B', 'F'];
    var label = { W: 'W 挡板', S: 'S 缩放', B: 'B 平移', F: 'F 摩擦' };
    var rows = '';
    var vals = causes.map(function (c) { return fc.probe_pred[c][xi]; });
    var lo = Math.min.apply(null, vals), hi = Math.max.apply(null, vals);
    causes.forEach(function (c, i) {
      var v = fc.probe_pred[c][xi];
      var w = Math.round(100 * (v - lo) / Math.max(1e-9, hi - lo) * 0.85 + 8);
      rows += '<tr class="' + (highlight && S.manual.cause === c ? 'on' : '') + '"><td>' + label[c] + '</td><td>' + fmt(v, 4) + '</td><td>' +
        '<div class="miniBar' + (i > 1 ? ' q' : '') + '" style="width:74px;display:inline-block;vertical-align:middle"><i style="width:' + clamp(w, 4, 100) + '%"></i></div></td></tr>';
    });
    return card('四因在试探点 x=' + fmt(C.X_PROBES[xi], 3) + ' m 的预测读数', '<span class="tag amber">无噪声 · 同史 r*</span>',
      '<table class="tbl"><tr><th>真因</th><th>预测 y / m</th><th>相对高低</th></tr>' + rows + '</table>' +
      '<p class="note">' + (xi === 0 ? 'x=0 时 W 与 F 仍同为 0，只能区分相机类（S/B）；' : 'x>0 时四个预测值分离：B 整体平移、S 围绕 L 缩放、F 压缩、W 保持名义值。') + ' 这些是夹具预测均值，不含噪声。</p>');
  }

  function renderPanels() {
    if (S.mode === 'episodes') { renderLeftEpisode(); renderRightEpisode(); }
    else { renderLeftTeaching(); renderRightTeaching(); }
  }

  /* ================================================================ refresh */
  function refresh() {
    S.uiSeq++;
    updateChrome();
    refreshBanner();
    renderPanels();
    renderReadouts();
    buildOrSyncControls();
    updateStageNote();
    drawFrame();
  }

  function buildOrSyncControls() {
    var el = $('controls');
    var want = S.mode;
    if (el.getAttribute('data-mode') !== want) { el.setAttribute('data-mode', want); buildControls(); }
    syncControls();
    // button in right panel shares same action; disabled state sync
    ['btnNext2'].forEach(function (id) { var b = $(id); if (b) b.disabled = !!(S.anim && !S.anim.done); });
  }

  /* ================================================================ actions */
  function doAct(act, ds) {
    if (act === 'pick') { if (S.anim && !S.anim.done) S.anim = null; loadEpisode(ds.id, 'episodes'); }
    else if (act === 'seal') { seal(); }
    else if (act === 'next') { nextStage(); }
    else if (act === 'auto') {
      if (S.mode !== 'episodes' || S.error || S.cf) return;
      S.auto = !S.auto; S.autoDelay = 0.25; if (S.auto) S.paused = false;
      if (S.auto && S.stage >= 6) { S.auto = false; debounceToast('已到揭示阶段：可点击反事实分支', 1500); }
      refresh();
    }
    else if (act === 'pause') {
      if (S.anim && !S.anim.done) { S.paused = !S.paused; refresh(); }
      else debounceToast('没有进行中的动画', 1000);
    }
    else if (act === 'step') {
      S.paused = true;
      if (S.anim && !S.anim.done) { advanceAnim(1 / 30); refresh(); }
      else { debounceToast('当前没有进行中的运动：请用「下一步」推进阶段', 1600); refresh(); }
    }
    else if (act === 'reset') {
      if (S.mode === 'episodes') loadEpisode(S.sceneId, 'episodes');
      else if (S.mode === 'fixture') { clearRound(); S.fixtureWorld = 'F'; S.fixtureShot = null; S.manualResult = null; refresh(); }
      else { clearRound(); S.manualResult = null; S.manual = { cause: S.manual.cause, xIdx: S.manual.xIdx }; refresh(); }
    }
    else if (act === 'playBranch') { playBranch(Number(ds.branch)); }
    else if (act === 'cfExit') { exitCounterfactual(); }
    else if (act === 'fixWorld') {
      if (S.mode !== 'fixture') return;
      if (S.anim && !S.anim.done) { S.anim = null; }
      S.fixtureWorld = ds.w; S.fixtureResult = null; S.pins = []; S.fixtureBaffle = false; S.fixtureShot = null; S.pose = null;
      refresh();
    }
    else if (act === 'fixFire') {
      if (S.mode === 'fixture') { if (S.anim && !S.anim.done) return; fireFixture(ds.shot); }
      else if (S.mode === 'manual') { if (S.anim && !S.anim.done) return; fireManual(); }
    }
    else if (act === 'manFire') { if (S.mode === 'manual') { if (S.anim && !S.anim.done) return; fireManual(); } }
    else if (act === 'manCause') {
      if (S.mode !== 'manual') return;
      if (S.anim && !S.anim.done) S.anim = null;
      S.manual.cause = ds.c; S.manualResult = null; S.pins = []; S.pose = null; S.fixtureBaffle = false; refresh();
    }
    else if (act === 'manX') {
      if (S.mode !== 'manual') return;
      if (S.anim && !S.anim.done) S.anim = null;
      S.manual.xIdx = Number(ds.x); S.manualResult = null; S.pins = []; S.pose = null; S.fixtureBaffle = false; refresh();
    }
  }

  function bindEvents() {
    document.addEventListener('click', function (e) {
      var t = e.target.closest ? e.target.closest('[data-act]') : null;
      if (!t) return;
      var act = t.getAttribute('data-act');
      if (t.disabled) return;
      doAct(act, t.dataset);
    });
    $('btnViewReset').addEventListener('click', function () { S.renderer.resetView(); drawFrame(); debounceToast('视角已回正', 900); });
    $('btnViewTop').addEventListener('click', function () { S.renderer.topView(); drawFrame(); debounceToast('俯视视角', 900); });
    var tabWrap = $('tabs');
    if (tabWrap) tabWrap.addEventListener('click', function (e) {
      var b = e.target.closest ? e.target.closest('button[data-mode]') : null;
      if (!b) return;
      var m = b.getAttribute('data-mode');
      if (m && m !== S.mode) setMode(m);
    });
    document.addEventListener('keydown', function (e) {
      if (e.target && (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT' || e.target.tagName === 'TEXTAREA')) return;
      if (e.code === 'Space') { e.preventDefault(); if (S.mode === 'episodes') doAct('pause', {}); }
      else if (e.code === 'ArrowRight') { if (S.mode === 'episodes') doAct('next', {}); }
      else if (e.key === 'r' || e.key === 'R') { S.renderer.resetView(); drawFrame(); }
    });
  }

  /* ================================================================ test API */
  function snapshot() {
    var sc = S.scene, p = (sc && sc.kind === 'episode') ? sc.public : null;
    var anim = S.anim ? {
      kind: S.anim.kind, t: S.anim.t, dur: S.anim.dur, endT: S.anim.endT, done: S.anim.done,
      xTrue: S.anim.shot ? S.anim.shot.pos(Math.min(S.anim.t, S.anim.endT)) : null,
      J: S.anim.shot ? S.anim.shot.J : null
    } : null;
    return {
      mode: S.mode, sceneId: S.sceneId, sceneLabel: S.sceneLabel, sceneKind: sc ? sc.kind : null,
      stage: S.stage, stageName: STAGE_NAMES[clamp(S.stage, 0, 6)], sealed: S.sealed, revealed: S.revealed,
      stageDone: S.stageDone, budgetTotal: S.budgetTotal, budgetUsed: S.budgetUsed,
      xstar: p ? p.xstar : null, motivation: S.sealed && p ? p.motivation : null,
      zSeen: !!S.zSeen, y3Seen: !!S.y3Seen, pins: S.pins.map(function (q) { return q.label; }),
      anim: anim, pose: S.pose, auto: S.auto, paused: S.paused,
      renderer: S.renderer ? S.renderer.kind : null, glError: S.renderer ? (S.renderer.glError || S.renderer.initError || '') : '',
      error: S.error ? S.error.slice() : null,
      cf: !!S.cf, cfAction: S.cfAction, cfDone: S.cfDone, cfPlaying: S.cfPlaying,
      lastHit: S.lastHit, terminal: S.terminalResult ? { xEnd: S.terminalResult.xEnd, hit: S.terminalResult.hit, ok: S.terminalResult.ok, dist: S.terminalResult.dist } : null,
      frame: S.lastFrame ? { dual: !!S.lastFrame.dual, xTrue: S.lastFrame.xTrue, camA: S.lastFrame.camA, camS: S.lastFrame.camS } : null,
      view: S.renderer ? S.renderer.getView() : null,
      fixture: { world: S.fixtureWorld, shot: S.fixtureShot, result: S.fixtureResult, badge: S.fixtureBadge },
      manual: { cause: S.manual.cause, xIdx: S.manual.xIdx, result: S.manualResult }
    };
  }

  function quickTo(target) {
    if (S.mode !== 'episodes' || !S.scene || S.error) return;
    target = clamp(Number(target), 0, 6);
    if (S.stage > target || S.stage < 0) resetToStart(true);
    S.paused = false; S.auto = false;
    var guard = 0;
    while (S.stage < target && guard++ < 40) {
      if (S.anim && !S.anim.done) completeAnim();
      if (S.stage === 2 && !S.sealed) { seal(); }
      nextStage();
      if (S.anim && !S.anim.done) completeAnim();
    }
    if (S.anim && !S.anim.done) completeAnim();
    refresh();
  }

  function gotoStageAnim(n) {
    // test helper: bring the scene to stage n-1 (fully settled), then start stage n's
    // animation paused at t=0 so callers can step it deterministically.
    if (S.mode !== 'episodes' || !S.scene || S.error) return false;
    n = Number(n);
    if (!(n === 3 || n === 4 || n === 6)) return false;
    quickTo(n - 1);
    if (n === 3) { if (!S.sealed) seal(); enterStage(3); }
    else enterStage(n);
    S.paused = true; S.auto = false;
    refresh();
    return true;
  }

  function simFrames(fps, times) {
    if (!S.anim) return null;
    var a = S.anim; a.t = 0; a.done = false; S.paused = true;
    var maxT = Math.max.apply(null, times);
    var nMax = Math.round(maxT * fps);
    var want = {}; times.forEach(function (t) { want[Math.round(t * fps)] = true; });
    var out = [];
    for (var i = 0; i <= nMax; i++) {
      if (want[i]) out.push({ step: i, t: i / fps, x: a.shot.pos(Math.min(a.t, a.endT)) });
      if (i < nMax) a.t = Math.min(a.dur, a.t + 1 / fps);
    }
    return { kind: a.kind, endT: a.endT, dur: a.dur, samples: out,
      xAtHit: a.shot.bounced ? a.shot.pos(a.shot.tHit) : null,
      shot: { xStop: a.shot.xStop, tStop: a.shot.tStop, tHit: a.shot.tHit, wall: a.shot.wall, bounced: a.shot.bounced, D: a.shot.D } };
  }

  function loadCorrupt(kind) {
    var base = BR.get('E10811-194');
    var sc = JSON.parse(JSON.stringify(base));
    sc.id = 'CORRUPT-' + (kind || '1'); sc.label = '异常数据样本';
    if (kind === 'nan') { sc.public.D[2] = NaN; sc.public.pred_ranges[0].lo = NaN; }
    else if (kind === 'range') { sc.public.pred_ranges[1].lo = 2.0; sc.public.pred_ranges[1].hi = -1.0; sc.public.seal.lo = 1; sc.public.seal.hi = -1; }
    else if (kind === 'xstar') { sc.public.xstar = 9; }
    else if (kind === 'missing') { delete sc.truth; delete sc.future; }
    else if (kind === 'kind') { sc.kind = 'unknown_world'; }
    else { sc.public.choice_full = null; sc.public.anonymous_history.y1 = null; }
    var errs = BR.validate(sc);
    setSceneError(sc, sc.id, errs.length ? errs : ['测试用损坏数据']);
    return { ok: errs.length > 0, errors: errs };
  }

  function allConsistency() {
    var out = [];
    BR.list().forEach(function (meta) {
      var sc = BR.get(meta.id);
      if (sc.kind === 'episode') out.push({ id: meta.id, label: meta.label, validate: BR.validate(sc), choice: BR.choiceCheck(sc) });
      else out.push({ id: meta.id, label: meta.label, validate: BR.validate(sc) });
    });
    return out;
  }

  function loadSceneObject(sc, id) {
    S.mode = 'episodes';
    S.scene = sc; S.sceneId = id || sc.id; S.sceneLabel = sc.label || id;
    S.stage = 0; S.sealed = false; S.revealed = false; S.stageDone = true;
    clearRound();
    S.error = BR.validate(sc);
    if (S.error.length) S.stage = -1;
    refresh();
    return { errors: S.error.slice() };
  }

  /* ================================================================ frame loop */
  function tick(now) {
    if (!S.lastNow) S.lastNow = now;
    var dt = Math.min(0.05, Math.max(0, (now - S.lastNow) / 1000));
    S.lastNow = now;
    var a = S.anim;
    if (a && !a.done && !S.paused) {
      var finished = advanceAnim(dt);
      if (finished) { refresh(); }
      else {
        if (S.mode === 'episodes') syncSimOnly();
        drawFrame();
      }
    }
    if (S.auto && S.mode === 'episodes' && !S.paused && !S.cf && !S.error) {
      if (!(S.anim && !S.anim.done)) {
        S.autoDelay -= dt;
        if (S.autoDelay <= 0) {
          if (S.stage === 2 && !S.sealed) { seal(); S.autoDelay = 0.95; }
          else if (S.stage >= 6) { S.auto = false; refresh(); }
          else {
            if (S.anim && !S.anim.done) { /* wait */ }
            else { nextStage(); if (S.anim && !S.anim.done) { /* wait for anim */ } S.autoDelay = 0.55; }
          }
        }
      }
    }
    requestAnimationFrame(tick);
  }
  function syncSimOnly() {
    var simEl = $('simTime');
    if (simEl && S.anim && S.anim.shot) simEl.textContent = 't = ' + fmt(Math.min(S.anim.t, S.anim.endT), 3) + ' s' + (S.paused ? ' · 暂停' : '');
  }

  /* ================================================================ boot */
  function boot() {
    initRenderer();
    bindEvents();
    setMode('episodes');
    requestAnimationFrame(tick);
  }

  window.__hw08 = {
    version: 'hw08-view-1',
    snapshot: snapshot,
    list: function () { return BR.list(); },
    validate: function (id) { var sc = BR.get(id); return sc ? BR.validate(sc) : ['no scene']; },
    consistency: allConsistency,
    physics: PH,
    bridge: BR,
    select: function (id) { loadEpisode(id, 'episodes'); },
    setMode: setMode,
    next: nextStage, seal: seal, auto: function (on) { S.auto = on === undefined ? !S.auto : !!on; S.autoDelay = 0.2; if (S.auto) S.paused = false; refresh(); },
    pause: function (on) { S.paused = on === undefined ? !S.paused : !!on; refresh(); },
    step: function () { doAct('step', {}); },
    advanceAnim: function (dt) { var f = advanceAnim(Number(dt) || 1 / 60); if (f) refresh(); else drawFrame(); return snapshot(); },
    finishAnim: finishAnim,
    reset: function () { doAct('reset', {}); },
    quickTo: quickTo,
    gotoStageAnim: gotoStageAnim,
    simFrames: simFrames,
    loadCorrupt: loadCorrupt,
    loadSceneObject: loadSceneObject,
    playBranch: function (a) { playBranch(a); },
    exitCounterfactual: exitCounterfactual,
    fixture: { setWorld: function (w) { doAct('fixWorld', { w: w }); }, fire: function (shot) { fireFixture(shot || 'free'); } },
    manual: { setCause: function (c) { doAct('manCause', { c: c }); }, setX: function (i) { doAct('manX', { x: i }); }, fire: function () { fireManual(); } },
    setView: function (v) { S.renderer.setView(v || {}); drawFrame(); },
    getView: function () { return S.renderer.getView(); },
    resetView: function () { S.renderer.resetView(); drawFrame(); },
    topView: function () { S.renderer.topView(); drawFrame(); },
    projectPoint: function (x, y, z) { return S.renderer.project(x, y, z); },
    forceCanvasFallback: function () { if (S.renderer.kind === 'webgl2') S.renderer.forceFallback(); setBanner((BR.text && BR.text.no_webgl) || 'WebGL2 不可用：已降级为双轴二维回放。', 'info'); refresh(); },
    ui: function () { return { renderer: S.renderer.kind, glError: S.renderer.glError, initError: S.renderer.initError, frames: S.renderer.totalFrames, w: S.renderer.w, h: S.renderer.h }; },
    texts: BR.text
  };

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot);
  else boot();
})();
