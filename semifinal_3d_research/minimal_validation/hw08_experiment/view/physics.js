/* HW-08 view/physics.js — exact 1-D kinematics + decision re-derivation.
 * Pure functions, no DOM, no truth access.  Units: m, s, N*s, kg.
 * Mirrors tasks/HW08_01/world.py (free_stop, impact_stop, probe_impulse,
 * camera_scale, regular_mean, probe_mean, terminal_motion / terminal_point).
 * NOTE: detection of "design-time frozen replay" lives in bridge.js; this file
 * only evaluates closed-form motion for animation and verification.
 */
(function (global) {
  'use strict';
  var C = {
    G: 9.81, M0: 1.0, MU0: 0.25, E0: 0.65, L0: 0.55, J0: 3.3, SIGMA: 0.045,
    TERM_WALL: 0.90, TERM_TIME: 1.40, TOL: 0.085,
    PROBE_COST: 0.015, X_PROBES: [0.0, 0.1375, 0.275, 0.4125, 0.55],
    T95_Z: 1.959963984540054, K_TOL: 2.5, Q_WINDOW: 0.40
  };

  function clamp(v, lo, hi) { return v < lo ? lo : (v > hi ? hi : v); }

  function freeStop(m, mu, J) { return (J * J) / (2 * m * m * mu * C.G); }

  function impactStop(m, mu, e, J, wall) {
    var D = freeStop(m, mu, J);
    return D > wall ? wall - e * e * (D - wall) : D;
  }

  function probeImpulse(x) { return C.M0 * Math.sqrt(2 * C.MU0 * C.G * Math.max(x, 0)); }

  function cameraScale(delta) {
    var e1 = C.E0 - delta;
    var s = (e1 / C.E0) * (e1 / C.E0);
    return { a: C.L0 * (1 - s), s: s };
  }

  function sensorY(a, s, x) { return a + s * x; }

  function regularMean(mu, e, a, s, J) {
    return a + s * impactStop(C.M0, mu, e, J === undefined ? C.J0 : J, C.L0);
  }

  function probeMean(mu, e, a, s, x) {
    var J = probeImpulse(x);
    var D = freeStop(C.M0, mu, J);
    return a + s * D;
  }

  /* Closed-form shot.  wall=null/Infinity or freeOnly=true => no baffle.
   * pos(t) = free slide before impact; after impact at tHit:
   *   x = wall - u*tau + 0.5*a*tau^2, tau clamped to min(t-tHit, u/a).
   */
  function shot(m, mu, e, J, wall, freeOnly) {
    var v0 = J / m, acc = C.G * mu;
    var D = v0 * v0 / (2 * acc);
    var hasWall = (!freeOnly) && isFinite(wall) && D > wall;
    var tHit = Infinity, u = 0, xStop = D, tStop = v0 / acc;
    if (hasWall) {
      // vImp = speed at the wall just before impact; u = rebound speed after restitution e.
      // Contact time matches wall = (v0 + vImp)/2 * tHit  <=>  tHit = (v0 - vImp)/acc.
      var vImp = Math.sqrt(Math.max(0, 2 * acc * (D - wall)));
      u = e * vImp;
      tHit = 2 * wall / (v0 + vImp);
      xStop = wall - (u * u) / (2 * acc);
      tStop = tHit + u / acc;
    }
    function pos(t) {
      if (!(t > 0)) return 0;
      if (!hasWall) {
        var tt = Math.min(t, v0 / acc);
        return v0 * tt - 0.5 * acc * tt * tt;
      }
      if (t < tHit) return v0 * t - 0.5 * acc * t * t;
      var tau = Math.min(t - tHit, u / acc);
      return wall - u * tau + 0.5 * acc * tau * tau;
    }
    function vel(t) {
      if (hasWall) {
        if (t < tHit) return v0 - acc * t;
        var tau = Math.min(t - tHit, u / acc);
        return (-u + acc * tau) * (tau < u / acc ? 1 : 0);
      }
      var tt = Math.min(t, v0 / acc);
      return (tt < v0 / acc) ? (v0 - acc * tt) : 0;
    }
    return {
      m: m, mu: mu, e: e, J: J, wall: hasWall ? wall : Infinity, freeOnly: !hasWall,
      acc: acc, v0: v0, D: D, tHit: tHit, u: u, xStop: xStop, tStop: tStop,
      bounced: hasWall, pos: pos, vel: vel
    };
  }

  /* Terminal workpiece: wall=0.90 m, scoring time t=1.40 s, tol=0.085 m. */
  function terminal(taskM, taskMu, terminalE, J, goal, wall, tEnd, tol) {
    wall = wall === undefined ? C.TERM_WALL : wall;
    tEnd = tEnd === undefined ? C.TERM_TIME : tEnd;
    tol = tol === undefined ? C.TOL : tol;
    var sh = shot(taskM, taskMu, terminalE, J, wall, false);
    var xEnd = sh.pos(tEnd);
    var hit = sh.bounced && sh.tHit <= tEnd;
    var ok = hit && Math.abs(xEnd - goal) <= tol;
    return { shot: sh, xEnd: xEnd, hit: hit, ok: ok, dist: Math.abs(xEnd - goal), goal: goal };
  }

  /* Re-derive the frozen selection from full-precision D/Q/w (no policy in JS:
   * this is only a consistency check of the stored decision). */
  function deriveAction(D, Q, w, severe) {
    var n = D.length, U = new Array(n), best = 0, maxU = -Infinity, xD = 0, xQ = 0;
    for (var i = 0; i < n; i++) {
      U[i] = (1 - w) * D[i] + w * Q[i] - C.PROBE_COST;
      if (U[i] > maxU) { maxU = U[i]; best = i; }
      if (i === 0 || D[i] > D[xD]) xD = i;
      if (i === 0 || Q[i] > Q[xQ]) xQ = i;
    }
    var xstar = (severe || maxU <= 0) ? -1 : best;
    return { xstar: xstar, U: U, maxU: maxU, xD: xD, xQ: xQ, skipped: xstar < 0,
      motivation: (function () {
        if (severe) return '原本已失配';
        if (xstar < 0) return '跳过';
        if (xD === xQ) return '目标一致';
        var gap = Math.abs(U[xD] - U[xQ]);
        if (gap <= 1e-6) return '无差异';
        if (xstar === xD) return '辨识';
        if (xstar === xQ) return '质疑';
        return '折中';
      })() };
  }

  global.HW08Physics = {
    C: C, clamp: clamp, freeStop: freeStop, impactStop: impactStop,
    probeImpulse: probeImpulse, cameraScale: cameraScale, sensorY: sensorY,
    regularMean: regularMean, probeMean: probeMean, shot: shot, terminal: terminal,
    deriveAction: deriveAction
  };
})(window);
