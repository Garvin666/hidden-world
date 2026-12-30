/* HW-08 view/render.js — offline WebGL2 "TwinEvidence" desk + Canvas2D fallback.
 *
 * The renderer is data-driven: app.js builds a frame description (which lane,
 * puck physical x, camera transform, baffle, target zones, observed pins, seal
 * band) and render.js draws it.  Units are metres in world space.
 * WebGL2 is native (no libraries, no network).  If WebGL2 is unavailable or the
 * context is lost, the same projection and layout are drawn with Canvas2D.
 */
(function (global) {
  'use strict';

  var PH = global.HW08Physics;
  var LANE_PHYS = -0.115, LANE_SENS = 0.115;
  var RAIL_X0 = -0.52, RAIL_X1 = 1.28;
  var LIGHT = [0.34, 0.86, 0.38];

  /* ---------------- small mat4 helpers (column-major) ---------------- */
  function mat4Identity() { return new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]); }
  function mat4Mul(a, b) {
    var o = new Float32Array(16);
    for (var c = 0; c < 4; c++) for (var r = 0; r < 4; r++) {
      o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
    }
    return o;
  }
  function mat4Perspective(fovy, aspect, near, far) {
    var f = 1 / Math.tan(fovy / 2), o = new Float32Array(16);
    o[0] = f / aspect; o[5] = f; o[10] = (far + near) / (near - far); o[11] = -1;
    o[14] = (2 * far * near) / (near - far); return o;
  }
  function mat4LookAt(eye, target, up) {
    var zx = eye[0] - target[0], zy = eye[1] - target[1], zz = eye[2] - target[2];
    var zl = Math.hypot(zx, zy, zz) || 1; zx /= zl; zy /= zl; zz /= zl;
    var xx = up[1] * zz - up[2] * zy, xy = up[2] * zx - up[0] * zz, xz = up[0] * zy - up[1] * zx;
    var xl = Math.hypot(xx, xy, xz) || 1; xx /= xl; xy /= xl; xz /= xl;
    var yx = zy * xz - zz * xy, yy = zz * xx - zx * xz, yz = zx * xy - zy * xx;
    return new Float32Array([
      xx, yx, zx, 0, xy, yy, zy, 0, xz, yz, zz, 0,
      -(xx * eye[0] + xy * eye[1] + xz * eye[2]),
      -(yx * eye[0] + yy * eye[1] + yz * eye[2]),
      -(zx * eye[0] + zy * eye[1] + zz * eye[2]), 1
    ]);
  }
  function mat4Translate(x, y, z) { var m = mat4Identity(); m[12] = x; m[13] = y; m[14] = z; return m; }
  function mat4Scale(x, y, z) { var m = mat4Identity(); m[0] = x; m[5] = y; m[10] = z; return m; }

  function hexToRgb(hex) {
    if (hex.charAt(0) === '#') hex = hex.slice(1);
    if (hex.length === 3) hex = hex[0] + hex[0] + hex[1] + hex[1] + hex[2] + hex[2];
    var n = parseInt(hex, 16);
    return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
  }
  function rgba(hex, a) { var c = hexToRgb(hex); return 'rgba(' + Math.round(c[0] * 255) + ',' + Math.round(c[1] * 255) + ',' + Math.round(c[2] * 255) + ',' + a + ')'; }
  function shade(hex, k) {
    var c = hexToRgb(hex);
    return 'rgb(' + Math.min(255, Math.round(c[0] * 255 * k)) + ',' + Math.min(255, Math.round(c[1] * 255 * k)) + ',' + Math.min(255, Math.round(c[2] * 255 * k)) + ')';
  }

  /* ---------------- geometry cube / shadow quad ---------------- */
  function cubeData() {
    var faces = [
      { n: [0, 0, 1], v: [[-.5, -.5, .5], [.5, -.5, .5], [.5, .5, .5], [-.5, .5, .5]] },
      { n: [0, 0, -1], v: [[.5, -.5, -.5], [-.5, -.5, -.5], [-.5, .5, -.5], [.5, .5, -.5]] },
      { n: [1, 0, 0], v: [[.5, -.5, .5], [.5, -.5, -.5], [.5, .5, -.5], [.5, .5, .5]] },
      { n: [-1, 0, 0], v: [[-.5, -.5, -.5], [-.5, -.5, .5], [-.5, .5, .5], [-.5, .5, -.5]] },
      { n: [0, 1, 0], v: [[-.5, .5, .5], [.5, .5, .5], [.5, .5, -.5], [-.5, .5, -.5]] },
      { n: [0, -1, 0], v: [[-.5, -.5, -.5], [.5, -.5, -.5], [.5, -.5, .5], [-.5, -.5, .5]] }
    ];
    var pos = [], nor = [], idx = [];
    faces.forEach(function (f, fi) {
      f.v.forEach(function (p) { pos.push(p[0], p[1], p[2]); nor.push(f.n[0], f.n[1], f.n[2]); });
      idx.push(fi * 4, fi * 4 + 1, fi * 4 + 2, fi * 4, fi * 4 + 2, fi * 4 + 3);
    });
    return { pos: new Float32Array(pos), nor: new Float32Array(nor), idx: new Uint16Array(idx) };
  }

  function compile(gl, type, src) {
    var sh = gl.createShader(type); gl.shaderSource(sh, src); gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error('shader: ' + gl.getShaderInfoLog(sh));
    return sh;
  }
  function program(gl, vs, fs) {
    var p = gl.createProgram();
    gl.attachShader(p, compile(gl, gl.VERTEX_SHADER, vs));
    gl.attachShader(p, compile(gl, gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error('link: ' + gl.getProgramInfoLog(p));
    return p;
  }

  var VS_SOLID = '#version 300 es\n' +
    'in vec3 aPos; in vec3 aNor; uniform mat4 uVP; uniform mat4 uModel;\n' +
    'out vec3 vN; out vec3 vW;\n' +
    'void main(){ vec4 w = uModel * vec4(aPos, 1.0); vW = w.xyz; vN = mat3(uModel) * aNor; gl_Position = uVP * w; }\n';
  var FS_SOLID = '#version 300 es\nprecision highp float;\n' +
    'in vec3 vN; in vec3 vW; uniform vec4 uColor; uniform vec3 uEye; uniform float uEmissive; uniform float uLight;\n' +
    'out vec4 o;\n' +
    'void main(){\n' +
    '  vec3 N = normalize(vN);\n' +
    '  vec3 L = normalize(vec3(0.34, 0.86, 0.38));\n' +
    '  float diff = max(dot(N, L), 0.0);\n' +
    '  float hemi = 0.42 + 0.30 * N.y;\n' +
    '  vec3 V = normalize(uEye - vW);\n' +
    '  float rim = pow(1.0 - max(dot(N, V), 0.0), 2.4) * 0.30;\n' +
    '  vec3 c = uColor.rgb * (hemi + 0.62 * diff) * uLight + vec3(0.32, 0.55, 0.62) * rim * 0.35;\n' +
    '  c = mix(c, uColor.rgb, uEmissive);\n' +
    '  o = vec4(c, uColor.a);\n' +
    '}\n';
  var VS_SHADOW = '#version 300 es\n' +
    'in vec2 aXZ; uniform mat4 uVP; uniform mat4 uModel; out vec2 vP;\n' +
    'void main(){ vP = aXZ; gl_Position = uVP * uModel * vec4(aXZ.x, 0.0, aXZ.y, 1.0); }\n';
  var FS_SHADOW = '#version 300 es\nprecision highp float;\n' +
    'in vec2 vP; uniform float uAlpha; out vec4 o;\n' +
    'void main(){ float r = length(vP) * 2.0; float a = smoothstep(1.0, 0.12, r); o = vec4(0.0, 0.0, 0.0, a * uAlpha); }\n';

  /* ---------------- renderer factory ---------------- */
  function create(glCanvas, hudCanvas) {
    var self = {
      kind: 'canvas2d', gl: null, ctx: null, w: 1, h: 1, dpr: 1,
      cam: { yaw: 0.42, pitch: 0.40, dist: 2.38, target: [0.36, 0.03, 0], fovy: 38 * Math.PI / 180 },
      view: {}, vp: null, eye: [0, 1, 2], lost: false, glError: null,
      initError: null, totalFrames: 0
    };
    var gl = null, ctx = null, progSolid = null, progShadow = null, cube = null, quad = null;
    var locS = {}, locH = {};

    function initGL() {
      try {
        gl = glCanvas.getContext('webgl2', { antialias: true, alpha: false, preserveDrawingBuffer: true, powerPreference: 'high-performance' });
      } catch (e) { gl = null; self.glError = String(e && e.message || e); }
      if (!gl) { self.glError = self.glError || 'WebGL2 context unavailable'; return false; }
      try {
        progSolid = program(gl, VS_SOLID, FS_SOLID);
        progShadow = program(gl, VS_SHADOW, FS_SHADOW);
        cube = cubeData();
        var vao = gl.createVertexArray(); gl.bindVertexArray(vao);
        var pb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, pb); gl.bufferData(gl.ARRAY_BUFFER, cube.pos, gl.STATIC_DRAW);
        var lp = gl.getAttribLocation(progSolid, 'aPos'); gl.enableVertexAttribArray(lp); gl.vertexAttribPointer(lp, 3, gl.FLOAT, false, 0, 0);
        var nb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, nb); gl.bufferData(gl.ARRAY_BUFFER, cube.nor, gl.STATIC_DRAW);
        var ln = gl.getAttribLocation(progSolid, 'aNor'); gl.enableVertexAttribArray(ln); gl.vertexAttribPointer(ln, 3, gl.FLOAT, false, 0, 0);
        var ib = gl.createBuffer(); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ib); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, cube.idx, gl.STATIC_DRAW);
        cube.vao = vao;
        // shadow quad VAO
        var vaoS = gl.createVertexArray(); gl.bindVertexArray(vaoS);
        var qb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, qb);
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-.5, -.5, .5, -.5, .5, .5, -.5, .5]), gl.STATIC_DRAW);
        var la = gl.getAttribLocation(progShadow, 'aXZ'); gl.enableVertexAttribArray(la); gl.vertexAttribPointer(la, 2, gl.FLOAT, false, 0, 0);
        gl.bindVertexArray(null);
        quad = { vao: vaoS };
        ['uVP', 'uModel', 'uColor', 'uEye', 'uEmissive', 'uLight'].forEach(function (k) { locS[k] = gl.getUniformLocation(progSolid, k); });
        ['uVP', 'uModel', 'uAlpha'].forEach(function (k) { locH[k] = gl.getUniformLocation(progShadow, k); });
        self.gl = gl; self.kind = 'webgl2';
        return true;
      } catch (e) {
        self.initError = String(e && e.message || e);
        self.glError = self.initError;
        self.kind = 'canvas2d';
        return false;
      }
    }

    ctx = hudCanvas.getContext('2d');
    self.ctx = ctx;
    var okGL = initGL();
    if (!okGL) {
      gl = null; self.gl = null;
      // ensure the GL canvas is visually retired
      try { glCanvas.style.display = 'none'; } catch (e) { /* ignore */ }
    }
    glCanvas.addEventListener('webglcontextlost', function (ev) {
      ev.preventDefault();
      self.lost = true; self.kind = 'canvas2d'; gl = null;
      try { glCanvas.style.display = 'none'; } catch (e) { /* ignore */ }
      if (typeof self.onContextLost === 'function') self.onContextLost();
    });

    function resize(w, h) {
      w = Math.max(2, Math.floor(w)); h = Math.max(2, Math.floor(h));
      self.w = w; self.h = h; self.dpr = Math.min(2, window.devicePixelRatio || 1);
      [glCanvas, hudCanvas].forEach(function (c) {
        c.width = Math.floor(w * self.dpr); c.height = Math.floor(h * self.dpr);
      });
      if (gl) gl.viewport(0, 0, glCanvas.width, glCanvas.height);
    }

    function updateCamera() {
      var c = self.cam, cp = Math.cos(c.pitch), sp = Math.sin(c.pitch);
      self.eye = [c.target[0] + c.dist * Math.sin(c.yaw) * cp, c.target[1] + sp * c.dist, c.target[2] + c.dist * Math.cos(c.yaw) * cp];
      var aspect = self.w / self.h;
      var P = mat4Perspective(c.fovy, aspect, 0.05, 20.0);
      var V = mat4LookAt(self.eye, c.target, [0, 1, 0]);
      self.view = { P: P, V: V }; self.vp = mat4Mul(P, V);
    }
    function project(x, y, z) {
      var m = self.vp; if (!m) return { x: 0, y: 0, depth: 0, behind: true };
      var cx = m[0] * x + m[4] * y + m[8] * z + m[12];
      var cy = m[1] * x + m[5] * y + m[9] * z + m[13];
      var cz = m[2] * x + m[6] * y + m[10] * z + m[14];
      var cw = m[3] * x + m[7] * y + m[11] * z + m[15];
      var behind = cw <= 0.0001;
      var iw = behind ? 1 : 1 / cw;
      return { x: (cx * iw * 0.5 + 0.5) * self.w, y: (1 - (cy * iw * 0.5 + 0.5)) * self.h, depth: cw, behind: behind };
    }
    function depthOf(x, y, z) {
      var c = self.cam, e = self.eye;
      var dx = x - e[0], dy = y - e[1], dz = z - e[2];
      return dx * dx + dy * dy + dz * dz;
    }

    /* ---------------- geometry list from frame model ---------------- */
    function buildBoxes(model) {
      var boxes = [], shadows = [];
      var dual = !!model.dual;
      // desk + plate
      boxes.push({ c: [0.38, -0.045, 0], s: [2.30, 0.09, 0.86], col: '#0d161c', alpha: 1 });
      boxes.push({ c: [0.38, -0.006, 0], s: [2.06, 0.016, 0.52], col: '#132029', alpha: 1 });
      var lanes = dual ? [{ z: LANE_PHYS, accent: '#ff9f43', role: 'phys' }, { z: LANE_SENS, accent: '#2fd3c0', role: 'sensor' }]
        : [{ z: 0, accent: '#2fd3c0', role: 'sensor' }];
      lanes.forEach(function (ln) {
        var z = ln.z;
        boxes.push({ c: [0.38, 0.010, z], s: [1.86, 0.012, 0.115], col: '#101b23', alpha: 1 });
        // tie bars
        for (var tx = -0.42; tx <= 1.20; tx += 0.135) {
          boxes.push({ c: [tx, 0.018, z], s: [0.014, 0.008, 0.23], col: '#1e2d37', alpha: 1 });
        }
        // rails
        boxes.push({ c: [0.38, 0.032, z - 0.078], s: [1.84, 0.020, 0.016], col: '#5f7380', alpha: 1 });
        boxes.push({ c: [0.38, 0.032, z + 0.078], s: [1.84, 0.020, 0.016], col: '#6c8290', alpha: 1 });
      });
      // baffle
      if (model.baffle) {
        var bf = model.baffle;
        lanes.forEach(function (ln) {
          var bx = (ln.role === 'phys') ? bf.xTrue : bf.sensorX;
          if (bx === null || bx === undefined) return;
          var hgt = bf.kind === 'terminal' ? 0.175 : 0.145;
          boxes.push({ c: [bx, 0.030 + hgt / 2, ln.z], s: [0.030, hgt, 0.235], col: bf.kind === 'terminal' ? '#a3b2bb' : '#7b8e9a', alpha: 1 });
          boxes.push({ c: [bx, 0.030 + hgt + 0.009, ln.z], s: [0.048, 0.018, 0.26], col: bf.kind === 'terminal' ? '#ff9f43' : (ln.accent), alpha: 1, emissive: 0.25 });
        });
      }
      // target zones
      if (model.target) {
        lanes.forEach(function (ln) {
          var g = (ln.role === 'phys') ? model.target.physGoal : model.target.sensorGoal;
          if (g === null || g === undefined) return;
          var tol = model.target.tol || PH.C.TOL;
          boxes.push({ c: [g, 0.0225, ln.z], s: [tol * 2, 0.005, 0.118], col: '#ff9f43', alpha: 0.30, emissive: 0.85 });
          boxes.push({ c: [g, 0.027, ln.z], s: [0.007, 0.006, 0.128], col: '#ffb463', alpha: 0.95, emissive: 0.6 });
          boxes.push({ c: [g - tol, 0.027, ln.z], s: [0.005, 0.006, 0.128], col: '#ffb463', alpha: 0.7, emissive: 0.5 });
          boxes.push({ c: [g + tol, 0.027, ln.z], s: [0.005, 0.006, 0.128], col: '#ffb463', alpha: 0.7, emissive: 0.5 });
        });
      }
      // pucks
      if (model.xTrue !== null && model.xTrue !== undefined) {
        var xT = model.xTrue, xS = model.camA + model.camS * xT;
        var list = dual ? [{ x: xT, z: LANE_PHYS, accent: '#ff9f43' }, { x: xS, z: LANE_SENS, accent: '#2fd3c0' }]
          : [{ x: xS, z: 0, accent: '#2fd3c0' }];
        list.forEach(function (p) {
          boxes.push({ c: [p.x, 0.050, p.z], s: [0.104, 0.024, 0.104], col: '#2a3a45', alpha: 1 });
          boxes.push({ c: [p.x, 0.083, p.z], s: [0.084, 0.044, 0.084], col: '#c7d5dc', alpha: 1 });
          boxes.push({ c: [p.x, 0.108, p.z + 0.010], s: [0.086, 0.010, 0.034], col: p.accent, alpha: 1, emissive: 0.35 });
          boxes.push({ c: [p.x, 0.108, p.z - 0.022], s: [0.086, 0.010, 0.018], col: '#8fa3ae', alpha: 1 });
          shadows.push({ x: p.x - 0.015, z: p.z - 0.02, sx: 0.27, sz: 0.25, alpha: 0.62 });
        });
      }
      return { boxes: boxes, shadows: shadows };
    }

    /* ---------------- WebGL draw ---------------- */
    function drawWebGL(geo, model) {
      if (!gl || self.kind !== 'webgl2') return;
      gl.viewport(0, 0, glCanvas.width, glCanvas.height);
      gl.clearColor(0.031, 0.047, 0.063, 1);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL);
      gl.enable(gl.CULL_FACE); gl.cullFace(gl.BACK);
      gl.useProgram(progSolid);
      gl.uniformMatrix4fv(locS.uVP, false, self.vp);
      gl.uniform3fv(locS.uEye, new Float32Array(self.eye));
      gl.bindVertexArray(cube.vao);
      // opaque solids first
      geo.boxes.forEach(function (b) {
        if (b.alpha !== undefined && b.alpha < 1) return;
        var M = mat4Mul(mat4Translate(b.c[0], b.c[1], b.c[2]), mat4Scale(b.s[0], b.s[1], b.s[2]));
        gl.uniformMatrix4fv(locS.uModel, false, M);
        var rgb = hexToRgb(b.col);
        gl.uniform4f(locS.uColor, rgb[0], rgb[1], rgb[2], 1);
        gl.uniform1f(locS.uEmissive, b.emissive || 0);
        gl.uniform1f(locS.uLight, 1.0);
        gl.drawElements(gl.TRIANGLES, 36, gl.UNSIGNED_SHORT, 0);
      });
      // shadows + translucent overlays
      gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.depthMask(false);
      gl.disable(gl.CULL_FACE);
      gl.useProgram(progShadow);
      gl.uniformMatrix4fv(locH.uVP, false, self.vp);
      gl.bindVertexArray(quad.vao);
      geo.shadows.forEach(function (s) {
        var M = mat4Mul(mat4Translate(s.x, 0.024, s.z), mat4Scale(s.sx, 1, s.sz));
        gl.uniformMatrix4fv(locH.uModel, false, M); gl.uniform1f(locH.uAlpha, s.alpha);
        gl.drawArrays(gl.TRIANGLE_FAN, 0, 4);
      });
      // translucent boxes (target zones) with solid program
      gl.useProgram(progSolid);
      gl.bindVertexArray(cube.vao);
      gl.uniformMatrix4fv(locS.uVP, false, self.vp);
      gl.uniform3fv(locS.uEye, new Float32Array(self.eye));
      geo.boxes.forEach(function (b) {
        if (!(b.alpha !== undefined && b.alpha < 1)) return;
        var M = mat4Mul(mat4Translate(b.c[0], b.c[1], b.c[2]), mat4Scale(b.s[0], b.s[1], b.s[2]));
        gl.uniformMatrix4fv(locS.uModel, false, M);
        var rgb = hexToRgb(b.col);
        gl.uniform4f(locS.uColor, rgb[0], rgb[1], rgb[2], b.alpha);
        gl.uniform1f(locS.uEmissive, b.emissive || 0);
        gl.uniform1f(locS.uLight, 1.0);
        gl.drawElements(gl.TRIANGLES, 36, gl.UNSIGNED_SHORT, 0);
      });
      gl.depthMask(true); gl.disable(gl.BLEND);
      gl.bindVertexArray(null);
    }

    /* ---------------- Canvas2D fallback: projected solids ---------------- */
    function drawBox2D(c, b) {
      var d = b.s.map(function (v) { return v / 2; });
      var cx = b.c[0], cy = b.c[1], cz = b.c[2];
      var faces = [
        { n: [0, 0, 1], v: [[-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]] },
        { n: [0, 0, -1], v: [[1, -1, -1], [-1, -1, -1], [-1, 1, -1], [1, 1, -1]] },
        { n: [1, 0, 0], v: [[1, -1, 1], [1, -1, -1], [1, 1, -1], [1, 1, 1]] },
        { n: [-1, 0, 0], v: [[-1, -1, -1], [-1, -1, 1], [-1, 1, 1], [-1, 1, -1]] },
        { n: [0, 1, 0], v: [[-1, 1, 1], [1, 1, 1], [1, 1, -1], [-1, 1, -1]] },
        { n: [0, -1, 0], v: [[-1, -1, -1], [1, -1, -1], [1, -1, 1], [-1, -1, 1]] }
      ];
      var list = [];
      faces.forEach(function (f) {
        // visible only if facing camera (world center to eye)
        var nx = f.n[0], ny = f.n[1], nz = f.n[2];
        var fx = cx + nx * d[0], fy = cy + ny * d[1], fz = cz + nz * d[2];
        var ex = self.eye[0] - fx, ey = self.eye[1] - fy, ez = self.eye[2] - fz;
        if (nx * ex + ny * ey + nz * ez <= 0) return;
        var pts = f.v.map(function (q) {
          var wx = cx + q[0] * d[0], wy = cy + q[1] * d[1], wz = cz + q[2] * d[2];
          var p = project(wx, wy, wz); return { x: p.x, y: p.y, wx: wx, wy: wy, wz: wz, behind: p.behind };
        });
        if (pts.some(function (p) { return p.behind; })) return;
        var avg = pts.reduce(function (s, p) { return s + depthOf(p.wx, p.wy, p.wz); }, 0) / 4;
        var ndl = Math.max(0, nx * LIGHT[0] + ny * LIGHT[1] + nz * LIGHT[2]);
        var hemi = 0.42 + 0.30 * ny;
        var k = b.alpha < 1 ? 1 : (hemi + 0.62 * ndl);
        list.push({ pts: pts, avg: avg, fill: shade(b.col, k), alpha: b.alpha === undefined ? 1 : b.alpha });
      });
      list.sort(function (a, b2) { return b2.avg - a.avg; });
      list.forEach(function (f) {
        c.beginPath(); c.moveTo(f.pts[0].x, f.pts[0].y);
        for (var i = 1; i < f.pts.length; i++) c.lineTo(f.pts[i].x, f.pts[i].y);
        c.closePath(); c.globalAlpha = f.alpha; c.fillStyle = f.fill; c.fill();
        c.globalAlpha = 1;
      });
    }

    function drawFallback(geo, model) {
      var c = ctx;
      c.setTransform(self.dpr, 0, 0, self.dpr, 0, 0);
      c.clearRect(0, 0, self.w, self.h);
      // backdrop
      var g = c.createLinearGradient(0, 0, 0, self.h);
      g.addColorStop(0, '#0a1117'); g.addColorStop(0.62, '#0c161d'); g.addColorStop(1, '#070c10');
      c.fillStyle = g; c.fillRect(0, 0, self.w, self.h);
      // soft glow behind desk
      var rg = c.createRadialGradient(self.w * 0.5, self.h * 0.55, 10, self.w * 0.5, self.h * 0.55, self.w * 0.55);
      rg.addColorStop(0, 'rgba(47,211,192,0.07)'); rg.addColorStop(1, 'rgba(47,211,192,0)');
      c.fillStyle = rg; c.fillRect(0, 0, self.w, self.h);
      // shadows (soft ellipses)
      geo.shadows.forEach(function (s) {
        var p = project(s.x, 0.022, s.z); if (p.behind) return;
        var p2 = project(s.x + s.sx * 0.5, 0.022, s.z); if (p2.behind) return;
        var rx = Math.max(4, Math.abs(p2.x - p.x)), ry = rx * 0.48;
        var rg2 = c.createRadialGradient(p.x, p.y, 1, p.x, p.y, rx);
        rg2.addColorStop(0, 'rgba(0,0,0,0.58)'); rg2.addColorStop(0.65, 'rgba(0,0,0,0.28)'); rg2.addColorStop(1, 'rgba(0,0,0,0)');
        c.save(); c.translate(p.x, p.y); c.scale(1, ry / rx); c.translate(-p.x, -p.y);
        c.fillStyle = rg2; c.beginPath(); c.arc(p.x, p.y, rx, 0, Math.PI * 2); c.fill(); c.restore();
      });
      // translucent boxes first (target pads), then opaque sorted back-to-front
      geo.sorted = geo.sorted || null;
      var trans = geo.boxes.filter(function (b) { return b.alpha !== undefined && b.alpha < 1; });
      var solid = geo.boxes.filter(function (b) { return !(b.alpha !== undefined && b.alpha < 1); });
      trans.forEach(function (b) { drawBox2D(c, b); });
      // rough camera-depth sort by box center
      solid.sort(function (a, b) { return depthOf(b.c[0], b.c[1], b.c[2]) - depthOf(a.c[0], a.c[1], a.c[2]); });
      solid.forEach(function (b) { drawBox2D(c, b); });
    }

    /* ---------------- HUD annotation layer ---------------- */
    function roundRect(c, x, y, w, h, r) {
      c.beginPath(); c.moveTo(x + r, y); c.lineTo(x + w - r, y); c.quadraticCurveTo(x + w, y, x + w, y + r);
      c.lineTo(x + w, y + h - r); c.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
      c.lineTo(x + r, y + h); c.quadraticCurveTo(x, y + h, x, y + h - r);
      c.lineTo(x, y + r); c.quadraticCurveTo(x, y, x + r, y); c.closePath();
    }
    function tagBox(c, text, px, py, color, opts) {
      opts = opts || {};
      var fs = opts.fs || 11, padX = 6, padY = 3.5;
      c.font = (opts.bold ? '600 ' : '') + fs + 'px Consolas, "Microsoft YaHei", monospace';
      var tw = c.measureText(text).width;
      var w = tw + padX * 2, h = fs + padY * 2;
      var x = px - w / 2, y = py - h;
      if (opts.align === 'left') x = px; else if (opts.align === 'right') x = px - w;
      c.fillStyle = opts.bg || 'rgba(7,12,16,0.84)'; roundRect(c, x, y, w, h, 4); c.fill();
      c.strokeStyle = rgba(color, 0.62); c.lineWidth = 1; roundRect(c, x + 0.5, y + 0.5, w - 1, h - 1, 4); c.stroke();
      c.fillStyle = color; c.textAlign = 'left'; c.textBaseline = 'middle';
      c.fillText(text, x + padX, y + h / 2 + 0.5);
      return { x: x, y: y, w: w, h: h };
    }
    function seg(c, a, b, color, lw, dash) {
      c.save(); c.strokeStyle = color; c.lineWidth = lw || 1; if (dash) c.setLineDash(dash);
      c.beginPath(); c.moveTo(a.x, a.y); c.lineTo(b.x, b.y); c.stroke(); c.restore();
    }

    function drawHUD(model, clear) {
      var c = ctx; c.setTransform(self.dpr, 0, 0, self.dpr, 0, 0);
      if (clear) c.clearRect(0, 0, self.w, self.h);
      var dual = !!model.dual;
      var lanes = dual ? [{ z: LANE_PHYS, color: '#ff9f43', role: 'phys', label: '真实物理位置 x / m（事后）' },
        { z: LANE_SENS, color: '#2fd3c0', role: 'sensor', label: '传感器读数 y / m（相机坐标）' }]
        : [{ z: 0, color: '#2fd3c0', role: 'sensor', label: '虚拟传感器坐标 y / m' }];

      // faint floor grid lines behind desk for depth
      c.save(); c.globalAlpha = 0.35;
      for (var gx = -0.4; gx <= 1.2; gx += 0.2) {
        var a = project(gx, 0.0, -0.36), b = project(gx, 0.0, 0.38);
        if (!a.behind && !b.behind) seg(c, a, b, 'rgba(70,110,125,0.22)', 1);
      }
      c.restore();

      // scale ticks
      lanes.forEach(function (ln) {
        var zFront = ln.role === 'sensor' ? ln.z + 0.145 : ln.z - 0.145;
        var dir = ln.role === 'sensor' ? 1 : -1;
        var lo = ln.role === 'sensor' ? -0.4 : -0.1, hi = ln.role === 'sensor' ? 1.2 : 1.0;
        if (dual && ln.role === 'phys') { lo = -0.1; hi = 1.0; }
        for (var k = Math.round(lo * 10); k <= Math.round(hi * 10); k++) {
          var v = k / 10, major = (k % 1 === 0);
          var p0 = project(v, 0.030, ln.z + dir * 0.085), p1 = project(v, 0.012, zFront + dir * (major ? 0.022 : 0.008));
          if (p0.behind || p1.behind) continue;
          seg(c, p0, p1, rgba(ln.color, major ? 0.78 : 0.32), major ? 1.4 : 1);
          if (!major) continue;
          var lab = project(v, 0.0, zFront + dir * 0.035);
          if (lab.behind) continue;
          c.font = '10px Consolas, monospace'; c.textAlign = 'center'; c.textBaseline = 'top';
          c.fillStyle = rgba(ln.color, v === 0 ? 0.98 : 0.72);
          c.fillText((v > 0 ? v.toFixed(1) : v.toFixed(1)), lab.x, lab.y + (dir > 0 ? 1 : 9));
        }
        // (lane name/color legend is rendered in the HTML view bar; keeps the 3D HUD clean)
      });

      // seal band on sensor lane
      if (model.sealBand) {
        var sb = model.sealBand, lz = dual ? LANE_SENS : 0;
        var pts = [project(sb.lo, 0.021, lz - 0.062), project(sb.hi, 0.021, lz - 0.062), project(sb.hi, 0.021, lz + 0.062), project(sb.lo, 0.021, lz + 0.062)];
        if (!pts.some(function (p) { return p.behind; })) {
          c.save(); c.beginPath(); c.moveTo(pts[0].x, pts[0].y); for (var i = 1; i < 4; i++) c.lineTo(pts[i].x, pts[i].y); c.closePath();
          c.fillStyle = 'rgba(255,159,67,0.20)'; c.fill(); c.strokeStyle = 'rgba(255,176,92,0.85)'; c.lineWidth = 1.1; c.setLineDash([5, 3]); c.stroke(); c.restore();
        }
      }

      // observed reading pins
      (model.pins || []).forEach(function (pin, idx) {
        var laneZ = dual ? (pin.lane === 'phys' ? LANE_PHYS : LANE_SENS) : 0;
        var x = pin.value;
        var lift = 0.12 + idx * 0.062;
        var p0 = project(x, 0.028, laneZ + 0.045), p1 = project(x, lift, laneZ + 0.045);
        if (p0.behind || p1.behind) return;
        var col = pin.color || '#2fd3c0';
        seg(c, p0, p1, rgba(col, 0.9), 1.4);
        c.fillStyle = col; c.beginPath(); c.arc(p0.x, p0.y, 3.2, 0, Math.PI * 2); c.fill();
        c.strokeStyle = rgba(col, 0.55); c.lineWidth = 1.2; c.beginPath(); c.arc(p0.x, p0.y, 5.8, 0, Math.PI * 2); c.stroke();
        tagBox(c, pin.label, p1.x, p1.y - 2, col, { fs: 10.5, bold: true, bg: pin.bg || 'rgba(6,13,17,0.88)' });
      });

      // custom labels
      (model.labels || []).forEach(function (lb) {
        var p = project(lb.x, lb.y, lb.z); if (p.behind) return;
        tagBox(c, lb.text, p.x, p.y, lb.color || '#cfe0e6', { fs: lb.fs || 10.5, bold: !!lb.bold, align: lb.align || 'center', bg: lb.bg });
      });

      // shot badge in 3D
      if (model.badge) {
        var bp = project(0.36, 0.20, (dual ? LANE_SENS : 0) - 0.12);
        if (!bp.behind) tagBox(c, model.badge, bp.x, bp.y, model.badgeColor || '#dbe7ee', { fs: 11.5, bold: true, bg: 'rgba(8,14,18,0.8)' });
      }
    }

    self.render = function (model) {
      // fill defaults
      model = model || {};
      model.camA = model.camA || 0; model.camS = model.camS === undefined ? 1 : model.camS;
      if (model.xTrue === undefined) model.xTrue = null;
      updateCamera();
      var geo = buildBoxes(model);
      self.totalFrames++;
      if (self.kind === 'webgl2' && gl) {
        try { drawWebGL(geo, model); } catch (e) {
          self.initError = 'draw: ' + (e && e.message || e); self.kind = 'canvas2d'; gl = null;
          try { glCanvas.style.display = 'none'; } catch (e2) { /* ignore */ }
        }
      }
      if (self.kind === 'webgl2') {
        drawHUD(model, true);
      } else {
        drawFallback(geo, model);
        drawHUD(model, false);
      }
      self.lastModel = model;
    };

    self.resize = resize;
    self.project = project;
    self.orbit = function (dx, dy) {
      self.cam.yaw -= dx * 0.0075;
      self.cam.pitch = Math.max(0.10, Math.min(1.32, self.cam.pitch + dy * 0.0055));
    };
    self.zoom = function (delta) { self.cam.dist = Math.max(1.0, Math.min(4.6, self.cam.dist * Math.exp(delta * 0.0011))); };
    self.resetView = function () { self.cam.yaw = 0.42; self.cam.pitch = 0.40; self.cam.dist = 2.38; };
    self.topView = function () { self.cam.yaw = 0.0; self.cam.pitch = 1.22; self.cam.dist = 2.35; };
    self.setView = function (v) {
      if (v.yaw !== undefined) self.cam.yaw = v.yaw;
      if (v.pitch !== undefined) self.cam.pitch = Math.max(0.10, Math.min(1.32, v.pitch));
      if (v.dist !== undefined) self.cam.dist = Math.max(1.0, Math.min(4.6, v.dist));
    };
    self.getView = function () { return { yaw: self.cam.yaw, pitch: self.cam.pitch, dist: self.cam.dist }; };
    self.forceFallback = function () { self.kind = 'canvas2d'; gl = null; try { glCanvas.style.display = 'none'; } catch (e) { /* ignore */ } };
    return self;
  }

  global.HW08Render = {
    create: create,
    LANE_PHYS: LANE_PHYS, LANE_SENS: LANE_SENS
  };
})(window);
