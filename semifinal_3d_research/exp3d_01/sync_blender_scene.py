"""Offline Blender scene driven directly by web_3d_snapshots.json (Pair F & Pair B).

Reuses scene.py CAD primitives and renders a two-phase linked animation:
  Frames 1..60:   Free slide probe (bumper removed, both sensor readings == 0.392857 m)
  Frames 61..120: Regular impact verification (bumper restored at L0=0.55 m)

Outputs into tasks/五人冲刺_01/C/exp3d_01/blender_out/:
  - LinkedTwinVerify.blend
  - preview_3d_sync.png (960x600 Cycles CPU)
  - blender_sync_check.json
"""
import json
import math
import sys
from pathlib import Path
import bpy
from mathutils import Vector

EXP_DIR = Path(__file__).resolve().parent
PROJ = EXP_DIR.parents[3]
SNAP_PATH = EXP_DIR / 'web_3d_snapshots.json'
OUT_DIR = EXP_DIR / 'blender_out'

assert OUT_DIR.resolve().is_relative_to(PROJ.resolve())
OUT_DIR.mkdir(parents=True, exist_ok=True)

snaps = json.loads(SNAP_PATH.read_text(encoding='utf-8'))
pairF = snaps['pairF']
pairB = snaps['pairB']

s0 = (PROJ / 'scene.py').read_text(encoding='utf-8')
# Execute original material/primitive definitions from scene.py
exec(s0[s0.index('bpy.ops.wm.read_factory_settings'):s0.index("label('01    +")])

label("03    /    3D WEB-TO-BLENDER LINK", 4.95, 2.70, 0.06, 0.175, ink, "RIGHT")
block(0, 2.35, 0.056, 10.05, 0.012, 0.008, line, 0)

G = 9.81
L0 = 0.55
J_ANCHOR = math.sqrt(2 * 9.81 * 0.25 * L0)
J0 = 3.3

def xpos(x):
    # Remap [-0.35 m, +0.65 m] strictly onto [-4.6, +4.6] inside the 10.1-wide track
    return -4.6 + (x + 0.35) * 9.2

def inv_xpos(sx):
    return (sx + 4.6) / 9.2 - 0.35

verify_rows = []
for ix, (key, snap, title, accent, y) in enumerate([
    ('pairF', pairF, 'PAIR F   /   MU 0.35   (VERIFY PASS)', lime, 1.09),
    ('pairB', pairB, 'PAIR B   /   CAM SHIFT (ABSTAIN)', orange, -1.27),
]):
    mu = float(snap['muRef'])
    bias = float(snap['aTrue'])
    true_free = float(snap['trueFree'])
    sens_free = float(snap['scene3dSensorYFree'])
    true_reg = float(snap['trueReg'])
    sens_reg = float(snap['scene3dSensorYReg'])

    # Sanity check against analytic equations
    calc_free = J_ANCHOR ** 2 / (2 * G * mu)
    calc_reg = L0 - 0.65 ** 2 * (J0 ** 2 / (2 * G * mu) - L0)
    assert abs(calc_free - true_free) < 1e-9
    assert abs(calc_free + bias - sens_free) < 1e-9
    assert abs(calc_reg - true_reg) < 1e-9
    assert abs(calc_reg + bias - sens_reg) < 1e-9

    label(title, -4.99, y + 0.98, 0.067, 0.175, accent)
    label('REG TRUE  %.3f m' % true_reg, -0.45, y + 0.98, 0.067, 0.165, white)
    label('SENS  %.3f m' % sens_reg, 4.95, y + 0.98, 0.067, 0.19, accent, 'RIGHT')

    block(0, y, 0.075, 10.1, 1.49, 0.05, table, 0.024)
    for side in (-1, 1):
        block(0, y + 0.73 * side, 0.13, 10.05, 0.06, 0.07, metal, 0.02)

    # Bumper wall at L0=0.55 m (raised during free slide, lowered for regular impact)
    bumper = block(xpos(L0), y, 0.24, 0.16, 1.18, 0.22, shell, 0.02, 'Bumper_' + key)
    # Create face at origin BEFORE parenting so local offset (-0.095, 0, 0) attaches flush to impact side
    bumper_face = block(0.0, 0.0, 0.0, 0.032, 1.12, 0.18, accent, 0.008, 'BumperFace_' + key)
    bumper_face.parent = bumper
    bumper_face.location = (-0.095, 0.0, 0.0)
    bumper.location = (xpos(L0), y, 0.72)
    bumper.keyframe_insert(data_path='location', frame=1)
    bumper.location = (xpos(L0), y, 0.72)
    bumper.keyframe_insert(data_path='location', frame=60)
    bumper.location = (xpos(L0), y, 0.24)
    bumper.keyframe_insert(data_path='location', frame=61)
    bumper.location = (xpos(L0), y, 0.24)
    bumper.keyframe_insert(data_path='location', frame=120)

    # Lower true ruler ticks (strictly inside [-30 cm .. +60 cm] on the bench)
    for k in range(-30, 61, 5):
        x = xpos(k / 100)
        assert -4.85 <= x <= 4.85
        block(x, y - 0.61, 0.112, 0.012, 0.13 if k % 10 == 0 else 0.06, 0.005, ink if k % 10 == 0 else line, 0)
        if k % 10 == 0:
            label('%d' % k, x, y - 0.41, 0.113, 0.10, ink, 'CENTER')

    # Upper sensor ruler ticks (shifted by camera offset -bias; clamped strictly inside bench)
    for k in range(-35, 61, 5):
        x = xpos(k / 100 - bias)
        if -4.75 <= x <= 4.75:
            block(x, y + 0.60, 0.113, 0.014, 0.08, 0.006, accent, 0)
            if k % 10 == 0:
                label('%d' % k, x, y + 0.43, 0.112, 0.105, accent, 'CENTER')

    # Free-stop marker (thin) and regular-stop marker (thick)
    block(xpos(true_free), y, 0.112, 0.015, 0.85, 0.008, ink, 0)
    block(xpos(true_reg), y, 0.114, 0.022, 1.24, 0.012, accent, 0)

    # Animated puck: frames 1..60 free slide, 61..120 regular impact
    p = disc(0, 0, 0, 0.26, 0.15, metal, 0.022, 'Slider_' + key)
    for z, r, h, m in [(0.079, 0.23, 0.032, accent), (0.106, 0.20, 0.036, shell), (0.129, 0.15, 0.012, table), (0.14, 0.045, 0.014, accent)]:
        child = disc(0, 0, z, r, h, m, 0.007)
        child.parent = p

    t_free_end = J_ANCHOR / (mu * G)
    for f in range(1, 61):
        t = min((f - 1) / 59.0, 1.0) * t_free_end
        x_m = J_ANCHOR * t - 0.5 * mu * G * t * t
        sx = xpos(x_m)
        assert -4.75 <= sx <= 4.75, f'{key} free f={f} out of bench bounds: sx={sx}'
        p.location = (sx, y, 0.18)
        p.keyframe_insert(data_path='location', frame=f)

    for f in range(61, 121):
        u = (f - 61) / 59.0
        if u < 0.42:
            x_m = L0 * (u / 0.42)
        else:
            k = (u - 0.42) / 0.58
            x_m = L0 + (true_reg - L0) * (1 - (1 - k) ** 2)
        sx = xpos(x_m)
        assert -4.75 <= sx <= 4.75, f'{key} reg f={f} out of bench bounds: sx={sx}'
        p.location = (sx, y, 0.18)
        p.keyframe_insert(data_path='location', frame=f)

    # Record exact keyframe readout errors at f=60 and f=120
    bpy.context.scene.frame_set(60)
    bl_free_m = inv_xpos(p.location[0])
    bpy.context.scene.frame_set(120)
    bl_reg_m = inv_xpos(p.location[0])
    err_free = abs(bl_free_m - true_free)
    err_reg = abs(bl_reg_m - true_reg)
    err_sens_free = abs((bl_free_m + bias) - sens_free)
    err_sens_reg = abs((bl_reg_m + bias) - sens_reg)
    verify_rows.append({
        'case': key,
        'mu_ref': mu,
        'cam_bias_a': bias,
        'web_true_free': true_free,
        'blender_true_free': bl_free_m,
        'err_free_m': err_free,
        'err_sens_free_m': err_sens_free,
        'web_true_reg': true_reg,
        'blender_true_reg': bl_reg_m,
        'err_reg_m': err_reg,
        'err_sens_reg_m': err_sens_reg,
    })

label("UPPER / SENSOR (cm)   LOWER / TRUE (cm)", -4.96, -2.71, 0.06, 0.15, ink)
label("FREE f1-60  |  IMPACT f61-120", 4.96, -2.71, 0.06, 0.155, ink, "RIGHT")

exec(s0[s0.index('def point('):s0.index("s['source']=")])
s = bpy.context.scene
s.frame_start = 1
s.frame_end = 120
s.render.fps = 60
s.frame_set(120)
s.render.resolution_x = 960
s.render.resolution_y = 600
s.cycles.samples = 8
s.render.filepath = str(OUT_DIR / 'preview_3d_sync.png')
s['source'] = 'Linked from web_3d_snapshots.json (exp3d_01)'

for screen in bpy.data.screens:
    for a in screen.areas:
        if a.type == 'VIEW_3D':
            a.spaces.active.region_3d.view_perspective = 'CAMERA'
            a.spaces.active.shading.color_type = 'MATERIAL'
            a.spaces.active.overlay.show_overlays = False

bpy.ops.wm.save_as_mainfile(filepath=str(OUT_DIR / 'LinkedTwinVerify.blend'))
bpy.ops.render.render(write_still=True)

max_err = max(max(r['err_free_m'], r['err_reg_m'], r['err_sens_free_m'], r['err_sens_reg_m']) for r in verify_rows)
report = {
    'schema': 'latent-blender-3d-sync-01',
    'source_html_sha256': snaps['html_sha256'],
    'max_sync_error_m': max_err,
    'passed': max_err < 1e-6,
    'rows': verify_rows,
}
(OUT_DIR / 'blender_sync_check.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
print(f"BLENDER_SYNC: {'PASS' if report['passed'] else 'FAIL'} | max_err={max_err:.3e} m")
assert report['passed'], f'Blender sync error too large: {max_err}'
