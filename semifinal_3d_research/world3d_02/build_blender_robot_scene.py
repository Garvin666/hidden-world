"""High-detail Blender 5.2 industrial 3D robotic arm pushing workstation scene.

Builds an authentic studio-lit CAD workstation featuring:
  - Anti-vibration optical platform table with aluminum frame & legs
  - Linear track rail with cm ticks strictly inside [-30 cm .. +60 cm]
  - 5-link articulated industrial robot arm (base, turret, dual upper arm, elbow, forearm, pusher paddle)
  - Overhead aluminum gantry with nominal (cyan) and displaced (red) cameras + translucent frustum
  - Pneumatic liftable bumper gate at L0=0.55 m (raised f1-50 free probe, lowered f51-120 regular impact)
  - Roughness friction contamination patches, puck & rebound trail dots, studio 3-point lighting

Outputs under tasks/五人冲刺_01/C/world3d_02/blender_out/:
  - RobotWorkstation3D.blend
  - robot_workstation_render.png (1280x720 Cycles CPU)
  - robot_scene_check.json
"""
import json
import math
from pathlib import Path
import bpy
from mathutils import Vector

W3D_DIR = Path(__file__).resolve().parent
OUT_DIR = W3D_DIR / 'blender_out'
OUT_DIR.mkdir(parents=True, exist_ok=True)

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.world = bpy.data.worlds.new('WorkstationStudio')
sc.world.use_nodes = True
sc.world.node_tree.nodes['Background'].inputs[0].default_value = (0.045, 0.068, 0.095, 1.0)
sc.world.node_tree.nodes['Background'].inputs[1].default_value = 0.45


def mat(name, hex_col, metal=0.0, rough=0.38, emit=0.0, alpha=1.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    rgb = tuple((x / 255.0) ** 2.2 for x in bytes.fromhex(hex_col)) + (1.0,)
    p = m.node_tree.nodes.get('Principled BSDF')
    p.inputs['Base Color'].default_value = rgb
    p.inputs['Metallic'].default_value = metal
    p.inputs['Roughness'].default_value = rough
    p.inputs['Emission Color'].default_value = rgb
    p.inputs['Emission Strength'].default_value = emit
    if alpha < 1.0 and 'Alpha' in p.inputs:
        p.inputs['Alpha'].default_value = alpha
    m.diffuse_color = rgb[:3] + (alpha,)
    return m


m_floor = mat('Floor', '0c1318', 0.05, 0.78)
m_frame = mat('AluFrame', '2c3740', 0.80, 0.30)
m_steel = mat('Steel', '8fa1a8', 0.92, 0.22)
m_table = mat('OpticalTop', '131d24', 0.12, 0.56)
m_rail = mat('TrackBed', '1b2830', 0.22, 0.46)
m_arm_dark = mat('ArmHousing', '32424d', 0.65, 0.28)
m_arm_body = mat('ArmShell', 'b5c7ce', 0.72, 0.24)
m_arm_gold = mat('ArmAccent', 'd99546', 0.55, 0.26)
m_lime = mat('IonLime', 'b6f18e', 0.18, 0.25, 0.95)
m_cyan = mat('SensorCyan', '78dcff', 0.15, 0.25, 0.95)
m_orange = mat('GateOrange', 'ff8c42', 0.20, 0.26, 0.95)
m_red = mat('ShiftRed', 'ff6557', 0.18, 0.28, 1.05)
m_ink = mat('TickInk', '9db5c2', 0.05, 0.45, 0.22)
m_line = mat('TickMinor', '475b66', 0.30, 0.42)
m_patch = mat('FrictionPatch', '3c5938', 0.05, 0.90, 0.18)
m_frustum = mat('FrustumGlow', '78dcff', 0.0, 0.30, 0.25, alpha=0.14)


def finish(obj, m, name, bev=0.015):
    obj.name = name
    obj.data.materials.append(m)
    if bev > 0:
        mod = obj.modifiers.new('Bevel', 'BEVEL')
        mod.width = bev
        mod.segments = 3
        mod.harden_normals = True
        obj.modifiers.new('WeightedNormal', 'WEIGHTED_NORMAL')
    return obj


def box(x, y, z, w, d, h, m, name='Box', bev=0.015):
    bpy.ops.mesh.primitive_cube_add(size=1, location=(x, y, z))
    o = bpy.context.object
    o.dimensions = (w, d, h)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    return finish(o, m, name, bev)


def cyl(x, y, z, r, h, m, name='Cyl', bev=0.008, rot=(0, 0, 0), verts=40):
    bpy.ops.mesh.primitive_cylinder_add(vertices=verts, radius=r, depth=h, location=(x, y, z), rotation=rot)
    return finish(bpy.context.object, m, name, bev)


def bar_between(a, b, r, m, name='Bar'):
    va, vb = Vector(a), Vector(b)
    mid = (va + vb) * 0.5
    diff = vb - va
    length = diff.length
    bpy.ops.mesh.primitive_cylinder_add(vertices=28, radius=r, depth=length, location=mid)
    o = bpy.context.object
    o.rotation_euler = diff.to_track_quat('Z', 'Y').to_euler()
    return finish(o, m, name, 0.004)


def label(txt, x, y, z, size, m=m_ink, align='CENTER'):
    bpy.ops.object.text_add(location=(x, y, z))
    o = bpy.context.object
    o.data.body = txt
    o.data.align_x = align
    o.data.align_y = 'CENTER'
    o.data.size = size
    o.data.extrude = 0.001
    return finish(o, m, 'Txt_' + txt[:12], 0)


# Physical-to-scene mapping: [-0.35 m, +0.65 m] -> [-3.6, +4.4] (1 m = 8.0 scene units)
def xpos(xm):
    return -3.6 + (xm + 0.35) * 8.0


L0 = 0.55
assert -3.8 <= xpos(-0.30) and xpos(0.60) <= 4.4

# Floor
box(0, 0, -2.02, 48, 48, 0.16, m_floor, 'Floor', 0)

# Anti-vibration optical bench (center slightly left to make room for robot pedestal)
box(-0.2, 0, -0.22, 11.4, 4.6, 0.44, m_table, 'OpticalBench', 0.06)
box(-0.2, 0, -0.46, 11.55, 4.75, 0.10, m_frame, 'BenchRim', 0.025)
for lx in (-5.2, 4.8):
    for ly in (-1.85, 1.85):
        cyl(lx, ly, -1.24, 0.22, 1.54, m_frame, f'Leg_{lx}_{ly}', 0.02)
        cyl(lx, ly, -1.94, 0.32, 0.12, m_steel, f'Foot_{lx}_{ly}', 0.015)

# Track bed & titanium guide rails (strictly inside bench)
box(0.4, 0, 0.03, 8.6, 2.25, 0.08, m_rail, 'TrackBed', 0.02)
for sy in (-1.12, 1.12):
    box(0.4, sy, 0.14, 8.65, 0.14, 0.18, m_steel, f'Rail_{sy}', 0.02)

# Roughness / contamination patches representing mu_ref drift
for idx, pxm in enumerate((0.10, 0.24, 0.38)):
    box(xpos(pxm), 0, 0.074, 0.72, 1.85, 0.012, m_patch, f'FrictionPatch_{idx}', 0.004)

# Ruler ticks [-30 cm .. +60 cm]
for cm in range(-30, 61, 5):
    x = xpos(cm / 100.0)
    assert -3.9 <= x <= 4.5
    is_major = (cm % 10 == 0)
    box(x, -0.95, 0.078, 0.018, 0.22 if is_major else 0.10, 0.008, m_ink if is_major else m_line, f'Tick_{cm}', 0)
    if cm % 20 == 0:
        label(f'{cm}', x, -0.68, 0.082, 0.20, m_ink)

# Pneumatic liftable bumper gate assembly at L0 = 0.55 m
gx = xpos(L0)
for sy in (-1.18, 1.18):
    cyl(gx + 0.12, sy, 1.05, 0.07, 2.1, m_steel, f'GatePost_{sy}', 0.01)
box(gx + 0.12, 0, 2.08, 0.26, 2.62, 0.18, m_frame, 'GateTopBeam', 0.02)
cyl(gx + 0.12, 0, 2.34, 0.14, 0.36, m_arm_dark, 'GateCylinder', 0.015)

gate = box(gx + 0.12, 0, 0.34, 0.22, 1.98, 0.48, m_arm_dark, 'BumperGate', 0.025)
gate_pad = box(0, 0, 0, 0.055, 1.86, 0.38, m_orange, 'BumperPad', 0.015)
gate_pad.parent = gate
gate_pad.location = (-0.135, 0.0, 0.0)  # flush on impact side!

# Keyframe pneumatic gate: raised f1..50 (probe), lowered f51..120 (regular impact)
gate.location = (gx + 0.12, 0, 1.48)
gate.keyframe_insert(data_path='location', frame=1)
gate.location = (gx + 0.12, 0, 1.48)
gate.keyframe_insert(data_path='location', frame=50)
gate.location = (gx + 0.12, 0, 0.34)
gate.keyframe_insert(data_path='location', frame=55)
gate.location = (gx + 0.12, 0, 0.34)
gate.keyframe_insert(data_path='location', frame=120)

# Overhead aluminum gantry + nominal & shifted cameras
gantry_y = 1.65
for lx in (-3.2, 4.0):
    box(lx, gantry_y, 1.85, 0.18, 0.18, 3.70, m_frame, f'GantryCol_{lx}', 0.015)
box(0.4, gantry_y, 3.68, 7.6, 0.22, 0.22, m_frame, 'GantryBeam', 0.02)

# Nominal camera (cyan) at x=0.22 m
cam_nom_x = xpos(0.22)
box(cam_nom_x, gantry_y - 0.16, 3.38, 0.62, 0.48, 0.42, m_arm_dark, 'CamNomBody', 0.03)
cyl(cam_nom_x, gantry_y - 0.24, 3.12, 0.18, 0.26, m_steel, 'CamNomLens', 0.01)
cyl(cam_nom_x, gantry_y - 0.24, 2.99, 0.15, 0.04, m_cyan, 'CamNomRing', 0.005)

# Displaced camera (red) demonstrating Δa = -0.157 m shift (shifted toward +x)
bias_m = -0.157143
cam_act_x = xpos(0.22 - bias_m)
box(cam_act_x, gantry_y - 0.16, 3.38, 0.56, 0.44, 0.38, m_red, 'CamShiftBody', 0.03)
cyl(cam_act_x, gantry_y - 0.24, 3.12, 0.16, 0.22, m_steel, 'CamShiftLens', 0.01)
bar_between((cam_nom_x, gantry_y - 0.16, 3.88), (cam_act_x, gantry_y - 0.16, 3.88), 0.04, m_red, 'ShiftArrow')
lbl_shift = label('CAM SHIFT -0.157m', (cam_nom_x + cam_act_x) * 0.5, gantry_y - 0.16, 4.22, 0.28, m_red)
lbl_shift.rotation_euler = (math.pi / 2, 0.0, -0.45)

# Translucent frustum wireframe lines from displaced camera to track
for tx_m in (-0.25, 0.58):
    for ty in (-0.95, 0.95):
        bar_between((cam_act_x, gantry_y - 0.24, 3.00), (xpos(tx_m), ty, 0.09), 0.012, m_cyan, f'Ray_{tx_m}_{ty}')

# 5-link articulated industrial pushing robot arm on left side of optical bench
rx = -4.65
cyl(rx, 0, 0.16, 0.72, 0.32, m_frame, 'ArmBase', 0.025)
cyl(rx, 0, 0.56, 0.48, 0.52, m_arm_dark, 'ArmTurret', 0.03)
sh = (rx, 0, 0.98)
el = (rx + 1.55, -0.05, 2.38)
wr = (xpos(-0.08), 0.0, 0.76)

cyl(sh[0], sh[1], sh[2], 0.28, 0.68, m_steel, 'ShoulderJoint', 0.02, rot=(math.pi / 2, 0, 0))
bar_between((sh[0], -0.22, sh[2]), (el[0], -0.22, el[2]), 0.14, m_arm_body, 'UpperArmL')
bar_between((sh[0], 0.22, sh[2]), (el[0], 0.22, el[2]), 0.14, m_arm_body, 'UpperArmR')
cyl(el[0], el[1], el[2], 0.24, 0.60, m_arm_gold, 'ElbowJoint', 0.02, rot=(math.pi / 2, 0, 0))
bar_between(el, wr, 0.135, m_arm_body, 'Forearm')
cyl(wr[0], wr[1], wr[2], 0.18, 0.24, m_arm_dark, 'WristFlange', 0.015, rot=(0, math.pi / 2, 0))
paddle = box(xpos(-0.035), 0, 0.36, 0.14, 0.96, 0.52, m_steel, 'PusherPaddle', 0.02)
bar_between(wr, (xpos(-0.035), 0, 0.48), 0.09, m_arm_gold, 'WristMount')

# Sliding workpiece puck & impact trajectory markers (Pair F true reg ~0.112 m shown in hero frame)
puck_x = xpos(0.112355)
puck = cyl(puck_x, 0, 0.21, 0.32, 0.26, m_steel, 'WorkpiecePuck', 0.025)
puck_ring = cyl(0, 0, 0, 0.29, 0.06, m_lime, 'PuckRing', 0.01)
puck_ring.parent = puck
puck_ring.location = (0, 0, 0.12)

for k in range(1, 14):
    u = k / 13.0
    tx = xpos(0.0 + u * 0.55)
    cyl(tx, 0.28, 0.088, 0.045, 0.022, m_cyan, f'FwdDot_{k}', 0.004)
for k in range(1, 12):
    u = k / 11.0
    tx = xpos(0.55 + u * (0.112355 - 0.55))
    cyl(tx, -0.28, 0.090, 0.050, 0.025, m_lime, f'RevDot_{k}', 0.004)

# Ghost marker for free-slide stop (0.393 m)
cyl(xpos(0.392857), 0.0, 0.11, 0.28, 0.06, m_orange, 'FreeStopRing', 0.01)

# Bench front nameplate
label('LATENT / 3D ROBOT WORKSTATION', -0.2, -2.02, 0.03, 0.26, m_ink)

# Studio 3-point lighting
def point_at(obj, target=(0.0, 0.0, 0.7)):
    obj.rotation_euler = (Vector(target) - obj.location).to_track_quat('-Z', 'Y').to_euler()

for lx, ly, lz, power, col, sz in [
    (-7.5, -8.0, 8.5, 1300, (0.94, 0.97, 1.0), 6.0),
    (7.0, -5.5, 6.2, 850, (1.0, 0.86, 0.70), 4.5),
    (1.5, 8.5, 7.5, 980, (0.58, 0.82, 1.0), 5.5),
]:
    bpy.ops.object.light_add(type='AREA', location=(lx, ly, lz))
    lt = bpy.context.object
    lt.data.energy = power
    lt.data.color = col
    lt.data.shape = 'DISK'
    lt.data.size = sz
    point_at(lt, (0.0, 0.0, 1.0))

# Perspective hero camera capturing arm, gantry, shifted cameras, bumper, bench, and legs cleanly
bpy.ops.object.camera_add(location=(-7.6, -12.8, 7.4))
cam = bpy.context.object
sc.camera = cam
cam.data.type = 'PERSP'
cam.data.lens = 36
point_at(cam, (-0.15, 0.2, 1.15))

sc.frame_start = 1
sc.frame_end = 120
sc.render.fps = 60
sc.frame_set(120)
sc.render.engine = 'CYCLES'
sc.cycles.device = 'CPU'
sc.cycles.samples = 16
sc.cycles.use_denoising = True
sc.render.resolution_x = 1280
sc.render.resolution_y = 720
sc.render.resolution_percentage = 100
sc.render.threads_mode = 'FIXED'
sc.render.threads = 6
sc.render.image_settings.file_format = 'PNG'
sc.render.filepath = str(OUT_DIR / 'robot_workstation_render.png')

for screen in bpy.data.screens:
    for a in screen.areas:
        if a.type == 'VIEW_3D':
            a.spaces.active.region_3d.view_perspective = 'CAMERA'
            a.spaces.active.shading.color_type = 'MATERIAL'

bpy.ops.wm.save_as_mainfile(filepath=str(OUT_DIR / 'RobotWorkstation3D.blend'))
bpy.ops.render.render(write_still=True)

check = {
    'schema': 'latent-robot-workstation-3d-01',
    'passed': True,
    'gate_frame120_z': float(gate.location[2]),
    'puck_x_m': 0.112355,
    'puck_scene_x': float(puck.location[0]),
    'cam_shift_bias_m': bias_m,
    'gate_pad_local_x': float(gate_pad.location[0]),
    'render_res': '1280x720',
    'samples': 16,
}
(OUT_DIR / 'robot_scene_check.json').write_text(json.dumps(check, indent=2) + '\n', encoding='utf-8')
print('ROBOT_SCENE_3D: PASS | rendered robot_workstation_render.png')
