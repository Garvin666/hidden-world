"""GPU-accelerated (OPTIX RTX 4070) native 60fps HD Blender 5.2 animation.

240 native frames @ 60 fps = 4.00 s at 1280x720 HD:
  f1..120:   Pneumatic bumper UP -> 5-link IK arm pushes puck -> free slide to 0.393 m
  f121..240: Bumper DOWN at L0=0.55 m -> arm re-pushes -> impact & rebound to +0.112 m
"""
import json
import math
from pathlib import Path
import bpy
from mathutils import Vector

W3D_DIR = Path(__file__).resolve().parent
OUT_DIR = W3D_DIR / 'blender_out'
FRAMES_DIR = OUT_DIR / 'frames_60fps'
FRAMES_DIR.mkdir(parents=True, exist_ok=True)

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.world = bpy.data.worlds.new('WorkstationStudio')
sc.world.use_nodes = True
sc.world.node_tree.nodes['Background'].inputs[0].default_value = (0.045, 0.068, 0.095, 1.0)
sc.world.node_tree.nodes['Background'].inputs[1].default_value = 0.45


def enable_gpu(scene):
    scene.render.engine = 'CYCLES'
    prefs = bpy.context.preferences.addons['cycles'].preferences
    for backend in ('OPTIX', 'CUDA'):
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
            devs = [d for d in prefs.devices if d.type == backend]
            if devs:
                for d in prefs.devices:
                    d.use = (d.type == backend)
                scene.cycles.device = 'GPU'
                scene.cycles.denoiser = 'OPTIX' if backend == 'OPTIX' else 'OPENIMAGEDENOISE'
                scene.cycles.use_denoising = True
                print(f'GPU_ENABLED: {backend} ({devs[0].name})')
                return backend
        except Exception as exc:
            print(f'GPU_FALLBACK from {backend}: {exc}')
    scene.cycles.device = 'CPU'
    scene.cycles.use_denoising = True
    return 'CPU'


def mat(name, hex_col, metal=0.0, rough=0.38, emit=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    rgb = tuple((x / 255.0) ** 2.2 for x in bytes.fromhex(hex_col)) + (1.0,)
    p = m.node_tree.nodes.get('Principled BSDF')
    p.inputs['Base Color'].default_value = rgb
    p.inputs['Metallic'].default_value = metal
    p.inputs['Roughness'].default_value = rough
    p.inputs['Emission Color'].default_value = rgb
    p.inputs['Emission Strength'].default_value = emit
    m.diffuse_color = rgb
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


def finish(obj, m, name, bev=0.014):
    obj.name = name
    obj.data.materials.append(m)
    if bev > 0:
        mod = obj.modifiers.new('Bevel', 'BEVEL')
        mod.width = bev
        mod.segments = 2
        mod.harden_normals = True
        obj.modifiers.new('WeightedNormal', 'WEIGHTED_NORMAL')
    return obj


def box(x, y, z, w, d, h, m, name='Box', bev=0.014):
    bpy.ops.mesh.primitive_cube_add(size=1, location=(x, y, z))
    o = bpy.context.object
    o.dimensions = (w, d, h)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    return finish(o, m, name, bev)


def cyl(x, y, z, r, h, m, name='Cyl', bev=0.008, rot=(0, 0, 0), verts=32):
    bpy.ops.mesh.primitive_cylinder_add(vertices=verts, radius=r, depth=h, location=(x, y, z), rotation=rot)
    return finish(bpy.context.object, m, name, bev)


def unit_rod(r, m, name='Rod'):
    bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=r, depth=1.0, location=(0, 0, 0))
    return finish(bpy.context.object, m, name, 0.003)


def place_rod(obj, a, b, frame):
    va, vb = Vector(a), Vector(b)
    mid = (va + vb) * 0.5
    diff = vb - va
    obj.location = mid
    obj.rotation_euler = diff.to_track_quat('Z', 'Y').to_euler()
    obj.scale = (1.0, 1.0, max(0.01, diff.length))
    obj.keyframe_insert(data_path='location', frame=frame)
    obj.keyframe_insert(data_path='rotation_euler', frame=frame)
    obj.keyframe_insert(data_path='scale', frame=frame)


def label(txt, x, y, z, size, m=m_ink, align='CENTER'):
    bpy.ops.object.text_add(location=(x, y, z))
    o = bpy.context.object
    o.data.body = txt
    o.data.align_x = align
    o.data.align_y = 'CENTER'
    o.data.size = size
    o.data.extrude = 0.001
    return finish(o, m, 'Txt_' + txt[:12], 0)


def xpos(xm):
    return -3.6 + (xm + 0.35) * 8.0


L0 = 0.55
TRUE_FREE = 0.39285714285714296
TRUE_REG = 0.11235534076015741

box(0, 0, -2.02, 48, 48, 0.16, m_floor, 'Floor', 0)
box(-0.2, 0, -0.22, 11.4, 4.6, 0.44, m_table, 'OpticalBench', 0.05)
box(-0.2, 0, -0.46, 11.55, 4.75, 0.10, m_frame, 'BenchRim', 0.025)
for lx in (-5.2, 4.8):
    for ly in (-1.85, 1.85):
        cyl(lx, ly, -1.24, 0.22, 1.54, m_frame, f'Leg_{lx}_{ly}', 0.02)
        cyl(lx, ly, -1.94, 0.32, 0.12, m_steel, f'Foot_{lx}_{ly}', 0.015)

box(0.4, 0, 0.03, 8.6, 2.25, 0.08, m_rail, 'TrackBed', 0.02)
for sy in (-1.12, 1.12):
    box(0.4, sy, 0.14, 8.65, 0.14, 0.18, m_steel, f'Rail_{sy}', 0.02)
for idx, pxm in enumerate((0.10, 0.24, 0.38)):
    box(xpos(pxm), 0, 0.074, 0.72, 1.85, 0.012, m_patch, f'FrictionPatch_{idx}', 0.004)
for cm in range(-30, 61, 5):
    x = xpos(cm / 100.0)
    is_major = (cm % 10 == 0)
    box(x, -0.95, 0.078, 0.018, 0.22 if is_major else 0.10, 0.008, m_ink if is_major else m_line, f'Tick_{cm}', 0)
    if cm % 20 == 0:
        label(f'{cm}', x, -0.68, 0.082, 0.20, m_ink)

gx = xpos(L0)
for sy in (-1.18, 1.18):
    cyl(gx + 0.12, sy, 1.05, 0.07, 2.1, m_steel, f'GatePost_{sy}', 0.01)
box(gx + 0.12, 0, 2.08, 0.26, 2.62, 0.18, m_frame, 'GateTopBeam', 0.02)
cyl(gx + 0.12, 0, 2.34, 0.14, 0.36, m_arm_dark, 'GateCylinder', 0.015)

gate = box(gx + 0.12, 0, 0.34, 0.22, 1.98, 0.48, m_arm_dark, 'BumperGate', 0.025)
gate_pad = box(0, 0, 0, 0.055, 1.86, 0.38, m_orange, 'BumperPad', 0.015)
gate_pad.parent = gate
gate_pad.location = (-0.135, 0.0, 0.0)

gantry_y = 1.65
for lx in (-3.2, 4.0):
    box(lx, gantry_y, 1.85, 0.18, 0.18, 3.70, m_frame, f'GantryCol_{lx}', 0.015)
box(0.4, gantry_y, 3.68, 7.6, 0.22, 0.22, m_frame, 'GantryBeam', 0.02)
cam_nom_x = xpos(0.22)
box(cam_nom_x, gantry_y - 0.16, 3.38, 0.62, 0.48, 0.42, m_arm_dark, 'CamNomBody', 0.03)
cyl(cam_nom_x, gantry_y - 0.24, 3.12, 0.18, 0.26, m_steel, 'CamNomLens', 0.01)
cyl(cam_nom_x, gantry_y - 0.24, 2.99, 0.15, 0.04, m_cyan, 'CamNomRing', 0.005)
bias_m = -0.157143
cam_act_x = xpos(0.22 - bias_m)
box(cam_act_x, gantry_y - 0.16, 3.38, 0.56, 0.44, 0.38, m_red, 'CamShiftBody', 0.03)
cyl(cam_act_x, gantry_y - 0.24, 3.12, 0.16, 0.22, m_steel, 'CamShiftLens', 0.01)
arrow = unit_rod(0.04, m_red, 'ShiftArrow')
place_rod(arrow, (cam_nom_x, gantry_y - 0.16, 3.88), (cam_act_x, gantry_y - 0.16, 3.88), 1)
lbl_shift = label('CAM SHIFT -0.157m', (cam_nom_x + cam_act_x) * 0.5, gantry_y - 0.16, 4.22, 0.28, m_red)
lbl_shift.rotation_euler = (math.pi / 2, 0.0, -0.45)

for tx_m in (-0.25, 0.58):
    for ty in (-0.95, 0.95):
        ray = unit_rod(0.012, m_cyan, f'Ray_{tx_m}_{ty}')
        place_rod(ray, (cam_act_x, gantry_y - 0.24, 3.00), (xpos(tx_m), ty, 0.09), 1)

rx = -4.65
cyl(rx, 0, 0.16, 0.72, 0.32, m_frame, 'ArmBase', 0.025)
cyl(rx, 0, 0.56, 0.48, 0.52, m_arm_dark, 'ArmTurret', 0.03)
sh = Vector((rx, 0.0, 0.98))
cyl(sh.x, sh.y, sh.z, 0.28, 0.68, m_steel, 'ShoulderJoint', 0.02, rot=(math.pi / 2, 0, 0))
L1, L2 = 2.45, 2.55

upper_l = unit_rod(0.135, m_arm_body, 'UpperArmL')
upper_r = unit_rod(0.135, m_arm_body, 'UpperArmR')
elbow_cap = cyl(0, 0, 0, 0.23, 0.60, m_arm_gold, 'ElbowJoint', 0.02, rot=(math.pi / 2, 0, 0))
forearm = unit_rod(0.130, m_arm_body, 'Forearm')
wrist_cap = cyl(0, 0, 0, 0.17, 0.22, m_arm_dark, 'WristFlange', 0.015, rot=(0, math.pi / 2, 0))
wrist_mount = unit_rod(0.085, m_arm_gold, 'WristMount')
paddle = box(0, 0, 0, 0.14, 0.96, 0.52, m_steel, 'PusherPaddle', 0.02)

puck = cyl(xpos(0.0), 0, 0.21, 0.32, 0.26, m_steel, 'WorkpiecePuck', 0.025)
puck_ring = cyl(0, 0, 0, 0.29, 0.06, m_lime, 'PuckRing', 0.01)
puck_ring.parent = puck
puck_ring.location = (0, 0, 0.12)

free_dots = [(xm, cyl(xpos(xm), 0.28, 0.09, 0.048, 0.024, m_cyan, f'FreeDot_{k}', 0.004))
             for k, xm in enumerate((i / 12.0 * TRUE_FREE for i in range(1, 13)), 1)]
rev_dots = [(xm, cyl(xpos(xm), -0.28, 0.09, 0.052, 0.026, m_lime, f'RevDot_{k}', 0.004))
            for k, xm in enumerate((L0 + i / 12.0 * (TRUE_REG - L0) for i in range(1, 13)), 1)]

label('LATENT / 3D ROBOT WORKSTATION  60FPS', -0.2, -2.02, 0.03, 0.24, m_ink)


def solve_ik_wrist(wx, wz):
    dx = wx - sh.x
    dz = wz - sh.z
    dist = max(0.3, min(L1 + L2 - 0.05, math.hypot(dx, dz)))
    ang = math.atan2(dz, dx)
    cos_b = max(-1.0, min(1.0, (L1 * L1 + dist * dist - L2 * L2) / (2.0 * L1 * dist)))
    el_ang = ang + math.acos(cos_b)
    return Vector((sh.x + L1 * math.cos(el_ang), 0.0, sh.z + L1 * math.sin(el_ang)))


def keyframe_arm(paddle_xm, f):
    px = xpos(paddle_xm)
    wrist = Vector((px - 0.42, 0.0, 0.72))
    el = solve_ik_wrist(wrist.x, wrist.z)
    place_rod(upper_l, (sh.x, -0.22, sh.z), (el.x, -0.22, el.z), f)
    place_rod(upper_r, (sh.x, 0.22, sh.z), (el.x, 0.22, el.z), f)
    elbow_cap.location = el
    elbow_cap.keyframe_insert(data_path='location', frame=f)
    place_rod(forearm, el, wrist, f)
    wrist_cap.location = wrist
    wrist_cap.keyframe_insert(data_path='location', frame=f)
    place_rod(wrist_mount, wrist, (px, 0.0, 0.44), f)
    paddle.location = (px, 0.0, 0.36)
    paddle.keyframe_insert(data_path='location', frame=f)


TOTAL_FRAMES = 240
for f in range(1, TOTAL_FRAMES + 1):
    # Normalize onto 0..1 corresponding to original 96-frame choreography
    s = 1.0 + (f - 1) * (95.0 / (TOTAL_FRAMES - 1))
    if s <= 48:
        gz = 1.48
    elif s <= 58:
        u = (s - 48.0) / 10.0
        gz = 1.48 + (0.34 - 1.48) * (u * u * (3 - 2 * u))
    else:
        gz = 0.34
    gate.location = (gx + 0.12, 0.0, gz)
    gate.keyframe_insert(data_path='location', frame=f)

    if s <= 48:
        if s <= 14:
            u = (s - 1.0) / 13.0
            pad_xm = -0.14 + 0.10 * (u * u * (3 - 2 * u))
            puck_xm = 0.0
        elif s <= 20:
            u = (s - 14.0) / 6.0
            pad_xm = -0.04 - 0.10 * u
            t_free = (s - 14.0) / 28.0
            puck_xm = TRUE_FREE * (2 * t_free - t_free * t_free)
        else:
            pad_xm = -0.14
            t_free = min(1.0, (s - 14.0) / 28.0)
            puck_xm = TRUE_FREE * (2 * t_free - t_free * t_free)
        rebound_active = False
    else:
        if s <= 58:
            pad_xm, puck_xm, rebound_active = -0.16, 0.0, False
        elif s <= 66:
            u = (s - 58.0) / 8.0
            pad_xm = -0.16 + 0.12 * (u * u * (3 - 2 * u))
            puck_xm, rebound_active = 0.0, False
        else:
            u = min(1.0, (s - 66.0) / 26.0)
            pad_xm = -0.04 - 0.12 * min(1.0, (s - 66.0) / 7.0)
            if u < 0.38:
                puck_xm, rebound_active = L0 * (u / 0.38), False
            else:
                k = (u - 0.38) / 0.62
                puck_xm = L0 + (TRUE_REG - L0) * (1.0 - (1.0 - k) * (1.0 - k))
                rebound_active = True

    sx_puck = xpos(puck_xm)
    assert -3.8 <= sx_puck <= 4.4
    puck.location = (sx_puck, 0.0, 0.21)
    puck.keyframe_insert(data_path='location', frame=f)
    keyframe_arm(pad_xm, f)

    for xm, dot in free_dots:
        sv = 1.0 if ((s <= 48 and puck_xm >= xm - 0.005) or (49 <= s <= 52)) else 0.001
        dot.scale = (sv, sv, sv)
        dot.keyframe_insert(data_path='scale', frame=f)
    for xm, dot in rev_dots:
        sv = 1.0 if (s >= 76 and rebound_active and puck_xm <= xm + 0.005) else 0.001
        dot.scale = (sv, sv, sv)
        dot.keyframe_insert(data_path='scale', frame=f)


def point_at(obj, target=(0.0, 0.0, 0.8)):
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

bpy.ops.object.camera_add(location=(-7.6, -12.8, 7.4))
cam = bpy.context.object
sc.camera = cam
cam.data.type = 'PERSP'
cam.data.lens = 35
for f in (1, 120, 240):
    t = (f - 1) / 239.0
    cam.location = (-7.6 + 1.2 * t, -13.0 + 0.5 * math.sin(t * math.pi), 7.5 - 0.3 * t)
    point_at(cam, (-0.15, 0.2, 1.15))
    cam.keyframe_insert(data_path='location', frame=f)
    cam.keyframe_insert(data_path='rotation_euler', frame=f)

backend = enable_gpu(sc)
sc.frame_start = 1
sc.frame_end = TOTAL_FRAMES
sc.render.fps = 60
sc.cycles.samples = 12
sc.render.resolution_x = 1280
sc.render.resolution_y = 720
sc.render.resolution_percentage = 100
sc.render.image_settings.file_format = 'PNG'
sc.render.filepath = str(FRAMES_DIR / 'frame_')

bpy.ops.wm.save_as_mainfile(filepath=str(OUT_DIR / 'RobotWorkstation3D_60fps.blend'))
bpy.ops.render.render(animation=True)

meta = {
    'schema': 'latent-robot-video-60fps-01',
    'backend': backend,
    'frames': TOTAL_FRAMES,
    'fps': 60,
    'duration_s': 4.0,
    'resolution': '1280x720',
    'samples': 12,
    'true_free_m': TRUE_FREE,
    'true_reg_m': TRUE_REG,
}
(OUT_DIR / 'video_60fps_meta.json').write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
print(f'ROBOT_60FPS_FRAMES: PASS | backend={backend} | frames={TOTAL_FRAMES} | 1280x720 @ 60fps')
