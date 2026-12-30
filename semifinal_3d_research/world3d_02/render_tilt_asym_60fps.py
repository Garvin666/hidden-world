"""GPU-accelerated (OPTIX RTX 4070) native 60fps HD Blender 5.2 tilt-asymmetry animation.

180 native frames @ 60 fps = 3.00 s at 1280x720 HD:
  TiltedRig empty rotated +5.2 deg around Y (+x downhill, -x uphill) keeps bench,
  rails, gate, 5-link IK arm, puck, and trail dots strictly flush with zero height error.
  Floor grid and cyan 0-deg reference bar remain strictly horizontal.
  - f1..90:   Bumper UP -> arm pushes +x downhill -> cancelled stop at +0.533 m (cyan dots)
  - f91..180: Puck resets to 0 -> reverse actuator pushes -x uphill (-J_rev) ->
              abrupt halt at -0.157 m (orange-red dots) vs cyan symmetric -0.275 m ring
"""
import json
import math
from pathlib import Path
import bpy
from mathutils import Vector

W3D_DIR = Path(__file__).resolve().parent
OUT_DIR = W3D_DIR / 'blender_out'
FRAMES_DIR = OUT_DIR / 'frames_tilt_60fps'
FRAMES_DIR.mkdir(parents=True, exist_ok=True)

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.world = bpy.data.worlds.new('TiltStudio')
sc.world.use_nodes = True
sc.world.node_tree.nodes['Background'].inputs[0].default_value = (0.042, 0.064, 0.090, 1.0)
sc.world.node_tree.nodes['Background'].inputs[1].default_value = 0.48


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


m_floor = mat('Floor', '0b1217', 0.05, 0.80)
m_frame = mat('AluFrame', '2c3740', 0.80, 0.30)
m_steel = mat('Steel', '8fa1a8', 0.92, 0.22)
m_table = mat('OpticalTop', '131e26', 0.14, 0.54)
m_rail = mat('TrackBed', '1b2932', 0.22, 0.45)
m_arm_dark = mat('ArmHousing', '32424d', 0.65, 0.28)
m_arm_body = mat('ArmShell', 'b5c7ce', 0.72, 0.24)
m_arm_gold = mat('ArmAccent', 'd99546', 0.55, 0.26)
m_lime = mat('IonLime', 'b6f18e', 0.18, 0.25, 0.95)
m_cyan = mat('SensorCyan', '78dcff', 0.15, 0.25, 1.05)
m_orange = mat('WarnOrange', 'ff7a45', 0.20, 0.25, 1.10)
m_red = mat('StopRed', 'ff5548', 0.18, 0.26, 1.15)
m_ink = mat('TickInk', 'b4cad4', 0.05, 0.42, 0.28)
m_line = mat('TickMinor', '475b66', 0.30, 0.42)
m_patch = mat('FrictionPatch', '3f5d38', 0.05, 0.90, 0.20)
m_grid = mat('FloorGrid', '1f323d', 0.10, 0.65)


def finish(obj, m, name, bev=0.012, parent=None):
    obj.name = name
    obj.data.materials.append(m)
    if bev > 0:
        mod = obj.modifiers.new('Bevel', 'BEVEL')
        mod.width = bev
        mod.segments = 2
        mod.harden_normals = True
        obj.modifiers.new('WeightedNormal', 'WEIGHTED_NORMAL')
    if parent is not None:
        obj.parent = parent
    return obj


def box(x, y, z, w, d, h, m, name='Box', bev=0.012, parent=None):
    bpy.ops.mesh.primitive_cube_add(size=1, location=(x, y, z))
    o = bpy.context.object
    o.dimensions = (w, d, h)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    return finish(o, m, name, bev, parent)


def cyl(x, y, z, r, h, m, name='Cyl', bev=0.008, rot=(0, 0, 0), verts=32, parent=None):
    bpy.ops.mesh.primitive_cylinder_add(vertices=verts, radius=r, depth=h, location=(x, y, z), rotation=rot)
    return finish(bpy.context.object, m, name, bev, parent)


def torus(x, y, z, R, r, m, name='Ring', parent=None):
    bpy.ops.mesh.primitive_torus_add(major_radius=R, minor_radius=r, location=(x, y, z), major_segments=40, minor_segments=12)
    return finish(bpy.context.object, m, name, 0, parent)


def unit_rod(r, m, name='Rod', parent=None):
    bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=r, depth=1.0, location=(0, 0, 0))
    return finish(bpy.context.object, m, name, 0.003, parent)


def place_rod(obj, a, b, frame=None):
    va, vb = Vector(a), Vector(b)
    mid = (va + vb) * 0.5
    diff = vb - va
    obj.location = mid
    obj.rotation_euler = diff.to_track_quat('Z', 'Y').to_euler()
    obj.scale = (1.0, 1.0, max(0.01, diff.length))
    if frame is not None:
        obj.keyframe_insert(data_path='location', frame=frame)
        obj.keyframe_insert(data_path='rotation_euler', frame=frame)
        obj.keyframe_insert(data_path='scale', frame=frame)


def label(txt, x, y, z, size, m=m_ink, align='CENTER', rot=(0, 0, 0), parent=None):
    bpy.ops.object.text_add(location=(x, y, z), rotation=rot)
    o = bpy.context.object
    o.data.body = txt
    o.data.align_x = align
    o.data.align_y = 'CENTER'
    o.data.size = size
    o.data.extrude = 0.002
    return finish(o, m, 'Txt_' + txt[:12], 0, parent)


def xpos(xm):
    return -3.6 + (xm + 0.35) * 8.0


# Physics constants matching Round 3 (+5.2 deg downhill tilt, mu=0.35)
G, MU_T, TH_DEG, L0 = 9.81, 0.35, 5.2, 0.55
TH_RAD = math.radians(TH_DEG)
A_PLUS = G * (MU_T * math.cos(TH_RAD) - math.sin(TH_RAD))
A_MINUS = G * (MU_T * math.cos(TH_RAD) + math.sin(TH_RAD))
J_FWD = math.sqrt(2.0 * 0.25 * G * 0.55)
J_REV = math.sqrt(2.0 * 0.25 * G * 0.275)
FWD_STOP_M = (J_FWD * J_FWD) / (2.0 * A_PLUS)    # ~0.533 m
REV_STOP_M = -(J_REV * J_REV) / (2.0 * A_MINUS)  # ~-0.1565 m
SYM_REV_M = -0.275

# Strictly horizontal world elements (0 deg)
box(0, 0, -2.05, 52, 52, 0.16, m_floor, 'Floor', 0)
for gx_line in range(-8, 9, 2):
    box(gx_line, 0, -1.96, 0.03, 18, 0.01, m_grid, f'GridX_{gx_line}', 0)
for gy_line in range(-8, 9, 2):
    box(0, gy_line, -1.96, 18, 0.03, 0.01, m_grid, f'GridY_{gy_line}', 0)

# Horizontal 0-deg cyan reference datum bar & support posts
box(0.2, -2.42, -0.42, 11.4, 0.08, 0.08, m_cyan, 'HorizRefBar', 0.01)
for lx in (-5.2, 5.6):
    cyl(lx, -2.42, -1.24, 0.06, 1.56, m_frame, f'RefPost_{lx}', 0.008)
label('0.0 DEG HORIZONTAL DATUM', 3.4, -2.55, -0.10, 0.26, m_cyan, rot=(math.pi / 2, 0, 0.0))

# Main upright title banner in world space (cleared well above elbow height)
label('BENCH TILT +5.2 DEG | ASYMMETRIC PROBE', 0.65, 1.2, 4.28, 0.42, m_ink, rot=(math.pi / 2, 0, -0.08))

# Central pivot empty rotated +5.2 deg around Y (+x DOWN, -x UP)
rig = bpy.data.objects.new('TiltedRig', None)
sc.collection.objects.link(rig)
rig.location = (0.0, 0.0, 0.0)
rig.rotation_euler = (0.0, TH_RAD, 0.0)

# All bench/track/arm/puck components live inside TiltedRig local coordinates
box(-0.2, 0, -0.22, 11.4, 4.4, 0.44, m_table, 'OpticalBench', 0.04, rig)
box(-0.2, 0, -0.46, 11.55, 4.55, 0.10, m_frame, 'BenchRim', 0.02, rig)
for lx in (-5.2, 4.8):
    for ly in (-1.75, 1.75):
        cyl(lx, ly, -1.16, 0.22, 1.40, m_frame, f'Leg_{lx}_{ly}', 0.02, parent=rig)

box(0.4, 0, 0.03, 8.6, 2.25, 0.08, m_rail, 'TrackBed', 0.02, rig)
for sy in (-1.12, 1.12):
    box(0.4, sy, 0.14, 8.65, 0.14, 0.18, m_steel, f'Rail_{sy}', 0.02, rig)
for idx, pxm in enumerate((0.10, 0.25, 0.40)):
    box(xpos(pxm), 0, 0.074, 0.72, 1.85, 0.012, m_patch, f'FrictionPatch_{idx}', 0.004, rig)

for cm in range(-30, 61, 5):
    x = xpos(cm / 100.0)
    is_major = (cm % 10 == 0)
    box(x, -0.95, 0.078, 0.018, 0.22 if is_major else 0.10, 0.008, m_ink if is_major else m_line, f'Tick_{cm}', 0, rig)
    if cm % 20 == 0:
        label(f'{cm}', x, -0.68, 0.082, 0.18, m_ink, parent=rig)

# Raised pneumatic gate at L0=0.55 m (UP during both free-slide probes)
gx = xpos(L0)
for sy in (-1.18, 1.18):
    cyl(gx + 0.12, sy, 1.05, 0.07, 2.1, m_steel, f'GatePost_{sy}', 0.01, parent=rig)
box(gx + 0.12, 0, 2.08, 0.26, 2.62, 0.18, m_frame, 'GateTopBeam', 0.02, rig)
gate = box(gx + 0.12, 0, 1.56, 0.22, 1.98, 0.46, m_arm_dark, 'BumperGate', 0.02, rig)
gate_pad = box(-0.135, 0, 0, 0.055, 1.86, 0.36, m_orange, 'BumperPad', 0.012, gate)

# Symmetric -0.275 m ghost ring marker + unobstructed upright callouts
torus(xpos(SYM_REV_M), 0, 0.095, 0.33, 0.028, m_cyan, 'SymRevRing', rig)
label('SYM -0.275m', xpos(SYM_REV_M) - 0.15, -1.25, 0.96, 0.23, m_cyan, rot=(math.pi / 2, 0, -0.08), parent=rig)
label('STOP -0.157m', xpos(REV_STOP_M) + 0.58, 1.15, 1.02, 0.23, m_orange, rot=(math.pi / 2, 0, -0.08), parent=rig)
label('FWD +0.533m', xpos(FWD_STOP_M) - 0.30, 1.15, 0.88, 0.23, m_lime, rot=(math.pi / 2, 0, -0.08), parent=rig)

# Main left 5-link IK pusher arm (pushes +x downhill in f1..90)
rx = -4.65
cyl(rx, 0, 0.16, 0.72, 0.32, m_frame, 'ArmBase', 0.025, parent=rig)
cyl(rx, 0, 0.56, 0.48, 0.52, m_arm_dark, 'ArmTurret', 0.03, parent=rig)
sh = Vector((rx, 0.0, 0.98))
cyl(sh.x, sh.y, sh.z, 0.28, 0.68, m_steel, 'ShoulderJoint', 0.02, rot=(math.pi / 2, 0, 0), parent=rig)
L1, L2 = 2.45, 2.55
upper_l = unit_rod(0.135, m_arm_body, 'UpperArmL', rig)
upper_r = unit_rod(0.135, m_arm_body, 'UpperArmR', rig)
elbow_cap = cyl(0, 0, 0, 0.23, 0.60, m_arm_gold, 'ElbowJoint', 0.02, rot=(math.pi / 2, 0, 0), parent=rig)
forearm = unit_rod(0.130, m_arm_body, 'Forearm', rig)
wrist_cap = cyl(0, 0, 0, 0.17, 0.22, m_arm_dark, 'WristFlange', 0.015, rot=(0, math.pi / 2, 0), parent=rig)
wrist_mount = unit_rod(0.085, m_arm_gold, 'WristMount', rig)
paddle = box(0, 0, 0, 0.14, 0.96, 0.52, m_steel, 'PusherPaddle', 0.02, rig)

# Overhead retracting reverse probe actuator (pushes -x uphill in f91..180)
rev_ram = box(xpos(0.62), 0, 1.35, 0.22, 0.88, 0.44, m_orange, 'ReverseProbeRam', 0.02, rig)
rev_rod = cyl(0.32, 0, 0.04, 0.06, 0.60, m_steel, 'ReverseRamRod', 0.01, rot=(0, math.pi / 2, 0), parent=rev_ram)

# Workpiece puck flush on TrackBed top (z=0.07 -> puck center z=0.20, h=0.26)
puck = cyl(xpos(0.0), 0, 0.20, 0.32, 0.26, m_steel, 'WorkpiecePuck', 0.025, parent=rig)
puck_ring = cyl(0, 0, 0.12, 0.29, 0.06, m_lime, 'PuckRing', 0.01, parent=puck)

# Trail dots: cyan for downhill +x cancel run, orange-red for uphill -x reverse halt
fwd_dots = [(xm, cyl(xpos(xm), 0.26, 0.09, 0.048, 0.024, m_cyan, f'FwdDot_{k}', 0.004, parent=rig))
            for k, xm in enumerate((i / 14.0 * FWD_STOP_M for i in range(1, 15)), 1)]
rev_dots = [(xm, cyl(xpos(xm), -0.26, 0.095, 0.056, 0.028, m_red, f'RevDot_{k}', 0.004, parent=rig))
            for k, xm in enumerate((i / 8.0 * REV_STOP_M for i in range(1, 9)), 1)]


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


TOTAL_FRAMES = 180
for f in range(1, TOTAL_FRAMES + 1):
    if f <= 90:
        # Phase 1: downhill +x cancelled push -> stops at +0.533 m
        if f <= 18:
            u = (f - 1.0) / 17.0
            pad_xm = -0.15 + 0.11 * (u * u * (3 - 2 * u))
            puck_xm = 0.0
        elif f <= 74:
            u = (f - 18.0) / 56.0
            pad_xm = -0.04 - 0.11 * min(1.0, (f - 18.0) / 12.0)
            puck_xm = FWD_STOP_M * (1.0 - (1.0 - u) * (1.0 - u))
        else:
            pad_xm = -0.15
            puck_xm = FWD_STOP_M
        ram_loc = (xpos(0.62), 0.0, 1.38)
        rev_active = False
    else:
        # Phase 2: puck resets to 0.0, overhead reverse ram drops and pushes -x uphill
        pad_xm = -0.24
        if f <= 104:
            u = (f - 90.0) / 14.0
            puck_xm = 0.0
            s_u = u * u * (3 - 2 * u)
            ram_loc = (xpos(0.62 + (0.09 - 0.62) * s_u), 0.0, 1.38 + (0.34 - 1.38) * s_u)
            rev_active = False
        elif f <= 118:
            u = (f - 104.0) / 14.0
            s_u = u * u * (3 - 2 * u)
            ram_loc = (xpos(0.09 - 0.045 * s_u), 0.0, 0.34)
            puck_xm = 0.0
            rev_active = False
        else:
            u = min(1.0, (f - 118.0) / 40.0)
            retract = min(1.0, (f - 118.0) / 12.0)
            ram_loc = (xpos(0.045 + 0.09 * retract), 0.0, 0.34)
            puck_xm = REV_STOP_M * (1.0 - (1.0 - u) * (1.0 - u))
            rev_active = True

    sx = xpos(puck_xm)
    assert -3.6 <= sx <= 4.3, sx
    puck.location = (sx, 0.0, 0.20)
    puck.keyframe_insert(data_path='location', frame=f)
    rev_ram.location = ram_loc
    rev_ram.keyframe_insert(data_path='location', frame=f)
    keyframe_arm(pad_xm, f)

    for xm, dot in fwd_dots:
        sv = 1.0 if ((f <= 90 and puck_xm >= xm - 0.005) or (91 <= f <= 95)) else 0.001
        dot.scale = (sv, sv, sv)
        dot.keyframe_insert(data_path='scale', frame=f)
    for xm, dot in rev_dots:
        sv = 1.0 if (rev_active and puck_xm <= xm + 0.005) else 0.001
        dot.scale = (sv, sv, sv)
        dot.keyframe_insert(data_path='scale', frame=f)


def point_at(obj, target=(0.0, 0.0, 0.45)):
    obj.rotation_euler = (Vector(target) - obj.location).to_track_quat('-Z', 'Y').to_euler()


for lx, ly, lz, power, col, sz in [
    (-7.5, -8.5, 8.2, 1350, (0.94, 0.97, 1.0), 6.0),
    (7.2, -5.8, 6.0, 900, (1.0, 0.85, 0.70), 4.5),
    (1.2, 8.5, 7.2, 980, (0.58, 0.82, 1.0), 5.5),
]:
    bpy.ops.object.light_add(type='AREA', location=(lx, ly, lz))
    lt = bpy.context.object
    lt.data.energy = power
    lt.data.color = col
    lt.data.shape = 'DISK'
    lt.data.size = sz
    point_at(lt, (0.0, 0.0, 0.5))

bpy.ops.object.camera_add(location=(-1.8, -14.2, 4.4))
cam = bpy.context.object
sc.camera = cam
cam.data.type = 'PERSP'
cam.data.lens = 34
for f in (1, 90, 180):
    t = (f - 1) / 179.0
    cam.location = (-2.2 + 1.4 * t, -15.0 + 0.5 * math.sin(t * math.pi), 4.7 - 0.30 * t)
    point_at(cam, (-0.10, 0.0, 0.78))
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

bpy.ops.wm.save_as_mainfile(filepath=str(OUT_DIR / 'TiltAsymWorkstation_60fps.blend'))
bpy.ops.render.render(animation=True)

meta = {
    'schema': 'latent-tilt-asym-video-60fps-01',
    'backend': backend,
    'frames': TOTAL_FRAMES,
    'fps': 60,
    'duration_s': 3.0,
    'resolution': '1280x720',
    'samples': 12,
    'tilt_deg': TH_DEG,
    'mu_ref': MU_T,
    'a_plus_mps2': round(A_PLUS, 4),
    'a_minus_mps2': round(A_MINUS, 4),
    'fwd_stop_m': round(FWD_STOP_M, 4),
    'rev_stop_m': round(REV_STOP_M, 4),
    'sym_rev_m': SYM_REV_M,
}
(OUT_DIR / 'tilt_asym_60fps_meta.json').write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
print(f'TILT_ASYM_60FPS_FRAMES: PASS | backend={backend} | frames={TOTAL_FRAMES} | fwd={FWD_STOP_M:.3f}m | rev={REV_STOP_M:.3f}m')
