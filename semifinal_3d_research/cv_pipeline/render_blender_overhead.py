"""Blender 5.x GPU ray-traced overhead camera frame generator for Dev 3 CV verification.

Renders 1280x720 Cycles GPU (OPTIX/CUDA -> CPU fallback) overhead frames using an
orthographic camera calibrated EXACTLY to `cv_pipeline.overhead_renderer.LEGACY_CAL`:
  - x_center = 0.30 m, ortho_scale = 1.92 m -> [-0.45 m, +1.05 m] maps to [140 px, 1140 px].
  - NEVER receives hidden world physics (mu, e, tilt_deg) -> guaranteed zero leakage.
  - Note: eval_blender_frames.py explicitly selects LEGACY_CAL when decoding these archival frames.

Run via:
  blender --background --factory-startup --offline-mode --python render_blender_overhead.py
"""

from __future__ import annotations

import json
from pathlib import Path

import bpy

CV_DIR = Path(__file__).resolve().parent
OUT_DIR = CV_DIR / "blender_frames"
IMG_DIR = OUT_DIR / "images"
IMG_DIR.mkdir(parents=True, exist_ok=True)


def enable_gpu(scene) -> str:
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for backend in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
            gpus = [d for d in prefs.devices if d.type == backend]
            if gpus:
                for d in prefs.devices:
                    d.use = d.type == backend
                scene.cycles.device = "GPU"
                scene.cycles.use_denoising = True
                return backend
        except Exception:
            continue
    scene.cycles.device = "CPU"
    scene.cycles.use_denoising = True
    return "CPU"


def make_mat(name: str, hex_col: str, metal: float = 0.0, rough: float = 0.4, emit: float = 0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    rgb = tuple((x / 255.0) ** 2.2 for x in bytes.fromhex(hex_col)) + (1.0,)
    p = m.node_tree.nodes.get("Principled BSDF")
    p.inputs["Base Color"].default_value = rgb
    p.inputs["Metallic"].default_value = metal
    p.inputs["Roughness"].default_value = rough
    p.inputs["Emission Color"].default_value = rgb
    p.inputs["Emission Strength"].default_value = emit
    return m


def add_box(x, y, z, sx, sy, sz, mat, name):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(x, y, z))
    o = bpy.context.object
    o.name = name
    o.dimensions = (sx, sy, sz)
    o.data.materials.append(mat)
    return o


def add_cyl(x, y, z, r, h, mat, name):
    bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=r, depth=h, location=(x, y, z))
    o = bpy.context.object
    o.name = name
    o.data.materials.append(mat)
    return o


def main() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    backend = enable_gpu(sc)

    sc.render.resolution_x = 1280
    sc.render.resolution_y = 720
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = "PNG"
    sc.cycles.samples = 16
    sc.cycles.seed = 20261231
    sc.cycles.use_animated_seed = False
    sc.view_settings.view_transform = "Standard"

    sc.world = bpy.data.worlds.new("OverheadStudio")
    sc.world.use_nodes = True
    sc.world.node_tree.nodes["Background"].inputs[0].default_value = (0.015, 0.025, 0.035, 1.0)
    sc.world.node_tree.nodes["Background"].inputs[1].default_value = 0.6

    m_bench = make_mat("OpticalTop", "131d24", metal=0.1, rough=0.6)
    m_track = make_mat("TrackBed", "1b2830", metal=0.15, rough=0.5)
    m_rail = make_mat("RailSteel", "8fa1a8", metal=0.85, rough=0.25)
    m_puck = make_mat("IonLime", "b6f18e", metal=0.05, rough=0.35, emit=0.35)
    m_wall = make_mat("GateOrange", "ff8c42", metal=0.10, rough=0.35, emit=0.35)

    # Optical bench & track centered at x=0.30 m (1 Blender unit = 1 meter!)
    add_box(0.30, 0.0, -0.05, 1.72, 0.65, 0.10, m_bench, "Bench")
    add_box(0.30, 0.0, 0.005, 1.62, 0.17, 0.01, m_track, "TrackBed")
    add_box(0.30, -0.095, 0.015, 1.62, 0.016, 0.022, m_rail, "RailFront")
    add_box(0.30,  0.095, 0.015, 1.62, 0.016, 0.022, m_rail, "RailBack")

    # Overhead studio area light (balanced exposure so IonLime & GateOrange retain true chroma)
    bpy.ops.object.light_add(type="AREA", location=(0.30, 0.0, 1.80))
    light = bpy.context.object
    light.data.energy = 18.0
    light.data.size = 1.6

    # Orthographic overhead camera calibrated strictly to LEGACY_CAL ([-0.45, +1.05] m)
    bpy.ops.object.camera_add(location=(0.30, 0.0, 2.0), rotation=(0.0, 0.0, 0.0))
    cam = bpy.context.object
    cam.data.type = "ORTHO"
    cam.data.sensor_fit = "HORIZONTAL"
    cam.data.ortho_scale = 1.92  # 1.50 m across 1000 px -> 1.92 m across 1280 px
    sc.camera = cam

    # Movable puck (radius 0.027 m -> 18 px at 666.67 px/m) & liftable bumper gate
    puck = add_cyl(0.0, 0.0, 0.025, 0.027, 0.030, m_puck, "Puck")
    gate = add_box(0.55 + 0.014, 0.0, 0.030, 0.028, 0.16, 0.050, m_wall, "BumperGate")

    cases = [
        {"frame_id": "bl_p2_ood", "phase": "regular", "x_cam_m": -0.260, "wall_m": 0.55, "twin_pair_id": None},
        {"frame_id": "bl_p0_reg", "phase": "regular", "x_cam_m": 0.112, "wall_m": 0.55, "twin_pair_id": None},
        {"frame_id": "bl_free", "phase": "probe", "x_cam_m": 0.393, "wall_m": None, "twin_pair_id": None},
        {"frame_id": "bl_p7_exec", "phase": "execute", "x_cam_m": 0.604, "wall_m": None, "twin_pair_id": None},
        # Counterfactual no-contact twin pair (same observable state, different hidden e)
        {"frame_id": "bl_twin_00_a", "phase": "probe", "x_cam_m": 0.220, "wall_m": 0.55, "twin_pair_id": "bl_pair_00"},
        {"frame_id": "bl_twin_00_b", "phase": "probe", "x_cam_m": 0.220, "wall_m": 0.55, "twin_pair_id": "bl_pair_00"},
    ]

    manifest = {"backend": backend, "blender_version": bpy.app.version_string, "frames": []}
    for c in cases:
        puck.location.x = c["x_cam_m"]
        if c["wall_m"] is not None:
            gate.location.x = c["wall_m"] + 0.014
            gate.location.z = 0.030
            gate.hide_render = False
        else:
            gate.hide_render = True
        rel = f"images/{c['frame_id']}.png"
        sc.render.filepath = str(OUT_DIR / rel)
        bpy.ops.render.render(write_still=True)
        manifest["frames"].append(
            {
                "frame_id": c["frame_id"],
                "phase": c["phase"],
                "image_path": rel,
                "x_cam_true_m": c["x_cam_m"],
                "wall_present": c["wall_m"] is not None,
                "twin_pair_id": c["twin_pair_id"],
            }
        )

    (OUT_DIR / "blender_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"BLENDER_OVERHEAD_DONE | backend={backend} | frames={len(cases)}")


if __name__ == "__main__":
    main()
