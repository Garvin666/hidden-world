"""GPU-accelerated (OPTIX RTX 4070) native 60fps render of LinkedTwinVerify.blend.

Renders 120 native frames @ 60 fps = 2.00 s at 960x600 without modifying the source .blend.
"""
import json
from pathlib import Path
import bpy

EXP_DIR = Path(__file__).resolve().parent
OUT_DIR = EXP_DIR / 'blender_out'
BLEND_PATH = OUT_DIR / 'LinkedTwinVerify.blend'
FRAMES_DIR = OUT_DIR / 'frames_60fps'
FRAMES_DIR.mkdir(parents=True, exist_ok=True)

bpy.ops.wm.open_mainfile(filepath=str(BLEND_PATH))
sc = bpy.context.scene
sc.render.engine = 'CYCLES'
prefs = bpy.context.preferences.addons['cycles'].preferences
backend = 'CPU'
for cand in ('OPTIX', 'CUDA'):
    try:
        prefs.compute_device_type = cand
        prefs.get_devices()
        devs = [d for d in prefs.devices if d.type == cand]
        if devs:
            for d in prefs.devices:
                d.use = (d.type == cand)
            sc.cycles.device = 'GPU'
            sc.cycles.denoiser = 'OPTIX' if cand == 'OPTIX' else 'OPENIMAGEDENOISE'
            sc.cycles.use_denoising = True
            backend = cand
            print(f'GPU_ENABLED: {cand} ({devs[0].name})')
            break
    except Exception as exc:
        print(f'GPU_FALLBACK from {cand}: {exc}')

sc.frame_start = 1
sc.frame_end = 120
sc.render.fps = 60
sc.cycles.samples = 12
sc.render.resolution_x = 960
sc.render.resolution_y = 600
sc.render.resolution_percentage = 100
sc.render.image_settings.file_format = 'PNG'
sc.render.filepath = str(FRAMES_DIR / 'frame_')

bpy.ops.render.render(animation=True)
meta = {
    'schema': 'latent-twin-video-60fps-01',
    'backend': backend,
    'frames': 120,
    'fps': 60,
    'duration_s': 2.0,
    'resolution': '960x600',
    'samples': 12,
}
(OUT_DIR / 'twin_video_60fps_meta.json').write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
print(f'TWIN_60FPS_FRAMES: PASS | backend={backend} | frames=120 | 960x600 @ 60fps')
