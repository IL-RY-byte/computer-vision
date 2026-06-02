"""
Генератор важких умов — Shahed, далека відстань, туман.
1200 зображень: 85% ніч / 15% сутінки.
Дрон малий (2-12% кадру), телеоб'єктив, хроматика, туман.

Запуск: Scripting → Open → Run Script
"""

import bpy
import bmesh  # type: ignore  — внутрішній модуль Blender
import math
import random
import os
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view

MODEL_PATH  = r"D:\recognition-project\source\model.fbx"
TEXTURE_DIR = r"D:\recognition-project\textures"
OUTPUT_DIR  = r"D:\recognition-project\dataset_hard"
HDRI_DIR    = r"D:\recognition-project\hdri"

NUM_RENDERS    = 1200
RENDER_WIDTH   = 640
RENDER_HEIGHT  = 640

USE_CYCLES     = True   # потрібен для об'ємного туману
RENDER_SAMPLES = 48     # 48 + denoise = хороший баланс швидкість/якість

NIGHT_RATIO = 0.85

# велика відстань → дрон малий у кадрі
CAMERA_DIST_MIN = 20
CAMERA_DIST_MAX = 85

LENS_MIN = 100
LENS_MAX = 380

ELEVATION_MIN = 4
ELEVATION_MAX = 70

# рівні туману (щільність): вага — ймовірність вибору
FOG_LEVELS = [
    (None,  0.20),   # без туману     — 20%
    (0.004, 0.30),   # легка димка    — 30%
    (0.018, 0.30),   # середній туман — 30%
    (0.055, 0.20),   # густий туман   — 20%
]

images_dir = os.path.join(OUTPUT_DIR, "images")
labels_dir = os.path.join(OUTPUT_DIR, "labels")
os.makedirs(images_dir, exist_ok=True)
os.makedirs(labels_dir, exist_ok=True)

bpy.ops.wm.read_factory_settings(use_empty=True)

print(f"\n[INFO] Імпортуємо: {MODEL_PATH}")
bpy.ops.import_scene.fbx(filepath=MODEL_PATH)

drone_objects = [obj for obj in bpy.context.scene.objects if obj.type == 'MESH']
print(f"[INFO] Мешів: {len(drone_objects)}")


def get_center(objects):
    verts = [obj.matrix_world @ v.co
             for obj in objects if obj.type == 'MESH'
             for v in obj.data.vertices]
    return sum(verts, Vector((0, 0, 0))) / len(verts) if verts else Vector()


drone_center = get_center(drone_objects)

TEXTURES = {
    "albedo":    ("shahed_131_mat_albedo.jpg",    "sRGB"),
    "normal":    ("shahed_131_mat_normal.png",    "Non-Color"),
    "roughness": ("shahed_131_mat_roughness.jpg", "Non-Color"),
    "metallic":  ("shahed_131_mat_metallic.jpg",  "Non-Color"),
    "ao":        ("shahed_131_mat_AO.jpg",        "Non-Color"),
}


def apply_pbr_material(objects):
    mat = bpy.data.materials.new("M_Shahed")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out  = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    def load(key):
        fname, cs = TEXTURES[key]
        path = os.path.join(TEXTURE_DIR, fname)
        if not os.path.exists(path):
            return None
        img = bpy.data.images.load(path, check_existing=True)
        img.colorspace_settings.name = cs
        n = nt.nodes.new("ShaderNodeTexImage")
        n.image = img
        return n

    albedo = load("albedo"); ao = load("ao")
    if albedo and ao:
        mix = nt.nodes.new("ShaderNodeMixRGB")
        mix.blend_type = 'MULTIPLY'
        mix.inputs["Fac"].default_value = 1.0
        nt.links.new(albedo.outputs["Color"], mix.inputs["Color1"])
        nt.links.new(ao.outputs["Color"],     mix.inputs["Color2"])
        nt.links.new(mix.outputs["Color"],    bsdf.inputs["Base Color"])
    elif albedo:
        nt.links.new(albedo.outputs["Color"], bsdf.inputs["Base Color"])

    rough = load("roughness"); metal = load("metallic"); normt = load("normal")
    if rough: nt.links.new(rough.outputs["Color"], bsdf.inputs["Roughness"])
    if metal: nt.links.new(metal.outputs["Color"], bsdf.inputs["Metallic"])
    if normt:
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nt.links.new(normt.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"],   bsdf.inputs["Normal"])

    for obj in objects:
        obj.data.materials.clear()
        obj.data.materials.append(mat)


cam_data = bpy.data.cameras.new("Camera")
cam_data.clip_end = 10000
cam_obj  = bpy.data.objects.new("Camera", cam_data)
bpy.context.scene.collection.objects.link(cam_obj)
bpy.context.scene.camera = cam_obj


def position_camera(cam, target, dist, elevation_deg, azimuth_deg):
    el = math.radians(elevation_deg)
    az = math.radians(azimuth_deg)
    cam.location = Vector((
        target.x + dist * math.cos(el) * math.cos(az),
        target.y + dist * math.cos(el) * math.sin(az),
        target.z + dist * math.sin(el),
    ))
    cam.rotation_euler = (target - cam.location).to_track_quat('-Z', 'Y').to_euler()


fog_obj = None


def setup_fog(density):
    """Об'ємний туман через Volume Scatter — фізично коректна модель Mie."""
    global fog_obj
    if fog_obj and fog_obj.name in bpy.data.objects:
        bpy.data.objects.remove(fog_obj, do_unlink=True)
    fog_obj = None
    if density is None:
        return

    # куб через прямий API — не залежить від активного об'єкта сцени
    mesh = bpy.data.meshes.new("FogMesh")
    bm   = bmesh.new()
    bmesh.ops.create_cube(bm, size=400)
    bm.to_mesh(mesh)
    bm.free()

    fog_obj = bpy.data.objects.new("FogVolume", mesh)
    bpy.context.scene.collection.objects.link(fog_obj)
    fog_obj.location = Vector((0, 0, 0))

    mat = bpy.data.materials.new("M_Fog")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out     = nt.nodes.new("ShaderNodeOutputMaterial")
    scatter = nt.nodes.new("ShaderNodeVolumeScatter")
    absorb  = nt.nodes.new("ShaderNodeVolumeAbsorption")
    add_s   = nt.nodes.new("ShaderNodeAddShader")

    # варіація ±30% від базової щільності
    actual = density * random.uniform(0.7, 1.3)
    scatter.inputs["Density"].default_value = actual
    scatter.inputs["Color"].default_value   = (0.88, 0.91, 1.0, 1)
    absorb.inputs["Density"].default_value  = actual * 0.12

    nt.links.new(scatter.outputs["Volume"], add_s.inputs[0])
    nt.links.new(absorb.outputs["Volume"],  add_s.inputs[1])
    nt.links.new(add_s.outputs["Shader"],   out.inputs["Volume"])

    fog_obj.data.materials.append(mat)
    fog_obj.display_type = 'WIRE'


def clear_lights():
    for obj in list(bpy.context.scene.objects):
        if obj.type == 'LIGHT':
            bpy.data.objects.remove(obj, do_unlink=True)


def add_light(name, ltype, energy, color=(1, 1, 1),
              location=(0, 0, 10), point_at=None, spot_size=None, size=None):
    d = bpy.data.lights.new(name, type=ltype)
    o = bpy.data.objects.new(name, d)
    bpy.context.scene.collection.objects.link(o)
    d.energy = energy
    d.color  = color
    o.location = Vector(location)
    if point_at is not None:
        o.rotation_euler = (Vector(point_at) - o.location).to_track_quat('-Z', 'Y').to_euler()
    if spot_size is not None:
        d.spot_size  = math.radians(spot_size)
        d.spot_blend = 0.12
    if size is not None:
        d.size = size
    return o


def setup_night_lights():
    clear_lights()
    el = math.radians(random.uniform(5, 40))
    az = math.radians(random.uniform(0, 360))
    add_light("Moon", 'SUN',
              energy=random.uniform(0.03, 0.25),
              color=(0.80, 0.87, 1.0),
              location=(20 * math.cos(el) * math.cos(az),
                        20 * math.cos(el) * math.sin(az),
                        20 * math.sin(el)),
              point_at=(0, 0, 0))
    if random.random() > 0.25:
        add_light("CityGlow", 'AREA',
                  energy=random.uniform(0.8, 4.0),
                  color=(1.0, 0.62, 0.28),
                  location=(0, 0, -25), size=80.0)
    if random.random() > 0.45:
        ang = random.uniform(0, math.tau)
        r   = random.uniform(10, 20)
        add_light("Searchlight", 'SPOT',
                  energy=random.uniform(500, 2500),
                  color=(0.95, 0.97, 1.0),
                  location=(drone_center.x + r * math.cos(ang),
                             drone_center.y + r * math.sin(ang),
                             drone_center.z - random.uniform(15, 30)),
                  point_at=drone_center,
                  spot_size=random.uniform(4, 18))


def setup_twilight_lights():
    """Сутінки: сонце біля горизонту, теплий оранжевий."""
    clear_lights()
    el = math.radians(random.uniform(2, 12))
    az = math.radians(random.uniform(0, 360))
    add_light("Sun", 'SUN',
              energy=random.uniform(0.3, 1.2),
              color=(1.0, 0.60, 0.30),
              location=(15 * math.cos(el) * math.cos(az),
                        15 * math.cos(el) * math.sin(az),
                        15 * math.sin(el)),
              point_at=(0, 0, 0))
    add_light("AmbientFill", 'AREA',
              energy=random.uniform(0.2, 0.6),
              color=(0.4, 0.5, 0.8),
              location=(0, 0, 20), size=50.0)


def setup_night_world():
    w = bpy.context.scene.world or bpy.data.worlds.new("World")
    bpy.context.scene.world = w
    w.use_nodes = True
    nt = w.node_tree
    nt.nodes.clear()
    bg  = nt.nodes.new("ShaderNodeBackground")
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg.inputs["Color"].default_value = (
        random.uniform(0.0005, 0.003),
        random.uniform(0.0005, 0.004),
        random.uniform(0.002,  0.010),
        1,
    )
    bg.inputs["Strength"].default_value = 1.0
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])


def setup_twilight_world():
    w = bpy.context.scene.world or bpy.data.worlds.new("World")
    bpy.context.scene.world = w
    w.use_nodes = True
    nt = w.node_tree
    nt.nodes.clear()
    sky = nt.nodes.new("ShaderNodeTexSky")
    bg  = nt.nodes.new("ShaderNodeBackground")
    out = nt.nodes.new("ShaderNodeOutputWorld")
    el  = math.radians(random.uniform(1, 12))
    az  = random.uniform(0, math.tau)
    try:
        sky.sky_type      = 'NISHITA'
        sky.sun_elevation = el
        sky.sun_rotation  = az
    except TypeError:
        sky.sky_type      = 'HOSEK_WILKIE'
        sky.sun_direction = (math.cos(el) * math.cos(az),
                             math.cos(el) * math.sin(az),
                             math.sin(el))
    bg.inputs["Strength"].default_value = random.uniform(0.3, 0.8)
    nt.links.new(sky.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])


# compositor: хроматична аберація + glare
scene = bpy.context.scene
comp_nodes   = {}
COMPOSITOR_OK = False


def setup_compositor():
    global COMPOSITOR_OK
    try:
        scene.use_nodes = True
        if scene.node_tree is None:
            bpy.ops.scene.use_nodes_set()
        tree = scene.node_tree
        if tree is None:
            return
        tree.nodes.clear()

        rl    = tree.nodes.new('CompositorNodeRLayers')
        glare = tree.nodes.new('CompositorNodeGlare')
        lens  = tree.nodes.new('CompositorNodeLensdist')
        comp  = tree.nodes.new('CompositorNodeComposite')

        glare.glare_type = 'FOG_GLOW'
        glare.quality    = 'MEDIUM'
        glare.threshold  = 0.8
        glare.size       = 6
        lens.use_fit     = True

        tree.links.new(rl.outputs["Image"],    glare.inputs["Image"])
        tree.links.new(glare.outputs["Image"], lens.inputs["Image"])
        tree.links.new(lens.outputs["Image"],  comp.inputs["Image"])

        comp_nodes['glare'] = glare
        comp_nodes['lens']  = lens
        COMPOSITOR_OK = True
        print("[INFO] Compositor: glare + хроматика активовані")
    except Exception as e:
        print(f"[WARN] Compositor пропущено: {e}")


setup_compositor()


def randomize_compositor(is_night):
    if not COMPOSITOR_OK:
        return
    # вночі більше хроматичної аберації
    disp = random.uniform(0.01, 0.06) if is_night else random.uniform(0.0, 0.02)
    comp_nodes['lens'].inputs["Dispersion"].default_value = disp
    comp_nodes['lens'].inputs["Distortion"].default_value = random.uniform(-0.04, 0.04)
    comp_nodes['glare'].threshold = random.uniform(0.6, 1.5) if is_night else 2.0


def get_yolo_bbox(objects, camera, scn):
    min_x = min_y =  1e9
    max_x = max_y = -1e9
    found = False
    for obj in objects:
        if obj.type != 'MESH':
            continue
        for v in obj.data.vertices:
            co = world_to_camera_view(scn, camera, obj.matrix_world @ v.co)
            if co.z <= 0:
                continue
            min_x = min(min_x, co.x); max_x = max(max_x, co.x)
            min_y = min(min_y, co.y); max_y = max(max_y, co.y)
            found = True
    if not found:
        return None
    min_x = max(0., min(1., min_x)); max_x = max(0., min(1., max_x))
    min_y = max(0., min(1., min_y)); max_y = max(0., min(1., max_y))
    w = max_x - min_x
    h = max_y - min_y
    # знижений поріг для малих об'єктів
    if w < 0.005 or h < 0.005:
        return None
    return (min_x + max_x) / 2, 1.0 - (min_y + max_y) / 2, w, h


scene.render.resolution_x = RENDER_WIDTH
scene.render.resolution_y = RENDER_HEIGHT
scene.render.image_settings.file_format = 'JPEG'
scene.render.image_settings.quality     = 88

scene.render.engine        = 'CYCLES'
scene.cycles.samples       = RENDER_SAMPLES
scene.cycles.use_denoising = True

try:
    scene.cycles.device = 'GPU'
    prefs = bpy.context.preferences.addons['cycles'].preferences
    prefs.compute_device_type = 'CUDA'
    prefs.get_devices()
    print("[INFO] Cycles GPU (CUDA)")
except Exception:
    scene.cycles.device = 'CPU'
    print("[INFO] Cycles CPU")

# збільшені кроки для якісного рендеру туману
scene.cycles.volume_step_rate  = 0.3
scene.cycles.volume_max_steps  = 256

print(f"\n[START] Генеруємо {NUM_RENDERS} HARDCORE кадрів\n")

generated = 0
attempts  = 0

while generated < NUM_RENDERS and attempts < NUM_RENDERS * 5:
    attempts += 1
    is_night = random.random() < NIGHT_RATIO

    apply_pbr_material(drone_objects)

    fog_density = random.choices(
        [item[0] for item in FOG_LEVELS],
        weights=[item[1] for item in FOG_LEVELS]
    )[0]
    setup_fog(fog_density)

    if is_night:
        setup_night_world()
        setup_night_lights()
        scene.view_settings.exposure = random.uniform(2.5, 5.0)
    else:
        setup_twilight_world()
        setup_twilight_lights()
        scene.view_settings.exposure = random.uniform(0.5, 2.0)

    randomize_compositor(is_night)

    elevation = random.uniform(ELEVATION_MIN, ELEVATION_MAX)
    azimuth   = random.uniform(0, 360)
    distance  = random.uniform(CAMERA_DIST_MIN, CAMERA_DIST_MAX)
    cam_data.lens = random.uniform(LENS_MIN, LENS_MAX)
    position_camera(cam_obj, drone_center, distance, elevation, azimuth)
    bpy.context.view_layer.update()

    bbox = get_yolo_bbox(drone_objects, cam_obj, scene)
    if bbox is None:
        continue

    # n=ніч, t=сутінки; fog=туман, clr=чисте небо
    suffix  = "n" if is_night else "t"
    fog_tag = "fog" if fog_density else "clr"
    name    = f"hard_{suffix}_{fog_tag}_{generated:05d}"
    img_path = os.path.join(images_dir, name + ".jpg")
    lbl_path = os.path.join(labels_dir, name + ".txt")

    scene.render.filepath = img_path
    bpy.ops.render.render(write_still=True)

    xc, yc, w, h = bbox
    with open(lbl_path, 'w') as f:
        f.write(f"0 {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")

    generated += 1
    if generated % 30 == 0 or generated <= 5:
        mode = "НІЧ" if is_night else "СУТІНКИ"
        fd   = f"{fog_density:.3f}" if fog_density else "ЧИСТО"
        print(f"[{generated:4d}/{NUM_RENDERS}] {mode} туман={fd} "
              f"dist={distance:.0f} lens={cam_data.lens:.0f}мм "
              f"bbox=({w * 100:.1f}%×{h * 100:.1f}%)")

print(f"\n[DONE] {generated} кадрів за {attempts} спроб")
print(f"  Зображення: {images_dir}")
print(f"  Мітки:      {labels_dir}")
