"""
Генератор екстремальної відстані — Shahed як темний силует.
1200 кадрів: максимальна відстань, мінімальна видимість.

Ключова техніка: місяць розміщується ЗА дроном → дрон видно як
темний силует на трохи підсвіченому небі.

Запуск: Scripting → Open → Run Script
"""

import bpy
import bmesh  # type: ignore
import math
import random
import os
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view

MODEL_PATH  = r"D:\recognition-project\source\model.fbx"
TEXTURE_DIR = r"D:\recognition-project\textures"
OUTPUT_DIR  = r"D:\recognition-project\dataset_ultra"
HDRI_DIR    = r"D:\recognition-project\hdri"

NUM_RENDERS    = 1200
RENDER_WIDTH   = 640
RENDER_HEIGHT  = 640
USE_CYCLES     = True
RENDER_SAMPLES = 48

# 90% нічних кадрів — силует краще видно вночі
NIGHT_RATIO = 0.90

LENS_MIN = 200
LENS_MAX = 600

ELEVATION_MIN = 3
ELEVATION_MAX = 65

# туман мінімальний — для читаємого силуету потрібне чисте небо
FOG_LEVELS = [
    (None,  0.50),  # чисто         — 50%
    (0.001, 0.30),  # легка димка   — 30%
    (0.005, 0.15),  # легкий туман  — 15%
    (0.015, 0.05),  # середній туман — 5%
]

# мінімальний розмір bbox — дуже дрібний об'єкт
MIN_BBOX = 0.002

images_dir = os.path.join(OUTPUT_DIR, "images")
labels_dir = os.path.join(OUTPUT_DIR, "labels")
os.makedirs(images_dir, exist_ok=True)
os.makedirs(labels_dir, exist_ok=True)

bpy.ops.wm.read_factory_settings(use_empty=True)

print(f"[INFO] Імпорт: {MODEL_PATH}")
bpy.ops.import_scene.fbx(filepath=MODEL_PATH)
drone_objects = [o for o in bpy.context.scene.objects if o.type == 'MESH']
print(f"[INFO] Мешів: {len(drone_objects)}")


def get_center(objects):
    verts = [o.matrix_world @ v.co for o in objects if o.type == 'MESH'
             for v in o.data.vertices]
    return sum(verts, Vector()) / len(verts) if verts else Vector()


drone_center = get_center(drone_objects)


def get_bbox_size(objects):
    """Розмір моделі по максимальній осі — для розрахунку відстані."""
    all_verts = [o.matrix_world @ v.co for o in objects if o.type == 'MESH'
                 for v in o.data.vertices]
    if not all_verts:
        return 1.0
    xs = [v.x for v in all_verts]
    ys = [v.y for v in all_verts]
    zs = [v.z for v in all_verts]
    return max(max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs))


drone_size = get_bbox_size(drone_objects)
print(f"[INFO] Розмір моделі: {drone_size:.2f} Blender-одиниць")

# відстань = КРАТНЕ розміру розмаху крил моделі:
# × 200-500 → ультра-далека (крихітний силует)
DIST_FACTOR_MIN = 200
DIST_FACTOR_MAX = 500

TEXTURES = {
    "albedo":    ("shahed_131_mat_albedo.jpg",    "sRGB"),
    "normal":    ("shahed_131_mat_normal.png",    "Non-Color"),
    "roughness": ("shahed_131_mat_roughness.jpg", "Non-Color"),
    "metallic":  ("shahed_131_mat_metallic.jpg",  "Non-Color"),
    "ao":        ("shahed_131_mat_AO.jpg",        "Non-Color"),
}


def apply_pbr():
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
        mx = nt.nodes.new("ShaderNodeMixRGB")
        mx.blend_type = 'MULTIPLY'
        mx.inputs["Fac"].default_value = 1.0
        nt.links.new(albedo.outputs["Color"], mx.inputs["Color1"])
        nt.links.new(ao.outputs["Color"],     mx.inputs["Color2"])
        nt.links.new(mx.outputs["Color"],     bsdf.inputs["Base Color"])
    elif albedo:
        nt.links.new(albedo.outputs["Color"], bsdf.inputs["Base Color"])

    rough = load("roughness"); metal = load("metallic"); normt = load("normal")
    if rough: nt.links.new(rough.outputs["Color"], bsdf.inputs["Roughness"])
    if metal: nt.links.new(metal.outputs["Color"], bsdf.inputs["Metallic"])
    if normt:
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nt.links.new(normt.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"],   bsdf.inputs["Normal"])
    for obj in drone_objects:
        obj.data.materials.clear()
        obj.data.materials.append(mat)


apply_pbr()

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
    global fog_obj
    if fog_obj and fog_obj.name in bpy.data.objects:
        bpy.data.objects.remove(fog_obj, do_unlink=True)
    fog_obj = None
    if density is None:
        return
    mesh = bpy.data.meshes.new("FogMesh")
    bm   = bmesh.new()
    bmesh.ops.create_cube(bm, size=600)
    bm.to_mesh(mesh)
    bm.free()
    fog_obj = bpy.data.objects.new("FogVolume", mesh)
    bpy.context.scene.collection.objects.link(fog_obj)
    mat = bpy.data.materials.new("M_Fog")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out  = nt.nodes.new("ShaderNodeOutputMaterial")
    scat = nt.nodes.new("ShaderNodeVolumeScatter")
    scat.inputs["Density"].default_value = density * random.uniform(0.7, 1.3)
    scat.inputs["Color"].default_value   = (0.90, 0.93, 1.0, 1)
    nt.links.new(scat.outputs["Volume"], out.inputs["Volume"])
    fog_obj.data.materials.append(mat)
    fog_obj.display_type = 'WIRE'


def clear_lights():
    for o in list(bpy.context.scene.objects):
        if o.type == 'LIGHT':
            bpy.data.objects.remove(o, do_unlink=True)


def setup_backlit_silhouette(cam_pos, is_night):
    """
    Місяць за дроном → читаємий темний силует.
    Вектор від дрона до камери інвертується — місяць ставимо з протилежного боку.
    """
    clear_lights()

    cam_dir = (cam_pos - drone_center).normalized()

    if is_night:
        # місяць у ПРОТИЛЕЖНОМУ від камери напрямку + трохи вгору
        moon_offset = -cam_dir + Vector((
            random.uniform(-0.3, 0.3),
            random.uniform(-0.3, 0.3),
            random.uniform(0.1, 0.5),
        ))
        moon_loc = moon_offset.normalized() * 100

        moon_d = bpy.data.lights.new("Moon", 'SUN')
        moon_o = bpy.data.objects.new("Moon", moon_d)
        bpy.context.scene.collection.objects.link(moon_o)
        moon_d.energy = random.uniform(0.25, 0.70)
        moon_d.color  = (0.80, 0.88, 1.0)
        moon_o.location = moon_loc
        moon_o.rotation_euler = (drone_center - moon_o.location).to_track_quat('-Z', 'Y').to_euler()

        # слабке міське підсвічування знизу
        if random.random() > 0.4:
            city_d = bpy.data.lights.new("City", 'AREA')
            city_o = bpy.data.objects.new("City", city_d)
            bpy.context.scene.collection.objects.link(city_o)
            city_d.energy = random.uniform(0.5, 2.5)
            city_d.color  = (1.0, 0.62, 0.28)
            city_d.size   = 80
            city_o.location = Vector((0, 0, -25))
            city_o.rotation_euler = (math.pi, 0, 0)
    else:
        # сутінки: сонце збоку-позаду дрона
        side_dir = Vector((-cam_dir.y, cam_dir.x, 0.15)).normalized()
        sun_d = bpy.data.lights.new("Sun", 'SUN')
        sun_o = bpy.data.objects.new("Sun", sun_d)
        bpy.context.scene.collection.objects.link(sun_o)
        sun_d.energy = random.uniform(0.4, 1.2)
        sun_d.color  = (1.0, 0.70, 0.40)
        sun_o.location = side_dir * 80
        sun_o.rotation_euler = (drone_center - sun_o.location).to_track_quat('-Z', 'Y').to_euler()


def setup_night_world():
    # трохи світліше за повну темряву — для контрасту з силуетом
    w = bpy.context.scene.world or bpy.data.worlds.new("World")
    bpy.context.scene.world = w
    w.use_nodes = True
    nt = w.node_tree
    nt.nodes.clear()
    bg  = nt.nodes.new("ShaderNodeBackground")
    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    bg.inputs["Color"].default_value = (
        random.uniform(0.003, 0.010),
        random.uniform(0.004, 0.012),
        random.uniform(0.010, 0.025),
        1,
    )
    bg.inputs["Strength"].default_value = random.uniform(0.8, 2.0)


def setup_twilight_world():
    w = bpy.context.scene.world or bpy.data.worlds.new("World")
    bpy.context.scene.world = w
    w.use_nodes = True
    nt = w.node_tree
    nt.nodes.clear()
    sky = nt.nodes.new("ShaderNodeTexSky")
    bg  = nt.nodes.new("ShaderNodeBackground")
    out = nt.nodes.new("ShaderNodeOutputWorld")
    el  = math.radians(random.uniform(1, 10))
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
    bg.inputs["Strength"].default_value = random.uniform(0.3, 0.7)
    nt.links.new(sky.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])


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
    if w < MIN_BBOX or h < MIN_BBOX:
        return None
    return (min_x + max_x) / 2, 1.0 - (min_y + max_y) / 2, w, h


scene = bpy.context.scene
scene.render.resolution_x = RENDER_WIDTH
scene.render.resolution_y = RENDER_HEIGHT
scene.render.image_settings.file_format = 'JPEG'
scene.render.image_settings.quality     = 90

scene.render.engine        = 'CYCLES'
scene.cycles.samples       = RENDER_SAMPLES
scene.cycles.use_denoising = True
scene.cycles.volume_step_rate  = 0.5
scene.cycles.volume_max_steps  = 128

try:
    scene.cycles.device = 'GPU'
    bpy.context.preferences.addons['cycles'].preferences.compute_device_type = 'CUDA'
    bpy.context.preferences.addons['cycles'].preferences.get_devices()
    print("[INFO] GPU (CUDA)")
except Exception:
    scene.cycles.device = 'CPU'
    print("[INFO] CPU")

print(f"\n[START] Extreme Distance — {NUM_RENDERS} кадрів\n")

generated = 0
attempts  = 0

while generated < NUM_RENDERS and attempts < NUM_RENDERS * 5:
    attempts += 1
    is_night = random.random() < NIGHT_RATIO

    apply_pbr()

    fog_density = random.choices(
        [item[0] for item in FOG_LEVELS],
        weights=[item[1] for item in FOG_LEVELS]
    )[0]
    setup_fog(fog_density)

    elevation   = random.uniform(ELEVATION_MIN, ELEVATION_MAX)
    azimuth     = random.uniform(0, 360)
    dist_factor = random.uniform(DIST_FACTOR_MIN, DIST_FACTOR_MAX)
    distance    = drone_size * dist_factor
    cam_data.lens = random.uniform(LENS_MIN, LENS_MAX)
    position_camera(cam_obj, drone_center, distance, elevation, azimuth)
    bpy.context.view_layer.update()

    cam_pos = cam_obj.location.copy()
    setup_backlit_silhouette(cam_pos, is_night)

    if is_night:
        setup_night_world()
        scene.view_settings.exposure = random.uniform(3.0, 5.5)
    else:
        setup_twilight_world()
        scene.view_settings.exposure = random.uniform(1.0, 2.5)

    bbox = get_yolo_bbox(drone_objects, cam_obj, scene)
    if bbox is None:
        continue

    suffix  = "n" if is_night else "t"
    fog_tag = f"f{fog_density:.3f}" if fog_density else "clr"
    name    = f"ext_{suffix}_{fog_tag}_{generated:05d}"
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
        print(f"[{generated:4d}/{NUM_RENDERS}] {mode} fog={fd} "
              f"dist={distance:.0f} ({dist_factor:.0f}x моделі) lens={cam_data.lens:.0f}мм "
              f"bbox={w * 100:.2f}%×{h * 100:.2f}%")

print(f"\n[DONE] {generated} кадрів за {attempts} спроб")
print(f"  Шлях: {OUTPUT_DIR}")
print(f"\n  Наступний крок — аугментація:")
print(f"  Встанови INPUT_IMAGES/LABELS в augment_hard.py → dataset_ultra")
print(f"  python augment_hard.py")
