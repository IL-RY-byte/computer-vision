"""
Генератор базового датасету — дрон Shahed-131 у різних умовах освітлення.
Запуск через Blender: Scripting → Open → Run Script
або: blender.exe --background --python blender_dataset_generator.py

Формат міток YOLO: <клас> <cx> <cy> <w> <h>  (нормовано [0..1])
клас 0 = shahed
"""

import bpy
import math
import random
import os
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view

# шляхи до ресурсів — змінити під свою структуру папок
MODEL_PATH  = r"D:\recognition-project\source\model.fbx"
TEXTURE_DIR = r"D:\recognition-project\textures"
OUTPUT_DIR  = r"D:\recognition-project\dataset"
HDRI_DIR    = r"D:\recognition-project\hdri"

NUM_RENDERS    = 600
RENDER_WIDTH   = 640
RENDER_HEIGHT  = 640

# Cycles реалістичніший але повільний (~1-3 хв/кадр на GPU)
# EEVEE швидкий (~5-15 с/кадр) але менш фотореалістичний
USE_CYCLES     = True
RENDER_SAMPLES = 64

# 80% нічних кадрів — основний сценарій бойового застосування
NIGHT_RATIO     = 0.80
CAMERA_DIST_MIN = 5.0
CAMERA_DIST_MAX = 18.0
ELEVATION_MIN   = 5
ELEVATION_MAX   = 82

images_dir = os.path.join(OUTPUT_DIR, "images")
labels_dir = os.path.join(OUTPUT_DIR, "labels")
os.makedirs(images_dir, exist_ok=True)
os.makedirs(labels_dir, exist_ok=True)

# очищаємо сцену перед імпортом
bpy.ops.wm.read_factory_settings(use_empty=True)

print(f"\n[INFO] Імпортуємо: {MODEL_PATH}")
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"FBX не знайдено: {MODEL_PATH}")
bpy.ops.import_scene.fbx(filepath=MODEL_PATH)

drone_objects = [obj for obj in bpy.context.scene.objects if obj.type == 'MESH']
if not drone_objects:
    raise RuntimeError("Меші не знайдені після імпорту FBX!")
print(f"[INFO] Завантажено мешів: {len(drone_objects)}")


def get_center(objects):
    """Геометричний центр всіх вершин моделі."""
    verts = []
    for obj in objects:
        for v in obj.data.vertices:
            verts.append(obj.matrix_world @ v.co)
    return sum(verts, Vector((0, 0, 0))) / len(verts) if verts else Vector((0, 0, 0))


drone_center = get_center(drone_objects)

# PBR-текстури: ім'я файлу + колірний простір
TEXTURES = {
    "albedo":    ("shahed_131_mat_albedo.jpg",    "sRGB"),
    "normal":    ("shahed_131_mat_normal.png",    "Non-Color"),
    "roughness": ("shahed_131_mat_roughness.jpg", "Non-Color"),
    "metallic":  ("shahed_131_mat_metallic.jpg",  "Non-Color"),
    "ao":        ("shahed_131_mat_AO.jpg",        "Non-Color"),
}


def apply_pbr_material(objects):
    """Збирає PBR-шейдер з реальних текстур і призначає всім мешам."""
    mat = bpy.data.materials.new("M_Shahed")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out  = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    def load_tex(key):
        fname, colorspace = TEXTURES[key]
        path = os.path.join(TEXTURE_DIR, fname)
        if not os.path.exists(path):
            print(f"[WARN] Текстура не знайдена: {path}")
            return None
        img = bpy.data.images.load(path, check_existing=True)
        img.colorspace_settings.name = colorspace
        node = nt.nodes.new("ShaderNodeTexImage")
        node.image = img
        return node

    albedo    = load_tex("albedo")
    roughness = load_tex("roughness")
    metallic  = load_tex("metallic")
    ao        = load_tex("ao")
    normal_t  = load_tex("normal")

    # albedo × AO → реалістичне затінення поверхні
    if albedo and ao:
        mix = nt.nodes.new("ShaderNodeMixRGB")
        mix.blend_type = 'MULTIPLY'
        mix.inputs["Fac"].default_value = 1.0
        nt.links.new(albedo.outputs["Color"], mix.inputs["Color1"])
        nt.links.new(ao.outputs["Color"],     mix.inputs["Color2"])
        nt.links.new(mix.outputs["Color"],    bsdf.inputs["Base Color"])
    elif albedo:
        nt.links.new(albedo.outputs["Color"], bsdf.inputs["Base Color"])

    if roughness:
        nt.links.new(roughness.outputs["Color"], bsdf.inputs["Roughness"])
    if metallic:
        nt.links.new(metallic.outputs["Color"],  bsdf.inputs["Metallic"])
    if normal_t:
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nt.links.new(normal_t.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"],      bsdf.inputs["Normal"])

    for obj in objects:
        obj.data.materials.clear()
        obj.data.materials.append(mat)


# камера
cam_data = bpy.data.cameras.new("Camera")
cam_obj  = bpy.data.objects.new("Camera", cam_data)
bpy.context.scene.collection.objects.link(cam_obj)
bpy.context.scene.camera = cam_obj


def position_camera(cam, target, dist, elevation_deg, azimuth_deg):
    """Розміщує камеру на сфері навколо дрона за сферичними координатами."""
    el = math.radians(elevation_deg)
    az = math.radians(azimuth_deg)
    cam.location = Vector((
        target.x + dist * math.cos(el) * math.cos(az),
        target.y + dist * math.cos(el) * math.sin(az),
        target.z + dist * math.sin(el),
    ))
    cam.rotation_euler = (target - cam.location).to_track_quat('-Z', 'Y').to_euler()


def clear_lights():
    for obj in list(bpy.context.scene.objects):
        if obj.type == 'LIGHT':
            bpy.data.objects.remove(obj, do_unlink=True)


def add_light(name, ltype, energy, color=(1, 1, 1),
              location=(0, 0, 10), point_at=None, spot_size=None, size=None):
    data = bpy.data.lights.new(name, type=ltype)
    obj  = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(obj)
    data.energy = energy
    data.color  = color
    obj.location = Vector(location)
    if point_at is not None:
        direction = Vector(point_at) - obj.location
        obj.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()
    if spot_size is not None:
        data.spot_size  = math.radians(spot_size)
        data.spot_blend = 0.15
    if size is not None:
        data.size = size
    return obj, data


def setup_night_lighting():
    """Нічне освітлення: місяць + міське сяйво + випадковий прожектор."""
    clear_lights()

    el = math.radians(random.uniform(8, 50))
    az = math.radians(random.uniform(0, 360))
    moon_loc = (
        20 * math.cos(el) * math.cos(az),
        20 * math.cos(el) * math.sin(az),
        20 * math.sin(el),
    )
    add_light("Moon", 'SUN',
              energy=random.uniform(0.05, 0.35),
              color=(0.82, 0.88, 1.0),
              location=moon_loc,
              point_at=(0, 0, 0))

    # теплий оранжевий відблиск міських натрієвих ламп знизу
    if random.random() > 0.3:
        add_light("CityGlow", 'AREA',
                  energy=random.uniform(1.0, 5.0),
                  color=(1.0, 0.65, 0.30),
                  location=(0, 0, -20),
                  size=60.0)

    # прожектор знизу-збоку з ймовірністю 50%
    if random.random() > 0.5:
        angle = math.radians(random.uniform(0, 360))
        spot_loc = (
            drone_center.x + random.uniform(8, 15) * math.cos(angle),
            drone_center.y + random.uniform(8, 15) * math.sin(angle),
            drone_center.z - random.uniform(10, 20),
        )
        add_light("Searchlight", 'SPOT',
                  energy=random.uniform(800, 3000),
                  color=(0.95, 0.97, 1.0),
                  location=spot_loc,
                  point_at=drone_center,
                  spot_size=random.uniform(6, 22))


def setup_day_lighting():
    clear_lights()
    el = math.radians(random.uniform(15, 75))
    az = math.radians(random.uniform(0, 360))
    add_light("Sun", 'SUN',
              energy=random.uniform(2.0, 6.0),
              color=(1.0, 0.95, 0.85),
              location=(15 * math.cos(el) * math.cos(az),
                        15 * math.cos(el) * math.sin(az),
                        15 * math.sin(el)),
              point_at=(0, 0, 0))


# список HDRI-файлів для денних кадрів
hdri_files = []
if os.path.isdir(HDRI_DIR):
    hdri_files = [os.path.join(HDRI_DIR, f) for f in os.listdir(HDRI_DIR)
                  if f.lower().endswith(('.hdr', '.exr'))]
    print(f"[INFO] Знайдено HDRI: {len(hdri_files)}")


def _make_world():
    world = bpy.context.scene.world or bpy.data.worlds.new("World")
    bpy.context.scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    return world, nt


def setup_night_world():
    _, nt = _make_world()
    bg  = nt.nodes.new("ShaderNodeBackground")
    out = nt.nodes.new("ShaderNodeOutputWorld")
    # темне небо з легким синьо-фіолетовим відтінком
    bg.inputs["Color"].default_value = (
        random.uniform(0.001, 0.004),
        random.uniform(0.001, 0.005),
        random.uniform(0.004, 0.015),
        1,
    )
    bg.inputs["Strength"].default_value = 1.0
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])


def setup_day_world():
    _, nt = _make_world()
    if hdri_files and random.random() > 0.4:
        coord   = nt.nodes.new("ShaderNodeTexCoord")
        mapping = nt.nodes.new("ShaderNodeMapping")
        env     = nt.nodes.new("ShaderNodeTexEnvironment")
        bg      = nt.nodes.new("ShaderNodeBackground")
        out     = nt.nodes.new("ShaderNodeOutputWorld")
        env.image = bpy.data.images.load(random.choice(hdri_files), check_existing=True)
        mapping.inputs["Rotation"].default_value[2] = random.uniform(0, math.tau)
        bg.inputs["Strength"].default_value = random.uniform(1.0, 2.5)
        nt.links.new(coord.outputs["Generated"],  mapping.inputs["Vector"])
        nt.links.new(mapping.outputs["Vector"],   env.inputs["Vector"])
        nt.links.new(env.outputs["Color"],        bg.inputs["Color"])
        nt.links.new(bg.outputs["Background"],    out.inputs["Surface"])
    else:
        sky = nt.nodes.new("ShaderNodeTexSky")
        bg  = nt.nodes.new("ShaderNodeBackground")
        out = nt.nodes.new("ShaderNodeOutputWorld")
        el  = math.radians(random.uniform(5, 70))
        az  = random.uniform(0, math.tau)
        try:
            sky.sky_type      = 'NISHITA'
            sky.sun_elevation = el
            sky.sun_rotation  = az
        except TypeError:
            sky.sky_type      = 'HOSEK_WILKIE'
            sky.sun_direction = (
                math.cos(el) * math.cos(az),
                math.cos(el) * math.sin(az),
                math.sin(el),
            )
        bg.inputs["Strength"].default_value = random.uniform(0.8, 1.8)
        nt.links.new(sky.outputs["Color"], bg.inputs["Color"])
        nt.links.new(bg.outputs["Background"], out.inputs["Surface"])


def get_yolo_bbox(objects, camera, scene):
    """
    Проєктує всі вершини меша дрона в координати зображення
    і повертає рамку YOLO (cx, cy, w, h) у нормованому вигляді.
    Повертає None якщо дрон поза кадром або занадто дрібний.
    """
    min_x = min_y =  1e9
    max_x = max_y = -1e9
    found = False
    for obj in objects:
        if obj.type != 'MESH':
            continue
        for v in obj.data.vertices:
            co_2d = world_to_camera_view(scene, camera, obj.matrix_world @ v.co)
            if co_2d.z <= 0:
                continue
            min_x = min(min_x, co_2d.x); max_x = max(max_x, co_2d.x)
            min_y = min(min_y, co_2d.y); max_y = max(max_y, co_2d.y)
            found = True
    if not found:
        return None
    min_x = max(0.0, min(1.0, min_x)); max_x = max(0.0, min(1.0, max_x))
    min_y = max(0.0, min(1.0, min_y)); max_y = max(0.0, min(1.0, max_y))
    w = max_x - min_x
    h = max_y - min_y
    if w < 0.02 or h < 0.02:
        return None
    # Y інвертовано: Blender Y↑, зображення Y↓
    return (min_x + max_x) / 2, 1.0 - (min_y + max_y) / 2, w, h


scene = bpy.context.scene
scene.render.resolution_x = RENDER_WIDTH
scene.render.resolution_y = RENDER_HEIGHT
scene.render.image_settings.file_format = 'JPEG'
scene.render.image_settings.quality = 92

if USE_CYCLES:
    scene.render.engine    = 'CYCLES'
    scene.cycles.samples   = RENDER_SAMPLES
    scene.cycles.use_denoising = True
    try:
        scene.cycles.device = 'GPU'
        prefs = bpy.context.preferences.addons['cycles'].preferences
        prefs.compute_device_type = 'CUDA'
        prefs.get_devices()
    except Exception as e:
        print(f"[WARN] GPU недоступний, використовуємо CPU: {e}")
        scene.cycles.device = 'CPU'
else:
    scene.render.engine = 'BLENDER_EEVEE'

print(f"\n[START] Генеруємо {NUM_RENDERS} кадрів "
      f"({int(NIGHT_RATIO * 100)}% ніч / {int((1 - NIGHT_RATIO) * 100)}% день)\n")

generated = 0
attempts  = 0

while generated < NUM_RENDERS and attempts < NUM_RENDERS * 4:
    attempts += 1
    is_night = random.random() < NIGHT_RATIO

    apply_pbr_material(drone_objects)

    if is_night:
        setup_night_world()
        setup_night_lighting()
        # підвищуємо експозицію щоб дрон був видимий у темряві
        scene.view_settings.exposure = random.uniform(2.0, 4.0)
    else:
        setup_day_world()
        setup_day_lighting()
        scene.view_settings.exposure = random.uniform(-0.3, 0.5)

    elevation = random.uniform(ELEVATION_MIN, ELEVATION_MAX)
    azimuth   = random.uniform(0, 360)
    distance  = random.uniform(CAMERA_DIST_MIN, CAMERA_DIST_MAX)
    cam_data.lens = random.uniform(35, 100)
    position_camera(cam_obj, drone_center, distance, elevation, azimuth)
    bpy.context.view_layer.update()

    bbox = get_yolo_bbox(drone_objects, cam_obj, scene)
    if bbox is None:
        continue

    # суфікс n=ніч, d=день для зручної фільтрації файлів
    suffix   = "n" if is_night else "d"
    name     = f"shahed_{suffix}_{generated:05d}"
    img_path = os.path.join(images_dir, name + ".jpg")
    lbl_path = os.path.join(labels_dir, name + ".txt")

    scene.render.filepath = img_path
    bpy.ops.render.render(write_still=True)

    xc, yc, w, h = bbox
    with open(lbl_path, 'w') as f:
        f.write(f"0 {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")

    generated += 1
    if generated % 20 == 0 or generated <= 3:
        mode = "НІЧ" if is_night else "ДЕНЬ"
        print(f"[{generated:4d}/{NUM_RENDERS}] {mode}  "
              f"el={elevation:.0f}° az={azimuth:.0f}° dist={distance:.1f}  "
              f"bbox=({xc:.2f},{yc:.2f} {w:.2f}×{h:.2f})")

print(f"\n[DONE] Створено {generated} кадрів за {attempts} спроб")
print(f"  Зображення: {images_dir}")
print(f"  Мітки:      {labels_dir}")
