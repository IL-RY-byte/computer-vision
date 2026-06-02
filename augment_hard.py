"""
Постобробка датасету — програмна аугментація.
Кожен оригінальний кадр дублюється з випадковими ефектами.

Запуск після blender_hardcore_generator.py:
    python augment_hard.py

Залежності: pip install opencv-python numpy
"""

import cv2
import numpy as np
import os
import shutil
import random
from pathlib import Path

INPUT_IMAGES = r"D:\recognition-project\dataset_ultra\images"
INPUT_LABELS = r"D:\recognition-project\dataset_ultra\labels"
OUTPUT_DIR   = r"D:\recognition-project\dataset_ultra_aug"

# скільки аугментованих копій робити з кожного оригіналу
COPIES_PER_IMAGE = 1

out_images = os.path.join(OUTPUT_DIR, "images")
out_labels = os.path.join(OUTPUT_DIR, "labels")
os.makedirs(out_images, exist_ok=True)
os.makedirs(out_labels, exist_ok=True)


def gaussian_noise(img, sigma=None):
    """Шум матриці — імітує зйомку з високим ISO вночі."""
    if sigma is None:
        sigma = random.uniform(8, 35)
    noise = np.random.normal(0, sigma, img.shape).astype(np.int16)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def salt_pepper_noise(img, amount=0.003):
    """Одиночні «мертві» пікселі матриці."""
    result = img.copy()
    n = int(img.size * amount)
    coords = [np.random.randint(0, i, n) for i in img.shape[:2]]
    result[coords[0], coords[1]] = 255
    coords = [np.random.randint(0, i, n) for i in img.shape[:2]]
    result[coords[0], coords[1]] = 0
    return result


def motion_blur(img, kernel=None, angle=None):
    """Смаз від руху — дрон летить на великій швидкості."""
    if kernel is None:
        kernel = random.randint(3, 11)
    if angle is None:
        angle = random.uniform(-30, 30)
    k = np.zeros((kernel, kernel))
    k[kernel // 2, :] = 1.0 / kernel
    M = cv2.getRotationMatrix2D((kernel / 2, kernel / 2), angle, 1)
    k = cv2.warpAffine(k, M, (kernel, kernel))
    return cv2.filter2D(img, -1, k)


def vignette(img, strength=None):
    """Затемнення по краях — ефект телеоб'єктива."""
    if strength is None:
        strength = random.uniform(0.3, 0.7)
    h, w = img.shape[:2]
    Y, X = np.ogrid[:h, :w]
    cx, cy = w / 2, h / 2
    mask = 1 - strength * ((X - cx) ** 2 + (Y - cy) ** 2) / (cx ** 2 + cy ** 2)
    mask = np.clip(mask, 0, 1)[..., np.newaxis]
    return (img.astype(np.float32) * mask).clip(0, 255).astype(np.uint8)


def jpeg_artifacts(img, quality=None):
    """Блочні JPEG-артефакти — стиснення відеопотоку."""
    if quality is None:
        quality = random.randint(5, 25)
    _, enc = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


def rain_streaks(img, density=None, length=None):
    """Дощові краплі та смуги на об'єктиві."""
    if density is None:
        density = random.randint(200, 800)
    if length is None:
        length = random.randint(8, 25)
    result = img.copy().astype(np.float32)
    h, w = img.shape[:2]
    for _ in range(density):
        x  = random.randint(0, w - 1)
        y  = random.randint(0, h - 1)
        dx = random.randint(-2, 2)
        dy = min(h - 1, y + length)
        brightness = random.uniform(150, 220)
        cv2.line(result, (x, y), (x + dx, dy),
                 (brightness, brightness, brightness), 1)
    return result.clip(0, 255).astype(np.uint8)


def tv_interference(img, num_bands=None):
    """Горизонтальні смуги перешкод бездротового каналу."""
    if num_bands is None:
        num_bands = random.randint(1, 5)
    result = img.copy().astype(np.float32)
    h, w = img.shape[:2]
    for _ in range(num_bands):
        y         = random.randint(0, h - 1)
        thickness = random.randint(1, 6)
        alpha     = random.uniform(0.4, 0.85)
        val       = random.uniform(0, 255)
        y2 = min(h, y + thickness)
        result[y:y2, :] = result[y:y2, :] * (1 - alpha) + val * alpha
    return result.clip(0, 255).astype(np.uint8)


def chromatic_shift(img, shift=None):
    """Розходження кольорових каналів — хроматична аберація дешевої оптики."""
    if shift is None:
        shift = random.randint(1, 4)
    b, g, r = cv2.split(img)
    h, w = img.shape[:2]
    M_r = np.float32([[1, 0,  shift], [0, 1, 0]])
    M_b = np.float32([[1, 0, -shift], [0, 1, 0]])
    r = cv2.warpAffine(r, M_r, (w, h))
    b = cv2.warpAffine(b, M_b, (w, h))
    return cv2.merge([b, g, r])


def fog_overlay(img, strength=None):
    """Додатковий туман поверх рендеру."""
    if strength is None:
        strength = random.uniform(0.1, 0.45)
    fog = np.ones_like(img, dtype=np.float32) * 180
    return (img.astype(np.float32) * (1 - strength) + fog * strength).clip(0, 255).astype(np.uint8)


def darken_night(img, factor=None):
    """Додаткове затемнення для ще темніших нічних кадрів."""
    if factor is None:
        factor = random.uniform(0.4, 0.75)
    return (img.astype(np.float32) * factor).clip(0, 255).astype(np.uint8)


# кожен ефект: (функція, ймовірність застосування)
EFFECTS = [
    (gaussian_noise,    0.80),
    (salt_pepper_noise, 0.30),
    (motion_blur,       0.50),
    (vignette,          0.70),
    (jpeg_artifacts,    0.60),
    (rain_streaks,      0.35),
    (tv_interference,   0.30),
    (chromatic_shift,   0.45),
    (fog_overlay,       0.25),
    (darken_night,      0.40),
]


def augment(img):
    result  = img.copy()
    applied = []
    for fn, prob in EFFECTS:
        if random.random() < prob:
            result = fn(result)
            applied.append(fn.__name__)
    return result, applied


image_files = sorted(Path(INPUT_IMAGES).glob("*.jpg"))
print(f"\n[INFO] Знайдено зображень: {len(image_files)}")
print(f"[INFO] Буде створено ~{len(image_files) * (COPIES_PER_IMAGE + 1)} файлів\n")

total = 0
for img_path in image_files:
    stem     = img_path.stem
    lbl_path = Path(INPUT_LABELS) / (stem + ".txt")

    # копіюємо оригінал
    shutil.copy(str(img_path), os.path.join(out_images, stem + ".jpg"))
    if lbl_path.exists():
        shutil.copy(str(lbl_path), os.path.join(out_labels, stem + ".txt"))

    img = cv2.imread(str(img_path))
    if img is None:
        print(f"[WARN] Не вдалося прочитати: {img_path}")
        continue

    for i in range(COPIES_PER_IMAGE):
        aug, effects = augment(img)
        aug_name = f"aug_{i}_{stem}"
        cv2.imwrite(os.path.join(out_images, aug_name + ".jpg"), aug,
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
        if lbl_path.exists():
            shutil.copy(str(lbl_path),
                        os.path.join(out_labels, aug_name + ".txt"))

    total += 1
    if total % 100 == 0 or total <= 3:
        print(f"  [{total}/{len(image_files)}] {stem} → ефекти: {effects}")

print(f"\n[DONE] Оброблено {total} зображень")
print(f"  Разом у датасеті: ~{total * (COPIES_PER_IMAGE + 1)} кадрів")
print(f"  Шлях: {OUTPUT_DIR}")
