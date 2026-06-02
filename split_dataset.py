"""
Розбиває датасет на train/val (80/20) після генерації в Blender.
Запуск: python split_dataset.py
"""

import os
import shutil
import random

DATASET_DIR = r"D:\recognition-project\dataset_ultra_aug"
TRAIN_RATIO = 0.8

src_images = os.path.join(DATASET_DIR, "images")
src_labels = os.path.join(DATASET_DIR, "labels")

for split in ("train", "val"):
    os.makedirs(os.path.join(src_images, split), exist_ok=True)
    os.makedirs(os.path.join(src_labels, split), exist_ok=True)

files = [f[:-4] for f in os.listdir(src_images) if f.endswith(".jpg")]
random.shuffle(files)

split_idx   = int(len(files) * TRAIN_RATIO)
train_files = files[:split_idx]
val_files   = files[split_idx:]


def move_pair(names, split):
    """Переміщує пару (зображення + мітка) у відповідну підпапку."""
    for name in names:
        img = os.path.join(src_images, name + ".jpg")
        lbl = os.path.join(src_labels, name + ".txt")
        if os.path.exists(img):
            shutil.move(img, os.path.join(src_images, split, name + ".jpg"))
        if os.path.exists(lbl):
            shutil.move(lbl, os.path.join(src_labels, split, name + ".txt"))


move_pair(train_files, "train")
move_pair(val_files,   "val")

print(f"Train: {len(train_files)}  |  Val: {len(val_files)}")
print("Готово!")
