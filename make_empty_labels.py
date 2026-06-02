"""
Створює порожні .txt мітки для всіх .jpg у папці (якщо мітки ще не існують).
Використовувати коли додаєш зображення вручну.

Запуск: python make_empty_labels.py
"""

import os
from pathlib import Path

IMAGES_DIR = r"D:\recognition-project\negative_dataset\images\train"
LABELS_DIR = r"D:\recognition-project\negative_dataset\labels\train"

os.makedirs(LABELS_DIR, exist_ok=True)

created = 0
for img in Path(IMAGES_DIR).glob("*.jpg"):
    lbl = Path(LABELS_DIR) / (img.stem + ".txt")
    if not lbl.exists():
        lbl.touch()
        created += 1

print(f"Створено порожніх міток: {created}")
print(f"Всього зображень: {len(list(Path(IMAGES_DIR).glob('*.jpg')))}")
