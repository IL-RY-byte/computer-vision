"""
Вставити в Colab після завантаження датасету Buildings-classification з Roboflow.
Бере всі зображення, ігнорує класифікаційні мітки,
створює порожні YOLO-мітки і готує negative_dataset.
"""

# ============================================================
# ЯЧЕЙКА 1 — встановлення і завантаження (вставте свій API key)
# ============================================================
"""
!pip install roboflow ultralytics --quiet

from roboflow import Roboflow
rf = Roboflow(api_key="ВАШ_API_KEY")   # ← вставте свій ключ
project = rf.workspace("WORKSPACE").project("buildings-classification")
dataset = project.version(4).download("folder")
"""

# ============================================================
# ЯЧЕЙКА 2 — зібрати всі зображення в negative_dataset
# ============================================================
import os, shutil, random
from pathlib import Path

# папка куди Roboflow завантажив датасет (перевірте назву)
ROBOFLOW_DIR = "/content/buildings-classification-4"   # ← уточніть

NEGATIVE_DIR = "/content/negative_dataset"
IMG_TRAIN    = f"{NEGATIVE_DIR}/images/train"
LBL_TRAIN    = f"{NEGATIVE_DIR}/labels/train"
IMG_VAL      = f"{NEGATIVE_DIR}/images/val"
LBL_VAL      = f"{NEGATIVE_DIR}/labels/val"

for d in [IMG_TRAIN, LBL_TRAIN, IMG_VAL, LBL_VAL]:
    os.makedirs(d, exist_ok=True)

# беремо всі jpg/png з усіх підпапок, ігноруємо структуру класів
all_images = (list(Path(ROBOFLOW_DIR).rglob("*.jpg")) +
              list(Path(ROBOFLOW_DIR).rglob("*.jpeg")) +
              list(Path(ROBOFLOW_DIR).rglob("*.png")))

print(f"Знайдено зображень: {len(all_images)}")

random.shuffle(all_images)
val_count = max(50, len(all_images) // 10)   # 10% → val

for i, src in enumerate(all_images):
    name = f"bld_{i:05d}.jpg"
    if i < val_count:
        dst_img = Path(IMG_VAL)  / name
        dst_lbl = Path(LBL_VAL)  / f"bld_{i:05d}.txt"
    else:
        dst_img = Path(IMG_TRAIN) / name
        dst_lbl = Path(LBL_TRAIN) / f"bld_{i:05d}.txt"

    shutil.copy(str(src), str(dst_img))
    dst_lbl.touch()   # порожній файл = дронів немає

train_count = len(all_images) - val_count
print(f"Train: {train_count}  |  Val: {val_count}")

# ============================================================
# ЯЧЕЙКА 3 — створити data.yaml
# ============================================================
yaml = f"""path: {NEGATIVE_DIR}
train: images/train
val:   images/val

nc: 1
names:
  0: shahed
"""
with open(f"{NEGATIVE_DIR}/data.yaml", "w") as f:
    f.write(yaml)

print(f"YAML створено: {NEGATIVE_DIR}/data.yaml")

# ============================================================
# ЯЧЕЙКА 4 — донавчання (вкажіть шлях до своєї кращої моделі!)
# ============================================================
"""
from ultralytics import YOLO

MODEL_PATH = "/content/drive/MyDrive/AITR_Project/shahed_best.pt"

model = YOLO(MODEL_PATH)
model.train(
    data          = f"{NEGATIVE_DIR}/data.yaml",
    epochs        = 40,
    imgsz         = 640,
    batch         = 16,
    # низький LR — не ламаємо знання про дрони
    lr0           = 0.0003,
    lrf           = 0.01,
    warmup_epochs = 2,
    weight_decay  = 0.0005,
    patience      = 10,
    project       = "/content/drive/MyDrive/AITR_Project/runs",
    name          = "vaccinate_buildings",
    exist_ok      = True,
)

print("Готово! Модель: runs/vaccinate_buildings/weights/best.pt")
"""
