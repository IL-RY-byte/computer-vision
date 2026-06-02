"""
Запускати в Google Colab ячейками по порядку.
Завантажує фонові зображення (небо, будинки, дахи — без дронів),
готує negative_dataset і запускає донавчання.
"""

# ============================================================
# ЯЧЕЙКА 1 — монтування Drive і встановлення залежностей
# ============================================================
"""
from google.colab import drive
drive.mount('/content/drive')

!pip install icrawler ultralytics --quiet
"""

# ============================================================
# ЯЧЕЙКА 2 — завантаження фонових зображень
# ============================================================
import os
from pathlib import Path

NEGATIVE_DIR = "/content/negative_dataset"
IMG_DIR = f"{NEGATIVE_DIR}/images/train"
LBL_DIR = f"{NEGATIVE_DIR}/labels/train"
VAL_IMG = f"{NEGATIVE_DIR}/images/val"
VAL_LBL = f"{NEGATIVE_DIR}/labels/val"

for d in [IMG_DIR, LBL_DIR, VAL_IMG, VAL_LBL]:
    os.makedirs(d, exist_ok=True)

# ці запити саме те що заважає моделі — будинки та нічне небо
QUERIES = [
    ("night apartment building sky",    25),
    ("urban rooftop night",             20),
    ("city buildings dark sky",         20),
    ("night sky urban no drone",        15),
    ("evening building facade windows", 20),
]

from icrawler.builtin import BingImageCrawler

total = 0
for query, count in QUERIES:
    print(f"\n[↓] Завантажуємо: '{query}' ({count} шт.)")
    safe_name = query.replace(" ", "_")[:30]
    tmp_dir   = f"/content/tmp_{safe_name}"
    os.makedirs(tmp_dir, exist_ok=True)

    crawler = BingImageCrawler(
        storage={"root_dir": tmp_dir},
        downloader_threads=4,
    )
    try:
        crawler.crawl(
            keyword=query,
            max_num=count,
            filters={"type": "photo", "size": "medium"},
            file_idx_offset="auto",
        )
    except Exception as e:
        print(f"  [!] Помилка: {e}")
        continue

    moved = 0
    for f in Path(tmp_dir).glob("*"):
        if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
            dest_name = f"bg_{total:04d}{f.suffix}"
            dest = Path(IMG_DIR) / dest_name
            f.rename(dest)
            # порожня мітка = дронів на цьому кадрі немає
            (Path(LBL_DIR) / (dest.stem + ".txt")).touch()
            total += 1
            moved += 1
    print(f"  Збережено: {moved}")

print(f"\n[✓] Всього фонових кадрів: {total}")

# ============================================================
# ЯЧЕЙКА 3 — додати кадри з власного відео (опційно)
# Завантаж відео на Drive і вкажи шлях нижче
# ============================================================
"""
import cv2, shutil

VIDEO_PATH = "/content/drive/MyDrive/your_video.mp4"  # <-- свій шлях
FRAMES_TO_EXTRACT = 50

cap = cv2.VideoCapture(VIDEO_PATH)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
step  = max(1, total_frames // FRAMES_TO_EXTRACT)
saved = 0

for i in range(0, total_frames, step):
    if saved >= FRAMES_TO_EXTRACT:
        break
    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
    ok, frame = cap.read()
    if not ok:
        continue
    name = f"vid_{saved:04d}.jpg"
    cv2.imwrite(f"{IMG_DIR}/{name}", frame)
    open(f"{LBL_DIR}/vid_{saved:04d}.txt", 'w').close()
    saved += 1

cap.release()
print(f"Кадрів з відео: {saved}")
"""

# ============================================================
# ЯЧЕЙКА 4 — копіювати частину в val/, створити YAML
# ============================================================
import shutil, random

all_imgs    = list(Path(IMG_DIR).glob("*.jpg")) + list(Path(IMG_DIR).glob("*.png"))
val_samples = random.sample(all_imgs, min(15, len(all_imgs)))

for img in val_samples:
    shutil.copy(str(img), f"{VAL_IMG}/{img.name}")
    lbl      = Path(LBL_DIR) / (img.stem + ".txt")
    dest_lbl = Path(VAL_LBL) / (img.stem + ".txt")
    if lbl.exists():
        shutil.copy(str(lbl), str(dest_lbl))
    else:
        dest_lbl.touch()

yaml_text = f"""path: {NEGATIVE_DIR}
train: images/train
val:   images/val

nc: 1
names:
  0: shahed
"""

with open(f"{NEGATIVE_DIR}/data.yaml", "w") as f:
    f.write(yaml_text)

total_train = len(list(Path(IMG_DIR).glob("*.*")))
total_val   = len(list(Path(VAL_IMG).glob("*.*")))
print(f"Train: {total_train}  |  Val: {total_val}")
print(f"YAML: {NEGATIVE_DIR}/data.yaml")

# ============================================================
# ЯЧЕЙКА 5 — донавчання (вкажи шлях до своєї моделі!)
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
    # дуже низький LR — не перезаписуємо знання про дрони
    lr0           = 0.0003,
    lrf           = 0.01,
    warmup_epochs = 2,
    weight_decay  = 0.0005,
    patience      = 12,
    project       = "/content/drive/MyDrive/AITR_Project/runs",
    name          = "vaccinate_v1",
    exist_ok      = True,
)
print("Готово! best.pt збережено на Drive")
"""
