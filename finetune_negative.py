"""
Донавчання моделі на негативних прикладах — щоб менше хибних спрацювань.
Запуск: python finetune_negative.py

Потрібна наявність навченої моделі shahed_best.pt.
"""

from ultralytics import YOLO

# береємо кращу модель з основного навчання
BASE_MODEL = r"D:\recognition-project\shahed_best.pt"

model = YOLO(BASE_MODEL)

model.train(
    data         = r"D:\recognition-project\negative_dataset\data.yaml",
    epochs       = 40,
    imgsz        = 640,
    batch        = 8,
    # дуже низький LR — не перезаписуємо знання про дрони
    lr0          = 0.0005,
    lrf          = 0.01,
    warmup_epochs = 2,
    weight_decay  = 0.0005,
    project      = r"D:\recognition-project\runs\finetune_negative",
    name         = "vaccinate",
    exist_ok     = True,
    patience     = 15,
)

print("\nГотово! Модель збережена: runs/finetune_negative/vaccinate/weights/best.pt")
