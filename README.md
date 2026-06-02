# Виявлення БПЛА Shahed-131

Система виявлення безпілотних літальних апаратів типу Shahed-131 у відеопотоці в реальному часі. Реалізована на основі YOLOv8n, трекера BoT-SORT та поведінкового класифікатора траєкторій.

Весь навчальний датасет згенеровано синтетично у Blender без реальних знімків дрона. Тестування на реальних відеозаписях підтвердило працездатність підходу.

## Принцип роботи

Детектор не обмежується виявленням нейронною мережею. Після отримання bbox кожен трек накопичує поведінкові ознаки за останні 30 кадрів і обчислює score:

- прямолінійність траєкторії (R² регресії) — вага 0.45
- стабільність площі bbox — вага 0.25
- стабільність aspect ratio — вага 0.15
- стабільність швидкості — вага 0.15

При score >= 0.20 об'єкт отримує статус TARGET. Додатково компенсується рух камери через оптичний потік Lucas-Kanade.

## Структура

```
app.py                         детектор реального часу
blender_dataset_generator.py   базовий генератор датасету (600 зображень)
blender_hardcore_generator.py  важкі умови: туман, далека відстань (1200 зображень)
blender_extreme_generator.py   екстремальна відстань, силует (1200 зображень)
augment_hard.py                програмна аугментація
split_dataset.py               розбиття train/val (80/20)
extract_negatives.py           витяг негативних кадрів з відео
finetune_negative.py           донавчання на негативах
colab_prepare_negatives.py     підготовка негативів у Google Colab
colab_prepare_buildings.py     підготовка негативів з датасету будівель
make_empty_labels.py           утиліта для створення порожніх міток
dataset.yaml                   конфіг датасету
```

## Залежності

```
pip install ultralytics opencv-python numpy
```

Для генерації датасету потрібен Blender 4.x.

## Запуск

Вказати шлях до моделі та відео у `app.py`, потім:

```
python app.py
```

Вихід — клавіша Q.

## Відтворення навчання

**Крок 1. Генерація датасету**

```
blender --background --python blender_dataset_generator.py
blender --background --python blender_hardcore_generator.py
blender --background --python blender_extreme_generator.py
python augment_hard.py
python split_dataset.py
```

**Крок 2. Навчання в Google Colab**

```python
from ultralytics import YOLO
model = YOLO("yolov8n.pt")
model.train(data="dataset.yaml", epochs=100, imgsz=640, batch=16)
```

Фінальна конфігурація (shahed_v8_balanced): GPU A100-SXM4-80GB, epochs=40, imgsz=1280, batch=8, lr0=0.001, час ~26 хв.

**Крок 3. Донавчання на негативах**

```
python finetune_negative.py
```

## Результати

Модель shahed_v8_balanced (YOLOv8n, 3M параметрів, 8.2 GFLOPs):

| Метрика      | Значення |
|--------------|----------|
| mAP@0.5      | 0.949    |
| mAP@0.5:0.95 | 0.807    |
| Precision    | 1.000    |
| Recall       | 0.905    |
| Inference    | 1.7 мс/кадр (GPU) |
