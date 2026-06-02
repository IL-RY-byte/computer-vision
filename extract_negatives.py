"""
Витягує «негативні» кадри з відео — без дронів.
Автоматично створює порожні .txt мітки для кожного кадру.

Запуск:
    python extract_negatives.py --video "шлях/до/відео.mp4" --count 60
"""

import cv2
import os
import argparse
from pathlib import Path

OUT_IMAGES = r"D:\recognition-project\negative_dataset\images\train"
OUT_LABELS = r"D:\recognition-project\negative_dataset\labels\train"


def extract(video_path: str, count: int = 60, prefix: str = "neg"):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Не вдалося відкрити відео: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps          = cap.get(cv2.CAP_PROP_FPS)
    print(f"Відео: {total_frames} кадрів, {fps:.1f} fps")

    # рівномірно вибираємо кадри по всій довжині відео
    step  = max(1, total_frames // count)
    saved = 0

    for i in range(0, total_frames, step):
        if saved >= count:
            break
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, frame = cap.read()
        if not ok:
            continue

        name     = f"{prefix}_{saved:04d}"
        img_path = os.path.join(OUT_IMAGES, name + ".jpg")
        lbl_path = os.path.join(OUT_LABELS, name + ".txt")

        cv2.imwrite(img_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
        # порожній файл мітки = «дронів немає»
        open(lbl_path, 'w').close()
        saved += 1

    cap.release()
    print(f"Збережено {saved} кадрів → {OUT_IMAGES}")
    return saved


if __name__ == "__main__":
    os.makedirs(OUT_IMAGES, exist_ok=True)
    os.makedirs(OUT_LABELS, exist_ok=True)

    parser = argparse.ArgumentParser()
    parser.add_argument("--video",  required=True, help="Шлях до відео MP4/AVI")
    parser.add_argument("--count",  type=int, default=60, help="Кількість кадрів (за замовч. 60)")
    parser.add_argument("--prefix", default="neg", help="Префікс імен файлів")
    args = parser.parse_args()

    extract(args.video, args.count, args.prefix)
