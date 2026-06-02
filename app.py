import cv2
import numpy as np
from ultralytics import YOLO
from collections import defaultdict, deque

# шлях до натренованої моделі та відео
model = YOLO("shahed_v8_balanced.pt")
video_path = "test_shahed_video.mp4"
cap = cv2.VideoCapture(video_path)

frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
frame_area = frame_w * frame_h

# якщо об'єкт займає більше 5% кадру — це будівля або хмара, не дрон
BUILDING_THRESHOLD = 0.05

HISTORY_LENGTH = 30      # скільки позицій зберігаємо для кожного треку
VECTOR_SMOOTHING = 5     # по скільких кадрах рахуємо вектор руху

# мінімум кадрів перш ніж давати вердикт
MIN_FRAMES_FOR_CLASSIFY = 12
# поріг score — при якому вважаємо об'єкт дроном
SHAHED_SCORE_THRESHOLD = 0.20

# ваги чотирьох ознак (сума = 1.0)
# прямолінійність найважливіша — шахед летить рівно
W_LINEARITY    = 0.45
W_SIZE_STAB    = 0.25
W_ASPECT_STAB  = 0.15
W_SPEED_STAB   = 0.15


class TrackProfile:
    """
    Зберігає поведінку одного об'єкта і рахує наскільки він схожий на дрон.
    Ключова ідея: шахед летить прямо і рівно, птах — хаотично.
    """

    def __init__(self):
        self.centers = deque(maxlen=HISTORY_LENGTH)
        self.areas   = deque(maxlen=HISTORY_LENGTH)
        self.aspects = deque(maxlen=HISTORY_LENGTH)
        self.last_score    = 0.0
        self.score_history = deque(maxlen=10)

    def update(self, cx, cy, w, h):
        self.centers.append((cx, cy))
        self.areas.append(float(w * h))
        self.aspects.append(float(w) / max(float(h), 1.0))

    def shift(self, dx, dy):
        # компенсуємо рух самої камери, щоб траєкторія була відносно землі
        self.centers = deque(
            [(x + dx, y + dy) for x, y in self.centers],
            maxlen=HISTORY_LENGTH,
        )

    def _linearity(self):
        # R² лінійної регресії: 1.0 = летить прямо, 0.0 = безладний рух
        if len(self.centers) < MIN_FRAMES_FOR_CLASSIFY:
            return None
        pts = np.array(self.centers, dtype=np.float32)
        x, y = pts[:, 0], pts[:, 1]
        indep, dep = (x, y) if np.std(x) >= np.std(y) else (y, x)
        if np.std(indep) < 1e-3:
            return None
        slope, intercept = np.polyfit(indep, dep, 1)
        pred   = slope * indep + intercept
        ss_res = np.sum((dep - pred) ** 2)
        ss_tot = np.sum((dep - np.mean(dep)) ** 2)
        if ss_tot < 1e-6:
            return None
        return float(np.clip(1.0 - ss_res / ss_tot, 0.0, 1.0))

    def _size_stability(self):
        # птах махає крилами → площа bbox стрибає; дрон — стала форма
        if len(self.areas) < MIN_FRAMES_FOR_CLASSIFY:
            return None
        a    = np.array(self.areas, dtype=np.float32)
        mean = np.mean(a)
        if mean < 1e-3:
            return None
        cv = np.std(a) / mean
        return float(np.clip(1.0 - cv / 0.4, 0.0, 1.0))

    def _aspect_stability(self):
        if len(self.aspects) < MIN_FRAMES_FOR_CLASSIFY:
            return None
        ar   = np.array(self.aspects, dtype=np.float32)
        mean = np.mean(ar)
        if mean < 1e-3:
            return None
        cv = np.std(ar) / mean
        return float(np.clip(1.0 - cv / 0.35, 0.0, 1.0))

    def _speed_stability(self):
        # шахед летить рівномірно, птах — поривчасто
        if len(self.centers) < MIN_FRAMES_FOR_CLASSIFY:
            return None
        pts    = np.array(self.centers, dtype=np.float32)
        diffs  = np.diff(pts, axis=0)
        speeds = np.linalg.norm(diffs, axis=1)
        mean   = np.mean(speeds)
        if mean < 0.5:
            return None
        cv = np.std(speeds) / mean
        return float(np.clip(1.0 - cv / 0.6, 0.0, 1.0))

    def compute_score(self):
        if len(self.centers) < MIN_FRAMES_FOR_CLASSIFY:
            return None

        lin = self._linearity()
        sz  = self._size_stability()
        asp = self._aspect_stability()
        sp  = self._speed_stability()

        total_w = 0.0
        score   = 0.0
        for value, weight in [
            (lin, W_LINEARITY),
            (sz,  W_SIZE_STAB),
            (asp, W_ASPECT_STAB),
            (sp,  W_SPEED_STAB),
        ]:
            if value is not None:
                score   += value * weight
                total_w += weight

        if total_w < 1e-3:
            return None

        score = score / total_w
        self.score_history.append(score)
        smoothed = float(np.mean(self.score_history))
        self.last_score = smoothed
        return smoothed


profiles      = defaultdict(TrackProfile)
seen_recently = {}
frame_idx     = 0
PROFILE_TTL   = 60   # кадрів: якщо трек не з'являвся — видаляємо

ret, prev_frame = cap.read()
if not ret:
    exit()
prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)


while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break
    frame_idx += 1
    current_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # --- компенсація руху камери (Lucas-Kanade) ---
    prev_pts = cv2.goodFeaturesToTrack(
        prev_gray, maxCorners=200, qualityLevel=0.01, minDistance=30, blockSize=3
    )
    dx_cam, dy_cam = 0.0, 0.0

    if prev_pts is not None:
        curr_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            prev_gray, current_gray, prev_pts, None
        )
        good_old = prev_pts[status == 1]
        good_new = curr_pts[status == 1]

        if len(good_old) > 4:
            matrix, _ = cv2.estimateAffinePartial2D(good_old, good_new)
            if matrix is not None:
                dx_cam, dy_cam = float(matrix[0, 2]), float(matrix[1, 2])
                for prof in profiles.values():
                    prof.shift(dx_cam, dy_cam)

    prev_gray = current_gray.copy()

    # --- детекція + трекінг ---
    results = model.track(
        frame,
        persist=True,
        conf=0.1,
        imgsz=1280,
        tracker="botsort.yaml",
        verbose=False,
    )

    for result in results:
        if result.boxes.id is None:
            continue

        boxes     = result.boxes.xyxy.cpu().numpy()
        track_ids = result.boxes.id.cpu().numpy()

        for box, track_id in zip(boxes, track_ids):
            x1, y1, x2, y2 = map(int, box)
            w, h = x2 - x1, y2 - y1
            if w <= 0 or h <= 0:
                continue

            # відсікаємо великі статичні об'єкти
            if (w * h) / frame_area > BUILDING_THRESHOLD:
                continue

            cx, cy = x1 + w / 2.0, y1 + h / 2.0
            prof   = profiles[track_id]
            prof.update(cx, cy, w, h)
            seen_recently[track_id] = frame_idx
            score = prof.compute_score()

            if score is None:
                label     = f"PENDING  {len(prof.centers)}/{MIN_FRAMES_FOR_CLASSIFY}"
                color     = (0, 255, 255)
                is_target = False
            elif score >= SHAHED_SCORE_THRESHOLD:
                label     = f"TARGET  {score:.2f}"
                color     = (0, 255, 0)
                is_target = True
            else:
                label     = f"NOISE/BIRD  {score:.2f}"
                color     = (128, 128, 128)
                is_target = False

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                frame, label, (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2,
            )

            # вектор руху малюємо тільки для активних/очікуючих треків
            if is_target or score is None:
                hist = list(prof.centers)
                if len(hist) >= VECTOR_SMOOTHING:
                    old_cx, old_cy = hist[-VECTOR_SMOOTHING]
                    vx, vy = cx - old_cx, cy - old_cy
                    cv2.arrowedLine(
                        frame,
                        (int(cx), int(cy)),
                        (int(cx + vx * 5), int(cy + vy * 5)),
                        (0, 0, 255), 3, tipLength=0.3,
                    )

    # прибираємо зниклі треки
    stale = [tid for tid, last in seen_recently.items()
             if frame_idx - last > PROFILE_TTL]
    for tid in stale:
        profiles.pop(tid, None)
        seen_recently.pop(tid, None)

    cv2.putText(
        frame, f"ACTIVE TRACKS: {len(profiles)}",
        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
    )

    cv2.imshow("Shahed Detector", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
