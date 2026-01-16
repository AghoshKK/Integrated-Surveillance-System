import cv2
import os
import math
from detector import WeaponDetector
from tracker import SimpleSORT
from reid import ReID, cosine_similarity
from anomaly import anomaly_score_frame, load_autoencoder
from fusion import fuse
from utils import crop

# ===============================
# CONFIG
# ===============================
VIDEO = "data/test.mp4"
FRAME_SKIP = 5
ANOMALY_SKIP = 15

REID_THRESHOLD_STRICT = 0.75   # good cameras
REID_THRESHOLD_LOOSE  = 0.65   # poor cameras / motion blur

RUN_SPEED_THRESHOLD = 40       # pixels per frame (tune if needed)
QUERY_DIR = "data/query"

# ===============================
# INIT MODELS
# ===============================
detector = WeaponDetector()
tracker = SimpleSORT()
reid = ReID()
ae = load_autoencoder("models/ae.pth")

# ===============================
# LOAD ROBBER QUERY IMAGES
# ===============================
robber_feats = []

if os.path.exists(QUERY_DIR):
    for fname in os.listdir(QUERY_DIR):
        if fname.lower().endswith((".jpg", ".png")):
            img = cv2.imread(os.path.join(QUERY_DIR, fname))
            if img is not None:
                feat = reid.extract(img)
                robber_feats.append(feat)

print(f"[INFO] Loaded {len(robber_feats)} robber query images")

if len(robber_feats) == 0:
    print("[WARNING] No robber images found! ReID will not work.")

# ===============================
# VIDEO LOOP
# ===============================
cap = cv2.VideoCapture(VIDEO)
frame_id = 0

# store previous centers for motion analysis
prev_centers = {}

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_id += 1
    weapons = []
    anomaly = 0
    tracks = []

    # ===============================
    # DETECTION + TRACKING
    # ===============================
    if frame_id % FRAME_SKIP == 0:
        boxes, _ = detector.detect(frame)
        tracks = tracker.update(boxes)

    # ===============================
    # PIXEL-LEVEL ANOMALY (AUTOENCODER)
    # ===============================
    if frame_id % ANOMALY_SKIP == 0:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        anomaly = anomaly_score_frame(ae, gray)

    alert = fuse(anomaly, weapons)

    # ===============================
    # REID + MOTION FUSION (CORE LOGIC)
    # ===============================
    for tr in tracker.tracks:
        x1, y1, x2, y2 = map(int, tr.box)
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2

        # -------- motion speed --------
        speed = 0
        if tr.id in prev_centers:
            px, py = prev_centers[tr.id]
            speed = math.sqrt((cx - px)**2 + (cy - py)**2)

        prev_centers[tr.id] = (cx, cy)

        crop_img = crop(frame, tr.box)
        if crop_img.size == 0:
            continue

        label = f"ID:{tr.id}"
        color = (0, 255, 0)

        # -------- REID matching --------
        if robber_feats:
            feat = reid.extract(crop_img)
            sims = [cosine_similarity(feat, rf) for rf in robber_feats]
            best_sim = max(sims)

            # CASE 1: strong ReID match
            if best_sim >= REID_THRESHOLD_STRICT:
                label = f"ROBBER ({best_sim:.2f})"
                color = (0, 0, 255)

            # CASE 2: weak ReID + strong motion (CCTV-3 fix)
            elif best_sim >= REID_THRESHOLD_LOOSE and speed > RUN_SPEED_THRESHOLD:
                label = f"SUSPECT RUNNING ({best_sim:.2f})"
                color = (0, 0, 255)

        # -------- motion-only anomaly --------
        if speed > RUN_SPEED_THRESHOLD:
            cv2.putText(
                frame,
                "ABNORMAL MOTION",
                (x1, y2 + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2
            )

        # draw box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3 if color==(0,0,255) else 2)
        cv2.putText(
            frame,
            label,
            (x1, y1 - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )

    # ===============================
    # ALERT DISPLAY
    # ===============================
    if alert:
        cv2.putText(
            frame,
            alert,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0,0,255),
            2
        )

    cv2.imshow("Cross-Camera Surveillance (ReID + Motion)", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
