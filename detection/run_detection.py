import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root

import cv2
import pickle
import config
from detection.detector import Detector

VIDEO_PATH = os.path.join(config.INPUT_DIR, "video.mp4")
OUTPUT_PATH = os.path.join(config.OUTPUT_DIR, "detection.mp4")
STUB_PATH = os.path.join(config.STUBS_DIR, "detections.pkl")

COLORS = {0: (0, 255, 255), 1: (255, 0, 255), 2: (0, 255, 0), 3: (0, 0, 0)}


def main():
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open {VIDEO_PATH} — did you save your clip there?")
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    os.makedirs(config.STUBS_DIR, exist_ok=True)
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)

    # --- Pass 1: detect (cached) ---
    if os.path.exists(STUB_PATH):
        print("Loading cached detections...")
        with open(STUB_PATH, "rb") as f:
            all_detections = pickle.load(f)
    else:
        detector = Detector(config.MODEL_PATH, conf=config.CONF_THRESHOLD, imgsz=config.IMG_SIZE)
        all_detections = []
        idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            all_detections.append(detector.detect_frame(frame))
            idx += 1
            if idx % 50 == 0:
                print(f"Detected {idx}/{total} frames")
        with open(STUB_PATH, "wb") as f:
            pickle.dump(all_detections, f)
        print(f"Saved detections stub ({len(all_detections)} frames).")

    # --- Pass 2: draw ---
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(OUTPUT_PATH, fourcc, fps, (width, height))

    counts_total = {0: 0, 1: 0, 2: 0, 3: 0}
    for idx in range(len(all_detections)):
        ret, frame = cap.read()
        if not ret:
            break
        for x1, y1, x2, y2, conf, cls_id in all_detections[idx]:
            counts_total[cls_id] += 1
            color = COLORS.get(cls_id, (200, 200, 200))
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            cv2.putText(frame, f"{config.CLASS_NAMES[cls_id]} {conf:.2f}",
                        (int(x1), int(y1) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
        out.write(frame)

    cap.release()
    out.release()

    # --- Ball-recall diagnostic (the number we care about) ---
    n = len(all_detections)
    frames_with_ball = sum(1 for dets in all_detections if any(d[5] == 0 for d in dets))
    print(f"\nSaved annotated video to {OUTPUT_PATH}")
    print(f"Total detections across clip: {counts_total}")
    print(f"Ball present in {frames_with_ball}/{n} frames ({100 * frames_with_ball / n:.1f}%)")


if __name__ == "__main__":
    main()