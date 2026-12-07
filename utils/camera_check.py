import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import config

VIDEO_PATH = os.path.join(config.INPUT_DIR, "video.mp4")
THRESHOLD = 0.5  # histogram correlation below this between consecutive frames = a cut

cap = cv2.VideoCapture(VIDEO_PATH)
prev_hist = None
cuts = []
idx = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [50, 60], [0, 180, 0, 256])
    cv2.normalize(hist, hist)
    if prev_hist is not None:
        corr = cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL)
        if corr < THRESHOLD:
            cuts.append((idx, corr))
    prev_hist = hist
    idx += 1

cap.release()
print(f"Total frames: {idx}")
print(f"Detected {len(cuts)} camera cuts:")
for f, c in cuts:
    print(f"  cut at frame {f} (corr={c:.2f})")