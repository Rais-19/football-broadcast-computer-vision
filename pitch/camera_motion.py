"""
pitch/camera_motion.py   (step 1 of the camera pipeline)
Measures the camera motion between consecutive frames from the VIDEO ITSELF
(optical flow on background features + RANSAC homography).  No pitch keypoints.

  - players are masked out (boxes from tracks.pkl)
  - screen-fixed overlays are masked (scoreboard, logo, watermark)
  - forward-backward check removes bad flow tracks

Output: stubs\\cam_motion.pkl = {"M": [3x3 or None], "inliers": [...], "ok": [...]}
        M[i] maps pixels of frame i  ->  frame i+1   (full-resolution coordinates)

Run from the project root:
    python pitch\\camera_motion.py
"""
import os
import pickle
import sys

import cv2
import numpy as np

ROOT = sys.argv[1] if len(sys.argv) > 1 else r"D:\Computer Vision\2DESTvsJSK"
VIDEO = os.path.join(ROOT, "input_videos", "video.mp4")
TRACKS = os.path.join(ROOT, "stubs", "tracks.pkl")
OUT = os.path.join(ROOT, "stubs", "cam_motion.pkl")

S = 0.5                      # work at half resolution
MAX_PTS = 1500
MIN_INLIERS = 40
FB_TOL = 1.0                 # forward-backward error (half-res px)
RANSAC_PX = 2.0
# screen-fixed overlays as fractions of the frame: (x0, y0, x1, y1)
HUD_BOXES = [(0.00, 0.00, 0.26, 0.13),    # scoreboard
             (0.78, 0.00, 1.00, 0.14),    # channel logo
             (0.78, 0.82, 0.98, 0.93)]    # screen watermark


def make_mask(h, w, dets):
    m = np.full((h, w), 255, np.uint8)
    for x0, y0, x1, y1 in HUD_BOXES:
        m[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)] = 0
    for d in dets:
        x1, y1, x2, y2 = [int(v * S) for v in d[:4]]
        m[max(0, y1 - 6):max(0, y2 + 6), max(0, x1 - 6):max(0, x2 + 6)] = 0
    return m


def estimate(prev, curr, mask):
    pts = cv2.goodFeaturesToTrack(prev, MAX_PTS, 0.01, 8, mask=mask)
    if pts is None or len(pts) < 60:
        return None, 0
    lk = dict(winSize=(31, 31), maxLevel=4,
              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    p1, st1, _ = cv2.calcOpticalFlowPyrLK(prev, curr, pts, None, **lk)
    p0, st0, _ = cv2.calcOpticalFlowPyrLK(curr, prev, p1, None, **lk)
    good = (st1.ravel() == 1) & (st0.ravel() == 1) & \
           (np.linalg.norm(pts - p0, axis=2).ravel() < FB_TOL)
    if good.sum() < 60:
        return None, int(good.sum())
    H, inl = cv2.findHomography(pts[good], p1[good], cv2.RANSAC, RANSAC_PX)
    if H is None:
        return None, 0
    n_in = int(inl.sum())
    return (H if n_in >= MIN_INLIERS else None), n_in


def main():
    with open(TRACKS, "rb") as f:
        tracks = pickle.load(f)
    cap = cv2.VideoCapture(VIDEO)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("cannot read video")
    h, w = int(frame.shape[0] * S), int(frame.shape[1] * S)
    gray = lambda fr: cv2.cvtColor(cv2.resize(fr, (w, h)), cv2.COLOR_BGR2GRAY)
    prev = gray(frame)
    Sm = np.diag([S, S, 1.0])
    Sinv = np.linalg.inv(Sm)

    Ms, inliers, oks = [], [], []
    n = len(tracks)
    for i in range(1, n):
        ok, frame = cap.read()
        if not ok:
            break
        curr = gray(frame)
        mask = make_mask(h, w, tracks[i - 1])
        Hh, n_in = estimate(prev, curr, mask)
        Ms.append(Sinv @ Hh @ Sm if Hh is not None else None)
        inliers.append(n_in)
        oks.append(Hh is not None)
        prev = curr
        if i % 300 == 0:
            print("  %d/%d" % (i, n))
    cap.release()

    with open(OUT, "wb") as f:
        pickle.dump({"M": Ms, "inliers": inliers, "ok": oks}, f)

    vw, vh = frame.shape[1], frame.shape[0]
    c = np.array([[[vw / 2.0, vh / 2.0]]], np.float32)
    sp = [float(np.linalg.norm(cv2.perspectiveTransform(c, M)[0, 0] - c[0, 0]))
          for M in Ms if M is not None]
    bad = [i for i, o in enumerate(oks) if not o]
    print("frame pairs: %d | motion solved: %d (%.1f%%)" % (len(oks), sum(oks), 100.0 * sum(oks) / len(oks)))
    print("inliers: median %d  p10 %d  min %d" % (np.median(inliers), np.percentile(inliers, 10), min(inliers)))
    print("camera motion px/frame (image centre): median %.1f  p90 %.1f  max %.1f"
          % (np.median(sp), np.percentile(sp, 90), max(sp)))
    print("failed pairs: %d  first 15: %s" % (len(bad), bad[:15]))
    print("first 30 frames, motion px/frame:", [round(x) for x in sp[:30]])
    print("Saved -> %s" % OUT)


if __name__ == "__main__":
    main()