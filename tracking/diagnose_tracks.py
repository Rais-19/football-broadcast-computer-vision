"""
pitch/diagnose_tracks.py   (read-only)
Measures how badly the player tracker fragments people (ID switches / broken tracks), so we can
improve the tracker and PROVE it got better.

No ground truth is needed. The proxies:
  * unique ids vs ~23 real people on the pitch (22 players + referee)  -> fragmentation
  * track-length histogram (lots of short tracks = churn)
  * births / deaths in the MIDDLE of the image (a person does not appear from nowhere)
  * "break-and-resume" links: a track dies mid-image and another one is born nearby <= 1.5 s later
    -> one person split in two ids (counted in pitch metres with the NBJW homographies)
  * duplicate boxes: two boxes on the same person in the same frame
  * the 10 one-second windows with the most id churn (go and look at those frames)

Run from the project root:
    python pitch\\diagnose_tracks.py
Save the printout: after the tracker is improved we run it again and compare.
"""
import os
import pickle
import sys
from collections import Counter, defaultdict

import cv2
import numpy as np

ROOT = sys.argv[1] if len(sys.argv) > 1 else r"D:\Computer Vision\2DESTvsJSK"
TRACKS = os.path.join(ROOT, "stubs", sys.argv[2] if len(sys.argv) > 2 else "tracks.pkl")
HOMOG = os.path.join(ROOT, "stubs", "homographies_nbjw.pkl")
VW, VH = 1916, 1080
BORDER = 0.04            # within 4% of an image edge = legitimately entering / leaving the view
PLAYER_CLASSES = (1, 2)
MAX_GAP = 45             # frames
SPEED, SLACK = 10.0, 2.5 # m/s, m


def load(p):
    with open(p, "rb") as f:
        return pickle.load(f)


def at_border(b):
    cx, cy = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
    return cx < BORDER * VW or cx > (1 - BORDER) * VW or b[3] > (1 - BORDER) * VH or b[1] < BORDER * VH * 0.5


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def main():
    tracks = load(TRACKS)
    Hs = load(HOMOG)["H"] if os.path.exists(HOMOG) else None
    n = len(tracks)
    box = defaultdict(dict)
    for i, dets in enumerate(tracks):
        for d in dets:
            if int(d[5]) in PLAYER_CLASSES:
                box[int(d[6])][i] = [float(v) for v in d[:4]]

    def feet_m(tid, f):
        b = box[tid][f]
        p = cv2.perspectiveTransform(np.array([[[(b[0] + b[2]) / 2.0, b[3]]]], np.float32),
                                     np.asarray(Hs[f], np.float64))[0, 0]
        return p

    info = {}
    for tid, fr in box.items():
        fs = sorted(fr)
        info[tid] = (fs[0], fs[-1], len(fs))
    lens = np.array([v[2] for v in info.values()])
    per_frame = np.mean([sum(1 for d in dets if int(d[5]) in PLAYER_CLASSES) for dets in tracks])

    print("=" * 62)
    print("frames: %d | avg player boxes/frame: %.1f | unique player ids: %d  (real people ~ 23)"
          % (n, per_frame, len(info)))
    print("track length: <10 frames: %d | 10-29: %d | 30-89: %d | >=90: %d | median %d"
          % ((lens < 10).sum(), ((lens >= 10) & (lens < 30)).sum(), ((lens >= 30) & (lens < 90)).sum(),
             (lens >= 90).sum(), int(np.median(lens))))

    ref_ids = set(int(d[6]) for dets in tracks for d in dets if int(d[5]) == 3)
    if ref_ids:
        ref_fr = [i for i, dets in enumerate(tracks) if any(int(d[5]) == 3 for d in dets)]
        gaps = np.diff(ref_fr) - 1 if len(ref_fr) > 1 else np.array([0])
        print("referee class (3): %d ids | boxes in %d/%d frames | longest frame gap without a referee box: %d"
              % (len(ref_ids), len(ref_fr), n, int(gaps.max()) if len(gaps) else 0))

    births, deaths = [], []
    for tid, (a, b, _) in info.items():
        if a > 0 and not at_border(box[tid][a]):
            births.append((tid, a))
        if b < n - 1 and not at_border(box[tid][b]):
            deaths.append((tid, b))
    print("\nbirths in the MIDDLE of the image (frame > 0): %d" % len(births))
    print("deaths in the MIDDLE of the image (not last frame): %d" % len(deaths))

    if Hs is not None:
        links = 0
        used = set()
        for tid, d in deaths:
            pe = feet_m(tid, d)
            best = None
            for (t2, a) in births:
                gap = a - d
                if t2 == tid or t2 in used or not (1 <= gap <= MAX_GAP):
                    continue
                pb = feet_m(t2, a)
                dist = float(np.hypot(pe[0] - pb[0], pe[1] - pb[1]))
                if dist <= SPEED * gap / 30.0 + SLACK and (best is None or dist < best[0]):
                    best = (dist, t2)
            if best:
                used.add(best[1])
                links += 1
        print("break-and-resume links (one person, two ids, gap <= 1.5 s): %d  <- ID fragmentation" % links)

    dup = 0
    for i, dets in enumerate(tracks):
        bs = [[float(v) for v in d[:4]] for d in dets if int(d[5]) in PLAYER_CLASSES]
        dup += sum(1 for k in range(len(bs)) for m in range(k + 1, len(bs)) if iou(bs[k], bs[m]) > 0.7)
    print("duplicate boxes (IoU > 0.7, same frame, summed over frames): %d" % dup)

    churn = Counter()
    for tid, a in births:
        churn[a // 30] += 1
    for tid, b in deaths:
        churn[b // 30] += 1
    print("\nmost id churn (births+deaths mid-image) in one-second windows:")
    for sec, c in churn.most_common(10):
        print("  frames %4d-%4d : %d events" % (sec * 30, sec * 30 + 29, c))
    print("\nSave this printout. After the tracker change we rerun it and compare the numbers.")


if __name__ == "__main__":
    main()