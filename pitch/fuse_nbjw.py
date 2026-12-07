"""
pitch/fuse_nbjw.py
Turns the per-frame NBJW cameras into a clean homography for EVERY frame.

  1. each processed frame's camera  ->  image -> pitch homography (105 x 68 m, corner origin)
  2. consensus check: a frame whose view disagrees with its neighbours (after moving the
     neighbours along the measured camera motion) is rejected
  3. every output frame = weighted fusion of nearby anchors, each transferred along the camera
     motion (so a fast pan does not blur anything) -> smooth, drift-free, no frozen frames

Inputs : stubs\\nbjw_cams.pkl , stubs\\cam_motion.pkl
Output : stubs\\homographies_nbjw.pkl   (H image->metres, valid = anchor kept, err = fusion spread)

Run from the project root:
    python pitch\\fuse_nbjw.py
"""
import os
import pickle
import sys

import cv2
import numpy as np

ROOT = sys.argv[1] if len(sys.argv) > 1 else r"D:\Computer Vision\2DESTvsJSK"
CAMS = os.path.join(ROOT, "stubs", "nbjw_cams.pkl")
MOT = os.path.join(ROOT, "stubs", "cam_motion.pkl")
OUT = os.path.join(ROOT, "stubs", "homographies_nbjw.pkl")

VW, VH = 1916, 1080
IMG_PTS = np.array([[0.10 * VW, 0.45 * VH], [0.90 * VW, 0.45 * VH],
                    [0.90 * VW, 0.95 * VH], [0.10 * VW, 0.95 * VH]], np.float32)
T_SHIFT = np.array([[1, 0, -52.5], [0, 1, -34.0], [0, 0, 1.0]])   # corner metres -> NBJW centre metres
OUT_M = 2.5          # a view point further than this from the consensus = outlier
NEIGH = 45           # +/- frames for the consensus check
MIN_RADIUS = 15      # +/- frames used for fusion (widened automatically in gaps)


def nrm(H):
    return H / H[2, 2]


def warp(H, pts):
    return cv2.perspectiveTransform(np.asarray(pts, np.float32).reshape(-1, 1, 2),
                                    np.asarray(H, np.float64)).reshape(-1, 2)


def cams_to_anchors(store):
    """NBJW P (centre-origin world) -> image->corner-metres homography per processed frame."""
    anchors, dropped = {}, 0
    for i, v in store["frames"].items():
        P = v.get("P")
        if P is None:
            continue
        Hc = np.array(P, np.float64)[:, [0, 1, 3]] @ T_SHIFT          # corner metres -> image
        if not np.all(np.isfinite(Hc)) or abs(np.linalg.det(Hc)) < 1e-14:
            dropped += 1
            continue
        G = nrm(np.linalg.inv(Hc))
        c = warp(G, [[VW / 2.0, 0.7 * VH]])[0]
        if not (-30 < c[0] < 135 and -30 < c[1] < 98):                  # nowhere near the pitch
            dropped += 1
            continue
        anchors[int(i)] = G
    return anchors, dropped


def fuse(anchors, Ms, n):
    A = [np.eye(3)]
    for t in range(n - 1):
        M = Ms[t] if t < len(Ms) and Ms[t] is not None else np.eye(3)
        A.append(nrm(M @ A[-1]))
    A = np.array(A)
    invA = np.array([np.linalg.inv(a) for a in A])
    keys = np.array(sorted(anchors))

    def pts_from(a, t):                      # the 4 view points of frame t, seen from anchor a
        return warp(anchors[a] @ A[a] @ invA[t], IMG_PTS)

    # 1) consensus rejection
    kept = []
    for a in keys:
        nb = [b for b in keys if b != a and abs(b - a) <= NEIGH]
        if len(nb) < 3:
            kept.append(a)
            continue
        med = np.median(np.array([pts_from(b, a) for b in nb]), axis=0)
        own = warp(anchors[a], IMG_PTS)
        if np.linalg.norm(own - med, axis=1).max() <= OUT_M:
            kept.append(a)
    kept = np.array(kept)
    if len(kept) == 0:
        raise RuntimeError("no anchor survived the consensus check")

    # 2) fusion for every frame
    H_out, errs = [], []
    for t in range(n):
        dist = np.abs(kept - t)
        R = max(MIN_RADIUS, int(dist.min()) + 10)
        sel = kept[dist <= R]
        preds = np.array([pts_from(a, t) for a in sel])
        med = np.median(preds, axis=0)
        ok = np.linalg.norm(preds - med, axis=2).max(axis=1) <= OUT_M
        if ok.any():
            sel, preds = sel[ok], preds[ok]
        w = np.exp(-0.5 * ((sel - t) / (R / 2.5)) ** 2)
        P = (preds * w[:, None, None]).sum(0) / w.sum()
        errs.append(float(np.linalg.norm(preds - P, axis=2).mean()))
        H_out.append(cv2.getPerspectiveTransform(IMG_PTS, P.astype(np.float32)).astype(np.float64))
    return H_out, kept, errs


def main():
    with open(CAMS, "rb") as f:
        store = pickle.load(f)
    with open(MOT, "rb") as f:
        Ms = pickle.load(f)["M"]
    n = len(Ms) + 1
    n_total = len(store["frames"])
    anchors, dropped = cams_to_anchors(store)
    print("NBJW frames: %d | with a camera: %d | dropped as implausible: %d"
          % (n_total, len(anchors) + dropped, dropped))
    H, kept, errs = fuse(anchors, Ms, n)
    kset = set(int(k) for k in kept)
    valid = [i in kset for i in range(n)]
    with open(OUT, "wb") as f:
        pickle.dump({"H": H, "valid": valid, "err": errs}, f)
    gaps = np.diff(np.concatenate([[0], kept, [n - 1]]))
    print("anchors kept after consensus: %d / %d (rejected %d)" % (len(kept), len(anchors), len(anchors) - len(kept)))
    print("largest gap between kept anchors: %d frames (%.1fs)" % (gaps.max(), gaps.max() / 30.0))
    print("fusion spread (m): median %.2f  p90 %.2f  max %.2f" % (np.median(errs), np.percentile(errs, 90), max(errs)))
    print("Saved ->", OUT)
    print("Check: python pitch\\overlay105.py 174 250 735 1246")
    print("       python pitch\\diagnose_radar.py \"%s\" homographies_nbjw.pkl" % ROOT)


if __name__ == "__main__":
    main()