"""
pitch/overlay105.py
Projects the standard 105 x 68 pitch markings onto broadcast frames with the fused
homographies. Lines on the painted lines = geometry is right.

Run from the project root:
    python pitch\\overlay105.py 174 250 735 1246
    python pitch\\overlay105.py homographies_nbjw.pkl 174 250      (other homography file)
Output: check_frames\\p105_f00174.jpg ...
"""
import os
import pickle
import sys

import cv2
import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import pitch105 as p5

ROOT = r"D:\Computer Vision\2DESTvsJSK"
H_FILE = "homographies_nbjw.pkl"
args = sys.argv[1:]
for a in list(args):
    if a.endswith(".pkl"):
        H_FILE = a
        args.remove(a)
if args and not args[0].isdigit():
    ROOT = args.pop(0)
VIDEO = os.environ.get("OVERLAY_VIDEO", os.path.join(ROOT, "input_videos", "video.mp4"))
OUT_DIR = os.path.join(ROOT, "check_frames")
DEFAULT_FRAMES = [174, 250, 450, 735, 1050, 1246]
VW, VH = 1916, 1080


def draw_pitch_on(img, G):
    """G: image->metres homography. Draws the markings in magenta; returns #segments drawn."""
    Hinv = np.linalg.inv(np.asarray(G, np.float64))
    c = np.asarray(G, np.float64) @ np.array([VW / 2.0, VH / 2.0, 1.0])
    c = c[:2] / c[2]
    w0 = np.sign((Hinv @ np.array([c[0], c[1], 1.0]))[2])
    n = 0
    for pl in p5.polylines():
        P = (Hinv @ np.hstack([pl, np.ones((len(pl), 1))]).T).T
        front = np.sign(P[:, 2]) == w0
        xy = P[:, :2] / np.where(np.abs(P[:, 2:3]) < 1e-9, 1e-9, P[:, 2:3])
        for k in range(len(pl) - 1):
            if not (front[k] and front[k + 1]):
                continue
            p1 = (int(np.clip(xy[k, 0], -1e5, 1e5)), int(np.clip(xy[k, 1], -1e5, 1e5)))
            p2 = (int(np.clip(xy[k + 1, 0], -1e5, 1e5)), int(np.clip(xy[k + 1, 1], -1e5, 1e5)))
            ok, q1, q2 = cv2.clipLine((0, 0, VW, VH), p1, p2)
            if ok:
                cv2.line(img, q1, q2, (255, 0, 255), 3, cv2.LINE_AA)
                n += 1
    return n


def main():
    frames = [int(a) for a in args] or DEFAULT_FRAMES
    with open(os.path.join(ROOT, "stubs", H_FILE), "rb") as f:
        Hs = pickle.load(f)["H"]
    os.makedirs(OUT_DIR, exist_ok=True)
    cap = cv2.VideoCapture(VIDEO)
    for fi in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, img = cap.read()
        if not ok:
            print("cannot read", fi)
            continue
        n = draw_pitch_on(img, Hs[fi])
        cv2.putText(img, "%s  frame %d  segments: %d" % (H_FILE, fi, n), (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 0), 3, cv2.LINE_AA)
        path = os.path.join(OUT_DIR, "p105_f%05d.jpg" % fi)
        cv2.imwrite(path, cv2.resize(img, (1280, 720)), [cv2.IMWRITE_JPEG_QUALITY, 90])
        print("saved", path)
    cap.release()
    print("Send me these images.")


if __name__ == "__main__":
    main()