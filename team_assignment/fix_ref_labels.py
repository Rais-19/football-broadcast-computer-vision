"""
pitch/fix_ref_labels.py   (v2 - per-frame colour test + referee confidence)

Problem: the team classifier sometimes labels a (white-kit) player "ref", and sometimes labels the
real referee as a player. Track-level colour is not reliable (an id can switch person), so this works
PER FRAME on every track that ever had a "ref" label:

  purple = share of torso pixels with a purple / violet hue  (the referee's kit)   -> confidence 0..1
  white  = share of torso pixels that are white              (JSK kit)

  1. both measured on the torso of every box of those tracks (one sequential pass over the video)
  2. purple is smoothed over +/- 4 neighbouring frames of the same track (occlusions, blur)
  3. purple >= 0.30                  -> label "ref"            (also fixes a referee labelled as a player)
     else, was labelled "ref":  white >= 0.30 -> team 2 (white kit),  otherwise the label is dropped
  4. the purple share is saved as the referee's CONFIDENCE (stubs\\ref_conf.pkl); the renderer draws
     at most ONE referee per frame - the most confident one.

Nothing is overwritten:  stubs\\team_perframe_fixed.pkl  and  stubs\\ref_conf.pkl

Run from the project root:
    python pitch\\fix_ref_labels.py
"""
import os
import pickle
import sys

import cv2
import numpy as np

ROOT = sys.argv[1] if len(sys.argv) > 1 else r"D:\Computer Vision\2DESTvsJSK"
VIDEO = os.path.join(ROOT, "input_videos", "video.mp4")
TRACKS = os.path.join(ROOT, "stubs", "tracks.pkl")
PERFRAME = os.path.join(ROOT, "stubs", "team_perframe.pkl")
OUT = os.path.join(ROOT, "stubs", "team_perframe_fixed.pkl")
OUT_CONF = os.path.join(ROOT, "stubs", "ref_conf.pkl")

PLAYER_CLASSES = (1, 2)
WHITE_TEAM = 2
PURPLE_MIN = 0.30
WHITE_MIN = 0.30
SMOOTH_HALF = 4


def torso_features(img, box):
    x1, y1, x2, y2 = [int(v) for v in box]
    h, w = y2 - y1, x2 - x1
    if h < 20 or w < 8:
        return None
    c = img[max(0, int(y1 + 0.22 * h)):int(y1 + 0.55 * h), max(0, int(x1 + 0.28 * w)):int(x2 - 0.28 * w)]
    if c.size == 0:
        return None
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    purple = ((hsv[:, 0] >= 110) & (hsv[:, 0] <= 155) & (hsv[:, 1] >= 45) & (hsv[:, 2] >= 50)).mean()
    white = ((hsv[:, 1] < 60) & (hsv[:, 2] > 150)).mean()
    return float(purple), float(white)


def smooth(values, half):
    out = []
    for k in range(len(values)):
        win = [v for v in values[max(0, k - half):k + half + 1] if v is not None]
        out.append(float(np.median(win)) if win else None)
    return out


def main():
    with open(TRACKS, "rb") as f:
        tracks = pickle.load(f)
    with open(PERFRAME, "rb") as f:
        teams = pickle.load(f)

    cand = {int(t) for t, per in teams.items() if any(v == "ref" for v in per.values())}
    by_frame = {}                                   # frame -> [(tid, box)]
    frames_of = {t: [] for t in cand}
    for i, dets in enumerate(tracks):
        for d in dets:
            tid = int(d[6])
            if tid in cand and int(d[5]) in PLAYER_CLASSES:
                by_frame.setdefault(i, []).append((tid, d[:4]))
                frames_of[tid].append(i)
    print("tracks that ever had a 'ref' label: %d | boxes to measure: %d" % (len(cand), sum(len(v) for v in by_frame.values())))

    feats = {t: {} for t in cand}                   # tid -> frame -> (purple, white)
    cap = cv2.VideoCapture(VIDEO)
    n = len(tracks)
    for i in range(n):
        ok, img = cap.read()
        if not ok:
            break
        for tid, box in by_frame.get(i, []):
            r = torso_features(img, box)
            if r:
                feats[tid][i] = r
        if (i + 1) % 300 == 0:
            print("  %d/%d" % (i + 1, n))
    cap.release()

    fixed = {t: dict(per) for t, per in teams.items()}
    conf = {}
    rows = []
    for tid in sorted(cand):
        fr = sorted(frames_of[tid])
        if not fr:
            continue
        p_raw = [feats[tid][f][0] if f in feats[tid] else None for f in fr]
        w_raw = [feats[tid][f][1] if f in feats[tid] else None for f in fr]
        p_s, w_s = smooth(p_raw, SMOOTH_HALF), smooth(w_raw, SMOOTH_HALF)
        per = fixed.setdefault(tid, {})
        before = sum(1 for v in teams[tid].values() if v == "ref")
        to_ref = to_white = dropped = 0
        conf[tid] = {}
        for f, p, w in zip(fr, p_s, w_s):
            if p is None:
                continue
            old = teams[tid].get(f)
            if p >= PURPLE_MIN:
                per[f] = "ref"
                conf[tid][f] = p
                to_ref += (old != "ref")
            elif old == "ref":
                if w is not None and w >= WHITE_MIN:
                    per[f] = WHITE_TEAM
                    to_white += 1
                else:
                    per.pop(f, None)
                    dropped += 1
        after = sum(1 for v in per.values() if v == "ref")
        mp = float(np.median([v for v in p_s if v is not None])) if any(v is not None for v in p_s) else 0
        rows.append((tid, fr[0], fr[-1], before, after, to_white, dropped, to_ref, mp))

    print("\n%-6s %-11s %-7s %-7s %-10s %-9s %-9s %s" %
          ("id", "frames", "ref", "ref", "-> team 2", "dropped", "+ref", "median"))
    print("%-6s %-11s %-7s %-7s %-10s %-9s %-9s %s" % ("", "", "before", "after", "(white)", "", "(added)", "purple"))
    for tid, a, b, bf, af, tw, dr, tr, mp in rows:
        print("%-6s %-11s %-7d %-7d %-10d %-9d %-9d %.2f" % (tid, "%d-%d" % (a, b), bf, af, tw, dr, tr, mp))
    tot_b, tot_a = sum(r[3] for r in rows), sum(r[4] for r in rows)
    print("\nref labels in total: %d -> %d" % (tot_b, tot_a))
    with open(OUT, "wb") as f:
        pickle.dump(fixed, f)
    with open(OUT_CONF, "wb") as f:
        pickle.dump(conf, f)
    print("Saved ->", OUT)
    print("Saved ->", OUT_CONF)
    print("Now rerun: python pitch\\render_radar105.py")


if __name__ == "__main__":
    main()