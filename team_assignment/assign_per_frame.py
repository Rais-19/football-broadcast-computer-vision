import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import bisect
import pickle
import numpy as np
from collections import defaultdict, Counter
from sklearn.cluster import KMeans
import config

STUB_PATH = os.path.join(config.STUBS_DIR, "tracks.pkl")
DET_PATH = os.path.join(config.STUBS_DIR, "detections.pkl")
VIDEO_PATH = os.path.join(config.INPUT_DIR, "video.mp4")
OUT_TEAMS = os.path.join(config.STUBS_DIR, "team_assignments.pkl")
OUT_VIDEO = os.path.join(config.OUTPUT_DIR, "team_perframe.mp4")

SAMPLES_PER_TRACK = 15
SMOOTH_WINDOW = 15
NEUTRAL = 128.0
REF_B_MAX = 100
REF_MIN_CHROMA = 18

MIN_LABEL_RUN = 20
MIN_TRACK_FRAMES = 10
REF_IOU = 0.3
OCCLUSION_IOU = 0.20
MIN_CLEAN_FRAMES = 1     # use clean frames whenever ANY exist


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / ua if ua > 0 else 0.0


def debounce_runs(labels, min_run):
    n = len(labels)
    if n == 0:
        return labels
    runs = []
    s = 0
    for i in range(1, n + 1):
        if i == n or labels[i] != labels[s]:
            runs.append((labels[s], s, i))
            s = i
    stable = None
    for lab, a, b in runs:
        if b - a >= min_run:
            stable = lab
            break
    if stable is None:
        return [Counter(labels).most_common(1)[0][0]] * n
    out = list(labels)
    cur = stable
    for lab, a, b in runs:
        if b - a >= min_run:
            cur = lab
        else:
            for i in range(a, b):
                out[i] = cur
    return out


def shirt_ab(frame, bbox):
    x1, y1, x2, y2 = map(int, bbox)
    x1, y1 = max(x1, 0), max(y1, 0)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    h, w = crop.shape[:2]
    patch = crop[int(0.20 * h):int(0.50 * h), int(0.30 * w):int(0.70 * w)]
    if patch.size == 0:
        return None
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).reshape(-1, 3)
    H, S, V = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    grass = (H > 35) & (H < 90) & (S > 50)
    dark = V < 40
    keep = ~(grass | dark)
    valid = lab[keep]
    if len(valid) < 5:
        valid = lab
    ab = valid[:, 1:3].astype(float)
    chroma = np.linalg.norm(ab - NEUTRAL, axis=1)
    if len(ab) >= 10:
        thr = np.percentile(chroma, 70)
        top = ab[chroma >= thr]
        return top.mean(axis=0) if len(top) >= 3 else ab.mean(axis=0)
    return ab.mean(axis=0)


def main():
    with open(STUB_PATH, "rb") as f:
        all_tracks = pickle.load(f)
    with open(DET_PATH, "rb") as f:
        all_detections = pickle.load(f)
    total_frames = len(all_tracks)

    appearances = defaultdict(list)
    for frame_idx, dets in enumerate(all_tracks):
        for x1, y1, x2, y2, conf, cls_id, tid in dets:
            if int(cls_id) in (1, 2):
                appearances[int(tid)].append((frame_idx, (x1, y1, x2, y2)))
    track_len = {tid: len(apps) for tid, apps in appearances.items()}

    cls3_boxes = []
    for dets in all_detections:
        cls3_boxes.append([tuple(map(float, d[:4])) for d in dets if int(d[5]) == 3])

    cap = cv2.VideoCapture(VIDEO_PATH)

    # --- Pass 0: per-track colour ---
    print("Pass 0: sampling track colors...")
    track_ab = {}
    n = len(appearances)
    for i, (tid, apps) in enumerate(appearances.items()):
        if len(apps) <= SAMPLES_PER_TRACK:
            sampled = apps
        else:
            idxs = np.linspace(0, len(apps) - 1, SAMPLES_PER_TRACK).astype(int)
            sampled = [apps[j] for j in idxs]
        vals = []
        for frame_idx, bbox in sampled:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret:
                continue
            ab = shirt_ab(frame, bbox)
            if ab is not None:
                vals.append(ab)
        if vals:
            track_ab[tid] = np.median(vals, axis=0)
        if (i + 1) % 25 == 0:
            print(f"  colors {i + 1}/{n} tracks")

    ref_candidates = {t for t, ab in track_ab.items()
                      if ab[1] < REF_B_MAX and np.linalg.norm(ab - NEUTRAL) > REF_MIN_CHROMA}
    non_ref = [t for t in track_ab if t not in ref_candidates]

    X = np.array([track_ab[t] for t in non_ref])
    km = KMeans(n_clusters=2, n_init=10, random_state=0).fit(X)
    centers = km.cluster_centers_
    red_cluster = 0 if np.linalg.norm(centers[0] - NEUTRAL) > np.linalg.norm(centers[1] - NEUTRAL) else 1
    red_center = centers[red_cluster]
    white_center = centers[1 - red_cluster]

    ref_center = (np.median(np.array([track_ab[t] for t in ref_candidates]), axis=0)
                  if ref_candidates else None)

    print(f"\n[diag] red=({red_center[0]:.0f},{red_center[1]:.0f})  "
          f"white=({white_center[0]:.0f},{white_center[1]:.0f})  "
          f"ref={'none' if ref_center is None else f'({ref_center[0]:.0f},{ref_center[1]:.0f})'}")

    def classify(ab):
        d_red = np.linalg.norm(ab - red_center)
        d_white = np.linalg.norm(ab - white_center)
        if ref_center is not None:
            d_ref = np.linalg.norm(ab - ref_center)
            if d_ref < d_red and d_ref < d_white:
                return "ref"
        return 1 if d_red < d_white else 2

    # --- Pass 1: occlusion-aware per-frame classification ---
    print("\nPass 1: classifying every frame (occlusion-aware)...")
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    raw_all, raw_clean = [], []
    occluded_count = 0
    for idx in range(total_frames):
        ret, frame = cap.read()
        if not ret:
            raw_all.append({})
            raw_clean.append({})
            continue
        boxes = [(int(tid), (x1, y1, x2, y2))
                 for x1, y1, x2, y2, conf, cls_id, tid in all_tracks[idx] if int(cls_id) in (1, 2)]
        extra = cls3_boxes[idx] if idx < len(cls3_boxes) else []
        fr_all, fr_clean = {}, {}
        for j, (tid, bb) in enumerate(boxes):
            ab = shirt_ab(frame, bb)
            if ab is None:
                continue
            lab = classify(ab)
            fr_all[tid] = lab
            contaminated = False
            for k, (_, nb) in enumerate(boxes):
                if k != j and iou(bb, nb) > OCCLUSION_IOU:
                    contaminated = True
                    break
            if not contaminated:
                for nb in extra:
                    if iou(bb, nb) > OCCLUSION_IOU:
                        contaminated = True
                        break
            if contaminated:
                occluded_count += 1
            else:
                fr_clean[tid] = lab
        raw_all.append(fr_all)
        raw_clean.append(fr_clean)
        if (idx + 1) % 200 == 0:
            print(f"  frames {idx + 1}/{total_frames}")
    print(f"  (skipped {occluded_count} occluded colour samples)")

    seq_all, seq_clean = defaultdict(list), defaultdict(list)
    for idx, fr in enumerate(raw_all):
        for tid, l in fr.items():
            seq_all[tid].append((idx, l))
    for idx, fr in enumerate(raw_clean):
        for tid, l in fr.items():
            seq_clean[tid].append((idx, l))

    chosen = {tid: (seq_clean[tid] if len(seq_clean.get(tid, [])) >= MIN_CLEAN_FRAMES else seq_all[tid])
              for tid in seq_all}

    # --- Smoothing + run-length debounce ---
    smoothed = defaultdict(dict)
    for tid, seq in chosen.items():
        if not seq:
            continue
        frames = [f for f, _ in seq]
        labs = [l for _, l in seq]
        sm = []
        for i in range(len(seq)):
            lo = max(0, i - SMOOTH_WINDOW // 2)
            hi = min(len(seq), i + SMOOTH_WINDOW // 2 + 1)
            sm.append(Counter(labs[lo:hi]).most_common(1)[0][0])
        sm = debounce_runs(sm, MIN_LABEL_RUN)
        for f, l in zip(frames, sm):
            smoothed[tid][f] = l

    # --- Hold label through occluded frames ---
    for tid, apps in appearances.items():
        if tid not in smoothed or not smoothed[tid]:
            continue
        clean_frames = sorted(smoothed[tid].keys())
        for f, _ in apps:
            if f in smoothed[tid]:
                continue
            i = bisect.bisect_left(clean_frames, f)
            cands = []
            if i < len(clean_frames):
                cands.append(clean_frames[i])
            if i > 0:
                cands.append(clean_frames[i - 1])
            nearest = min(cands, key=lambda c: abs(c - f))
            smoothed[tid][f] = smoothed[tid][nearest]

    # --- team_of for downstream (NO cleanup — it was overwriting valid referee frames) ---
    team_of = {tid: Counter(smoothed[tid].values()).most_common(1)[0][0]
               for tid in smoothed if smoothed[tid]}

    # --- Manual overrides ---
    for tid, start, end, forced in getattr(config, "TEAM_OVERRIDE_FRAMES", []):
        if tid in smoothed:
            for f in list(smoothed[tid]):
                if f >= start and (end is None or f <= end):
                    smoothed[tid][f] = forced

    with open(OUT_TEAMS, "wb") as f:
        pickle.dump(team_of, f)
    with open(os.path.join(config.STUBS_DIR, "team_perframe.pkl"), "wb") as f:
        pickle.dump({tid: dict(d) for tid, d in smoothed.items()}, f)

    # --- Persistent class-3 referee boxes ---
    cls3_valid = []
    for idx in range(total_frames):
        cur = cls3_boxes[idx] if idx < len(cls3_boxes) else []
        prev = cls3_boxes[idx - 1] if 0 <= idx - 1 < len(cls3_boxes) else []
        nxt = cls3_boxes[idx + 1] if idx + 1 < len(cls3_boxes) else []
        cls3_valid.append([b for b in cur
                           if any(iou(b, p) > REF_IOU for p in prev)
                           or any(iou(b, x) > REF_IOU for x in nxt)])

    # --- Pass 2: render ---
    print("\nPass 2: rendering...")
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(OUT_VIDEO, fourcc, fps, (width, height))
    display = {1: (0, 0, 255), 2: (255, 255, 255), "ref": (0, 255, 255)}

    for idx in range(total_frames):
        ret, frame = cap.read()
        if not ret:
            break
        drawn_boxes = []
        for x1, y1, x2, y2, conf, cls_id, tid in all_tracks[idx]:
            tid = int(tid)
            if int(cls_id) not in (1, 2) or track_len.get(tid, 0) < MIN_TRACK_FRAMES:
                continue
            lab = smoothed.get(tid, {}).get(idx)
            if lab is None:
                continue
            color = display[lab]
            text = "REF" if lab == "ref" else f"ID{tid}"
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            cv2.putText(frame, text, (int(x1), int(y1) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            drawn_boxes.append((x1, y1, x2, y2))

        for b in cls3_valid[idx]:
            if any(iou(b, db) > REF_IOU for db in drawn_boxes):
                continue
            rx1, ry1, rx2, ry2 = map(int, b)
            cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), (0, 255, 255), 2)
            cv2.putText(frame, "REF", (rx1, ry1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        out.write(frame)
        if (idx + 1) % 200 == 0:
            print(f"  rendered {idx + 1}/{total_frames}")

    cap.release()
    out.release()

    nr = sum(1 for v in team_of.values() if v == 1)
    nw = sum(1 for v in team_of.values() if v == 2)
    nref = sum(1 for v in team_of.values() if v == "ref")
    print(f"\nTeams  →  red: {nr}, white: {nw}, referee: {nref}")
    print(f"Saved validation video to {OUT_VIDEO}")


if __name__ == "__main__":
    main()