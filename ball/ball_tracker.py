"""
Ball Tracker v9 — Kalman Filter + Size Validation
File: D:\\Computer Vision\\2DESTvsJSK\\ball\\ball_tracker.py

v9 fixes over v8:
  v8 had the Kalman gate working (jumps reduced) but accepted ANY
  detection within the gate — including 50px-wide player bodies.
  The ball is small (8-35px diameter). A detection bigger than that
  is NOT a ball, even if it's inside the gate.

  v9 adds:
  1. Bounding box size filter: reject detections too large or too
     small to be a ball (kills "tracker on player body" errors)
  2. Stricter re-acquisition: after losing track, require BOTH
     high confidence AND valid ball size before accepting
  3. Aspect ratio filter: ball bbox should be roughly square

Pipeline:
  1. Load SAHI + fullframe fallback (same as v8)
  2. Manual suppress for GK hands / ball-out sections
  3. Size-validated Kalman filter tracking
  4. Outlier rejection
  5. Linear interpolation for short gaps

Input:  stubs/ball_sahi.pkl, stubs/ball_fullframe.pkl
Output: stubs/ball_track.pkl
"""

import json
import pickle
import numpy as np
import os

# --- paths ---------------------------------------------------------------
ROOT     = r"D:\Computer Vision\2DESTvsJSK"
SAHI_PKL = os.path.join(ROOT, "stubs", "ball_sahi.pkl")
FF_PKL   = os.path.join(ROOT, "stubs", "ball_fullframe.pkl")
OUT_PKL  = os.path.join(ROOT, "stubs", "ball_track.pkl")

# --- frame geometry ------------------------------------------------------
FRAME_W, FRAME_H = 1920, 1080

# --- spatial filters -----------------------------------------------------
EDGE_MARGIN  = 50
STANDS_Y_MAX = 120

# --- ball size validation ------------------------------------------------
BALL_MIN_SIZE    = 6     # px — minimum bbox width or height
BALL_MAX_SIZE    = 45    # px — maximum bbox width or height
BALL_MAX_ASPECT  = 2.5   # max(w/h, h/w) — ball should be roughly square

# --- manual overrides ----------------------------------------------------
MANUAL_SUPPRESS = [
    (0, 149, None),      # ball not visible (throw-in); frames 150-230 are hand-clicked
    (330, 510, None),    # GK holding ball in hands
]

# --- merging detections from the two sources ------------------------------
DEDUP_DIST = 12          # px — same ball seen by SAHI and fullframe -> keep higher conf

# --- hand-clicked ball positions (see ball/label_gap.py) --------------------
# Frames covered by these clicks are injected as detections INSTEAD of being
# blanked, so the Kalman filter stays alive through the GK-holds-the-ball gap.
MANUAL_BALL_JSON = os.path.join(ROOT, "annotation", "ball_manual.json")
MANUAL_BOX  = 20         # px — box drawn around each clicked position
MANUAL_MAX_GAP = 20      # frames — clicks further apart are NOT joined (separate zones)
MANUAL_CONF = 0.5        # neutral confidence (1.0 would disable the challenger rule)

# --- candidate selection (v11) ---------------------------------------------
# Among detections inside the gate, pick the best SCORE, not the nearest:
#   score = confidence - DIST_PENALTY * distance_to_prediction
# 0.002/px means 100px farther costs 0.2 confidence. A confident ball beats a
# weak false positive that happens to sit right on the prediction.
DIST_PENALTY = 0.002

# --- challenger / re-lock (v12) ---------------------------------------------
# Diagnosis: the tracker can stay locked on a wrong object that keeps feeding
# detections while the REAL ball (conf 0.6-0.7) sits outside the gate.
# A "challenger" = consecutive strong detections outside the gate that follow
# a smooth path. If it is clearly more confident than the current track, switch.
CHALLENGE_CONF = 0.55    # min confidence for a challenger detection
CHAL_CONFIRM   = 3       # consistent detections needed before switching
CHAL_STEP      = 80      # px per frame — max jump between challenger detections
CHAL_MAX_SKIP  = 3       # frames a challenger chain may skip (missed detections)
CHAL_MARGIN    = 0.10    # challenger mean conf must beat track conf by this

# --- Kalman filter -------------------------------------------------------
PROCESS_NOISE_STD  = 25.0   # px/frame^2 — acceleration noise (allows kicks)
MEASUREMENT_NOISE  = 12.0   # px — detection bbox center noise
GATE_RADIUS        = 120    # px — max distance from prediction to accept
GATE_GROW          = 12     # px per lost frame — gate widens when searching
MAX_GATE           = 350    # px — hard ceiling on gate radius

# --- tracking states -----------------------------------------------------
INIT_MIN_CONF    = 0.40
CONFIRM_FRAMES   = 3
MIN_CONF         = 0.20
REACQUIRE_AFTER  = 45       # frames without update before global search
REACQUIRE_CONF   = 0.50
GIVE_UP_AFTER    = 120      # frames without update before resetting

# --- outlier rejection ---------------------------------------------------
OUTLIER_WINDOW    = 10
OUTLIER_THRESHOLD = 150

# --- interpolation -------------------------------------------------------
MAX_INTERP_GAP   = 45
MAX_INTERP_SPEED = 40    # px/frame — short gaps: bridging faster than this is implausible
MAX_INTERP_SPEED_LONG = 28   # px/frame — stricter limit for gaps longer than 5 frames


# =========================================================================
# Kalman Filter
# =========================================================================
class BallKalman:
    """
    Constant-velocity Kalman filter for ball tracking.
    State: [x, y, vx, vy]  —  position and velocity in pixels.
    Measurement: [x, y]    —  center of detected bounding box.
    """

    def __init__(self, x, y, vx=0.0, vy=0.0):
        self.x = np.array([x, y, vx, vy], dtype=float)

        # Initial covariance — moderate uncertainty
        self.P = np.diag([20.0**2, 20.0**2, 40.0**2, 40.0**2])

        # State transition: constant velocity, dt=1 frame
        self.F = np.array([
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ], dtype=float)

        # Measurement matrix: observe position only
        self.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
        ], dtype=float)

        # Process noise — discrete white noise acceleration model
        q = PROCESS_NOISE_STD
        self.Q = np.array([
            [q**2/4, 0,      q**2/2, 0     ],
            [0,      q**2/4, 0,      q**2/2],
            [q**2/2, 0,      q**2,   0     ],
            [0,      q**2/2, 0,      q**2  ],
        ], dtype=float)

        # Measurement noise
        r = MEASUREMENT_NOISE
        self.R = np.diag([r**2, r**2])

        self.frames_without_update = 0

    def predict(self):
        """Predict next state. Call once per frame."""
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.frames_without_update += 1
        return self.x[:2].copy()

    def update(self, z):
        """Update state with measurement [x, y]."""
        z = np.array(z, dtype=float)
        innovation = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R         # innovation cov
        K = self.P @ self.H.T @ np.linalg.inv(S)        # Kalman gain
        self.x = self.x + K @ innovation
        self.P = (np.eye(4) - K @ self.H) @ self.P
        self.frames_without_update = 0

    @property
    def predicted_pos(self):
        return self.x[:2].copy()

    @property
    def velocity(self):
        return self.x[2:4].copy()

    @property
    def speed(self):
        return np.linalg.norm(self.velocity)

    def distance_to(self, z):
        """Euclidean distance from measurement to current predicted position."""
        return np.linalg.norm(np.array(z) - self.x[:2])

    @property
    def current_gate(self):
        """Dynamic gate: tight when tracking, widens when lost."""
        gate = GATE_RADIUS + self.frames_without_update * GATE_GROW
        return min(gate, MAX_GATE)


# =========================================================================
# Helpers
# =========================================================================
def center(bbox):
    return ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0)


def dist(a, b):
    return ((a[0]-b[0])**2 + (a[1]-b[1])**2) ** 0.5


def is_invalid_zone(bbox):
    cx, cy = center(bbox)
    if (cx < EDGE_MARGIN or cx > FRAME_W - EDGE_MARGIN or
        cy < EDGE_MARGIN or cy > FRAME_H - EDGE_MARGIN):
        return True
    if cy < STANDS_Y_MAX:
        return True
    return False


def is_valid_ball_size(bbox):
    """Check if bounding box dimensions are consistent with a ball."""
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    if w < BALL_MIN_SIZE or h < BALL_MIN_SIZE:
        return False
    if w > BALL_MAX_SIZE or h > BALL_MAX_SIZE:
        return False
    aspect = max(w, h) / max(min(w, h), 1)
    if aspect > BALL_MAX_ASPECT:
        return False
    return True


def merge_duplicates(dets):
    """Merge detections of the same object from different sources (keep higher conf)."""
    dets = sorted(dets, key=lambda d: -d["confidence"])
    kept = []
    for d in dets:
        c = center(d["bbox"])
        if all(dist(c, center(k["bbox"])) > DEDUP_DIST for k in kept):
            kept.append(d)
    return kept


def load_manual_positions():
    """
    Hand-clicked ball positions -> {frame: bbox}.
      - every click is injected at its own frame
      - frames BETWEEN two consecutive clicks are interpolated, but only if the
        clicks are at most MANUAL_MAX_GAP frames apart (separate labeled zones
        are never joined) and neither one is a 'not visible' mark (null)
    """
    if not os.path.exists(MANUAL_BALL_JSON):
        return {}
    with open(MANUAL_BALL_JSON) as f:
        pts = json.load(f).get("points", {})
    keys = sorted((int(k), v if isinstance(v, list) else None)
                  for k, v in pts.items())
    half = MANUAL_BOX / 2.0
    out = {}

    def box(x, y):
        return [x - half, y - half, x + half, y + half]

    for f0, p0 in keys:
        if p0 is not None:
            out[f0] = box(p0[0], p0[1])
    for (f0, p0), (f1, p1) in zip(keys, keys[1:]):
        if p0 is None or p1 is None or f1 - f0 > MANUAL_MAX_GAP:
            continue
        for f in range(f0, f1 + 1):
            a = (f - f0) / max(1, f1 - f0)
            out[f] = box(p0[0] + a * (p1[0] - p0[0]),
                         p0[1] + a * (p1[1] - p0[1]))
    return out


# =========================================================================
# STEP 1: Load detections (SAHI + fullframe fallback)
# =========================================================================
def load_detections(sahi_path, ff_path):
    with open(sahi_path, "rb") as f:
        sahi_data = pickle.load(f)
    with open(ff_path, "rb") as f:
        ff_data = pickle.load(f)

    num_frames = max(max(sahi_data.keys()), max(ff_data.keys())) + 1
    filtered = []
    stats = {"sahi_used": 0, "ff_fallback": 0, "edge_filtered": 0,
             "size_filtered": 0, "manual_suppressed": 0, "passed": 0}

    suppress_frames = set()
    for start, end, _ in MANUAL_SUPPRESS:
        for f_num in range(start, end + 1):
            suppress_frames.add(f_num)

    manual = load_manual_positions()
    stats["manual_injected"] = 0

    for i in range(num_frames):
        if i in manual:
            # hand-clicked position wins over both suppression and detections
            filtered.append([{"bbox": manual[i], "confidence": MANUAL_CONF}])
            stats["manual_injected"] += 1
            continue
        if i in suppress_frames:
            stats["manual_suppressed"] += 1
            filtered.append([])
            continue

        # v10: MERGE both sources instead of SAHI-first / fullframe-fallback.
        # Benchmark: fullframe (best.pt) finds every ball SAHI finds and more,
        # so the tracker must see its candidates even when SAHI fires.
        frame_dets = []
        for source, data in (("sahi", sahi_data), ("ff", ff_data)):
            kept = 0
            for det in data.get(i, []):
                bbox = [float(det[0]), float(det[1]), float(det[2]), float(det[3])]
                conf = float(det[4])
                if is_invalid_zone(bbox):
                    stats["edge_filtered"] += 1
                    continue
                if not is_valid_ball_size(bbox):
                    stats["size_filtered"] += 1
                    continue
                frame_dets.append({"bbox": bbox, "confidence": conf})
                kept += 1
            if kept:
                stats["sahi_used" if source == "sahi" else "ff_fallback"] += 1

        frame_dets = merge_duplicates(frame_dets)
        stats["passed"] += len(frame_dets)
        filtered.append(frame_dets)

    return filtered, num_frames, stats


# =========================================================================
# STEP 2: Kalman filter tracking
# =========================================================================
def pick_best_conf(dets, min_conf, require_valid_size=True):
    valid = [d for d in dets if d["confidence"] >= min_conf]
    if require_valid_size:
        valid = [d for d in valid if is_valid_ball_size(d["bbox"])]
    if not valid:
        return None
    valid.sort(key=lambda d: -d["confidence"])
    return valid[0]["bbox"]


def track_with_kalman(all_dets):
    """
    Main tracking loop using Kalman filter with velocity-based gating.

    The key insight: instead of gating around the LAST POSITION,
    we gate around the PREDICTED POSITION (last_pos + velocity).
    This prevents the tracker from jumping to false positives that
    happen to be near where the ball WAS but not where it's GOING.
    """
    num_frames = len(all_dets)
    chain = [None] * num_frames
    kf = None
    confirm_buf = []
    chal_buf = []           # (frame, bbox, conf) of the current challenger chain
    track_conf = 0.5        # running average confidence of accepted detections
    tracking_stats = {"kf_updates": 0, "kf_reacquires": 0, "kf_resets": 0,
                      "kf_switches": 0}

    for i in range(num_frames):
        dets = all_dets[i]

        if kf is not None:
            # ============ ACTIVE TRACKING ============
            pred = kf.predict()
            gate = kf.current_gate

            # v11: best confidence-vs-distance score inside the gate
            best_det = None
            best_score = -float('inf')
            for d in dets:
                if d["confidence"] < MIN_CONF:
                    continue
                if not is_valid_ball_size(d["bbox"]):
                    continue
                c = center(d["bbox"])
                d_to_pred = kf.distance_to(c)
                if d_to_pred <= gate:
                    score = d["confidence"] - DIST_PENALTY * d_to_pred
                    if score > best_score:
                        best_score = score
                        best_det = d

            if best_det is not None:
                # Update Kalman with measurement
                c = center(best_det["bbox"])
                kf.update(c)
                chain[i] = best_det["bbox"]
                tracking_stats["kf_updates"] += 1
                track_conf = 0.8 * track_conf + 0.2 * best_det["confidence"]
                confirm_buf = []  # clear any re-acquisition buffer

            elif kf.frames_without_update >= REACQUIRE_AFTER:
                # Lost for too long — try global re-acquisition
                best = pick_best_conf(dets, REACQUIRE_CONF)
                if best is not None:
                    c = center(best)
                    if (confirm_buf and
                        i == confirm_buf[-1][0] + 1 and
                        dist(c, center(confirm_buf[-1][1])) < GATE_RADIUS):
                        confirm_buf.append((i, best))
                    else:
                        confirm_buf = [(i, best)]

                    if len(confirm_buf) >= CONFIRM_FRAMES:
                        positions = [center(fb) for _, fb in confirm_buf]
                        vx = positions[-1][0] - positions[-2][0]
                        vy = positions[-1][1] - positions[-2][1]
                        kf = BallKalman(positions[-1][0], positions[-1][1],
                                        vx, vy)
                        for fidx, fbbox in confirm_buf:
                            chain[fidx] = fbbox
                        confirm_buf = []
                        tracking_stats["kf_reacquires"] += 1
                else:
                    confirm_buf = []

                if kf is not None and kf.frames_without_update >= GIVE_UP_AFTER:
                    kf = None
                    confirm_buf = []
                    tracking_stats["kf_resets"] += 1

            # v12: CHALLENGER — strong, consistent detections OUTSIDE the gate
            if kf is not None:
                far = [d for d in dets
                       if d["confidence"] >= CHALLENGE_CONF
                       and is_valid_ball_size(d["bbox"])
                       and kf.distance_to(center(d["bbox"])) > gate]
                if far:
                    cont = []
                    if chal_buf:
                        li, lb, _ = chal_buf[-1]
                        cont = [d for d in far
                                if i - li <= CHAL_MAX_SKIP
                                and dist(center(d["bbox"]), center(lb))
                                <= CHAL_STEP * max(1, i - li)]
                    pick = max(cont if cont else far,
                               key=lambda x: x["confidence"])
                    if cont:
                        chal_buf.append((i, pick["bbox"], pick["confidence"]))
                    else:
                        chal_buf = [(i, pick["bbox"], pick["confidence"])]
                elif chal_buf and i - chal_buf[-1][0] > CHAL_MAX_SKIP:
                    chal_buf = []

                if len(chal_buf) >= CHAL_CONFIRM:
                    mean_conf = sum(cf for _, _, cf in chal_buf) / len(chal_buf)
                    if mean_conf > track_conf + CHAL_MARGIN:
                        pos = [center(b) for _, b, _ in chal_buf]
                        df = max(1, chal_buf[-1][0] - chal_buf[-2][0])
                        vx = (pos[-1][0] - pos[-2][0]) / df
                        vy = (pos[-1][1] - pos[-2][1]) / df
                        for f in range(chal_buf[0][0], i + 1):
                            chain[f] = None          # drop the old (wrong) track here
                        for f, b, _ in chal_buf:
                            chain[f] = b
                        kf = BallKalman(pos[-1][0], pos[-1][1], vx, vy)
                        track_conf = mean_conf
                        chal_buf = []
                        confirm_buf = []
                        tracking_stats["kf_switches"] += 1

        else:
            # ============ INITIAL ACQUISITION ============
            best = pick_best_conf(dets, INIT_MIN_CONF)
            if best is not None:
                c = center(best)
                if (confirm_buf and
                    i == confirm_buf[-1][0] + 1 and
                    dist(c, center(confirm_buf[-1][1])) < GATE_RADIUS):
                    confirm_buf.append((i, best))
                else:
                    confirm_buf = [(i, best)]

                if len(confirm_buf) >= CONFIRM_FRAMES:
                    positions = [center(fb) for _, fb in confirm_buf]
                    vx = positions[-1][0] - positions[-2][0]
                    vy = positions[-1][1] - positions[-2][1]
                    kf = BallKalman(positions[-1][0], positions[-1][1],
                                    vx, vy)
                    for fidx, fbbox in confirm_buf:
                        chain[fidx] = fbbox
                    confirm_buf = []
            else:
                confirm_buf = []

    return chain, tracking_stats


# =========================================================================
# STEP 3: Outlier rejection
# =========================================================================
def reject_outliers(chain):
    num_frames = len(chain)
    cleaned = list(chain)
    rejected = 0
    for i in range(num_frames):
        if chain[i] is None:
            continue
        neighbors = []
        for j in range(max(0, i - OUTLIER_WINDOW),
                       min(num_frames, i + OUTLIER_WINDOW + 1)):
            if j != i and chain[j] is not None:
                neighbors.append(center(chain[j]))
        if len(neighbors) < 3:
            continue
        med_x = np.median([n[0] for n in neighbors])
        med_y = np.median([n[1] for n in neighbors])
        c = center(chain[i])
        if dist(c, (med_x, med_y)) > OUTLIER_THRESHOLD:
            cleaned[i] = None
            rejected += 1
    return cleaned, rejected


# =========================================================================
# STEP 4: Interpolation
# =========================================================================
def interpolate_gaps(chain):
    num_frames = len(chain)
    result = list(chain)
    first_valid = next((i for i in range(num_frames) if chain[i] is not None), None)
    last_valid = next((i for i in range(num_frames-1, -1, -1) if chain[i] is not None), None)
    if first_valid is None:
        return result

    i = first_valid
    while i < last_valid:
        if result[i] is not None:
            j = i + 1
            while j <= last_valid and result[j] is None:
                j += 1
            if j > i + 1 and result[j] is not None:
                gap = j - i
                implied_speed = dist(center(result[i]), center(result[j])) / gap
                limit = MAX_INTERP_SPEED if gap <= 5 else MAX_INTERP_SPEED_LONG
                if gap <= MAX_INTERP_GAP and implied_speed <= limit:
                    bbox_s = np.array(result[i])
                    bbox_e = np.array(result[j])
                    for k in range(1, gap):
                        alpha = k / gap
                        result[i+k] = (bbox_s + alpha*(bbox_e - bbox_s)).tolist()
            i = j
        else:
            i += 1
    return result


# =========================================================================
# Output
# =========================================================================
def to_pipeline_format(chain):
    return [{1: {"bbox": bbox}} if bbox is not None else {} for bbox in chain]


def main():
    print("=" * 60)
    print("  Ball Tracker v13 — Kalman + Challenger Re-lock + Manual Gap Clicks")
    print("=" * 60)

    if MANUAL_SUPPRESS:
        print(f"\n  Manual suppress zones:")
        for start, end, hold in MANUAL_SUPPRESS:
            dur = (end - start + 1) / 30
            h = f" hold at {hold}" if hold else " (blank)"
            print(f"    Frames {start}-{end} ({dur:.1f}s){h}")

    # --- Load ---
    print(f"\n[1/4] Loading detections (SAHI + fullframe merged)...")
    all_dets, num_frames, stats = load_detections(SAHI_PKL, FF_PKL)
    raw = sum(1 for d in all_dets if len(d) > 0)
    print(f"  Frames with SAHI detections: {stats['sahi_used']}")
    print(f"  Frames with fullframe detections: {stats['ff_fallback']}  (sources are merged)")
    print(f"  Edge-filtered: {stats['edge_filtered']}")
    print(f"  Size-filtered: {stats['size_filtered']} (too big/small/elongated)")
    print(f"  Manual-suppressed: {stats['manual_suppressed']}")
    print(f"  Hand-clicked positions injected: {stats['manual_injected']}")
    print(f"  Detections passed: {stats['passed']}")
    print(f"  Frames with detections: {raw}/{num_frames} ({100*raw/num_frames:.1f}%)")

    # --- Kalman tracking ---
    print(f"\n[2/4] Kalman filter tracking...")
    print(f"  Gate: {GATE_RADIUS}px (grows +{GATE_GROW}px/lost frame, max {MAX_GATE}px)")
    print(f"  Process noise: {PROCESS_NOISE_STD} px/f^2 | Meas noise: {MEASUREMENT_NOISE} px")
    print(f"  Ball size: {BALL_MIN_SIZE}-{BALL_MAX_SIZE}px | Max aspect: {BALL_MAX_ASPECT}")
    chain, t_stats = track_with_kalman(all_dets)
    chained = sum(1 for b in chain if b is not None)
    print(f"  Tracked: {chained}/{num_frames} ({100*chained/num_frames:.1f}%)")
    print(f"  KF updates: {t_stats['kf_updates']} | "
          f"Re-acquires: {t_stats['kf_reacquires']} | "
          f"Resets: {t_stats['kf_resets']} | "
          f"Challenger switches: {t_stats['kf_switches']}")

    # --- Outlier rejection ---
    print(f"\n[3/4] Outlier rejection...")
    cleaned, rejected = reject_outliers(chain)
    cleaned_count = sum(1 for b in cleaned if b is not None)
    print(f"  After outliers: {cleaned_count}/{num_frames} "
          f"({100*cleaned_count/num_frames:.1f}%)")
    print(f"  Rejected: {rejected}")

    # --- Interpolation ---
    print(f"\n[4/4] Interpolating (max {MAX_INTERP_GAP}f = {MAX_INTERP_GAP/30:.1f}s)...")
    interpolated = interpolate_gaps(cleaned)
    filled = sum(1 for b in interpolated if b is not None)
    blank = num_frames - filled
    print(f"  Coverage: {filled}/{num_frames} ({100*filled/num_frames:.1f}%)")
    print(f"  Blank: {blank} ({100*blank/num_frames:.1f}%)")

    # --- Save ---
    track = to_pipeline_format(interpolated)
    os.makedirs(os.path.dirname(OUT_PKL), exist_ok=True)
    with open(OUT_PKL, "wb") as f:
        pickle.dump(track, f)
    print(f"\n  Saved -> {OUT_PKL}")

    # --- Gap analysis ---
    if cleaned_count > 0:
        gaps = []
        in_gap = False
        gap_len = 0
        for b in cleaned:
            if b is None:
                gap_len += 1
                in_gap = True
            else:
                if in_gap:
                    gaps.append(gap_len)
                    gap_len = 0
                    in_gap = False
        if in_gap:
            gaps.append(gap_len)
        if gaps:
            short = [g for g in gaps if g <= MAX_INTERP_GAP]
            long_ = [g for g in gaps if g > MAX_INTERP_GAP]
            print(f"\n  Gap stats:")
            print(f"    Total gaps: {len(gaps)}")
            if short:
                print(f"    Short (interpolated): {len(short)}, "
                      f"avg {np.mean(short):.1f}f")
            if long_:
                print(f"    Long (blank): {len(long_)}, "
                      f"avg {np.mean(long_):.1f}f")
            print(f"    Max gap: {max(gaps)}f ({max(gaps)/30:.1f}s)")

    print(f"\n{'='*60}")
    print(f"  DONE — v13 track saved")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()