"""
pitch/render_radar105.py   (radar v4 - NBJW homographies, 105 x 68 m pitch)

What changed vs render_2d.py v3
  * uses stubs\\homographies_nbjw.pkl  (stable, no matrix-averaging any more)
  * standard 105 x 68 m pitch (pitch105.py)
  * the shaded "camera footprint" is now EXACTLY the part of the pitch the broadcast
    camera sees (pitch area projected into the image) -> stands / outside never shaded
  * players / ball outside the pitch (+ small margin) are dropped -> no ghosts in the stands
  * output goes to output_videos\\radar_105.mp4 (the old radar_2d.mp4 is kept)

Run from the project root:
    python pitch\\render_radar105.py
"""
import os
import pickle
import sys
from collections import Counter, defaultdict

import cv2
import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import pitch105 as p5

_args = [a for a in sys.argv[1:] if not a.startswith("--")]
HOLD = "--hold" in sys.argv                # keep a dying player dot alive for HOLD_FRAMES (drifting with its last velocity)
HOLD_FRAMES = 15
ANALYTICS = "--analytics" in sys.argv      # team shape overlay + team heatmaps
RELINKED = "--relinked" in sys.argv          # use the id-repaired tracks from relink_tracks.py
ROOT = _args[0] if _args else r"D:\Computer Vision\2DESTvsJSK"
VIDEO = os.path.join(ROOT, "input_videos", "video.mp4")
_sfx = "_relinked" if RELINKED else ""
_out_sfx = _sfx + ("_analytics" if ANALYTICS else "")
TRACKS = os.path.join(ROOT, "stubs", "tracks%s.pkl" % _sfx)
PERFRAME = os.path.join(ROOT, "stubs", "team_perframe.pkl")
PERFRAME_FIXED = os.path.join(ROOT, "stubs", ("team_perframe_relinked.pkl" if RELINKED else "team_perframe_fixed.pkl"))
REF_CONF = os.path.join(ROOT, "stubs", "ref_conf%s.pkl" % _sfx)           # referee confidence per frame
BALL = os.path.join(ROOT, "stubs", "ball_track.pkl")
HOMOG = os.path.join(ROOT, "stubs", "homographies_nbjw.pkl")
OUT = os.path.join(ROOT, "output_videos", "radar_105%s.mp4" % _out_sfx)

PLAYER_CLASSES = (1, 2)
MIN_TRACK_FRAMES = 10
SCALE, MARGIN = 9, 40
PAD_PLAYER_M = 2.0      # players further than this outside the lines are dropped
PAD_BALL_M = 3.0
POS_EMA = 0.35          # player smoothing (lower = smoother)
MAX_FILL_GAP = 25       # player gap-fill limit (frames, ~0.8 s) - same as before
MAX_BALL_GAP = 10       # ball EMA reset after this many missing frames
FOOT_STEP = 3           # footprint mask resolution (radar px per sample)

# referee continuity (exactly one referee per frame, never disappears and respawns)
REF_MAX_GAP = 150       # referee: bridge gaps up to 5 s (there is always exactly one on the pitch)
REF_HOLD = 60           # referee: hold the last/first position this long at the ends

# airborne-ball correction
ANCHOR_DIST_M = 2.0     # ball this close to a player's feet = on the ground (trusted)
ANCHOR_MIN_RUN = 3      # ... for at least this many consecutive detections
MAX_FLIGHT = 90         # longest flight we try to fix (frames, 3 s)
FLIGHT_DEV_M = 4.0      # raw path bulges this far from a straight line = it was in the air

MIN_SHAPE_PLAYERS = 4   # draw a team shape only when at least this many of its players are visible
HEAT_SIGMA_M = 2.5

TEAM_COLOR = {1: (0, 0, 255), 2: (255, 255, 255), "ref": (0, 255, 255)}
BALL_COLOR = (0, 200, 255)


def load(p):
    with open(p, "rb") as f:
        return pickle.load(f)


def warp(H, pts):
    pts = np.asarray(pts, np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, np.asarray(H, np.float64)).reshape(-1, 2)


def in_pitch(m, pad):
    return -pad <= m[0] <= p5.L + pad and -pad <= m[1] <= p5.W + pad


def to_px(m):
    return p5.to_px(m, SCALE, MARGIN)


# ---------------------------------------------------------------- players
def interp_fill(fr, max_gap):
    """fr {frame: xy}; linear-interpolate gaps <= max_gap frames."""
    out = dict(fr)
    fs = sorted(fr)
    for a, b in zip(fs, fs[1:]):
        if 1 < b - a <= max_gap:
            pa, pb = np.array(fr[a]), np.array(fr[b])
            for k in range(1, b - a):
                out[a + k] = tuple(pa + (k / float(b - a)) * (pb - pa))
    return out


def ema_seq(dense):
    out, prev = {}, None
    for f in sorted(dense):
        cur = np.array(dense[f])
        prev = cur if prev is None else POS_EMA * cur + (1 - POS_EMA) * prev
        out[f] = (float(prev[0]), float(prev[1]))
    return out


def build_ref(ref_pool, n):
    """ONE referee: per frame the most confident candidate (ties -> nearest to the previous position),
    then gaps are bridged so the referee never disappears and respawns."""
    seq, prev = {}, None
    for f in sorted(ref_pool):
        c = ref_pool[f]
        best = max(x[0] for x in c)
        cands = [x for x in c if x[0] >= best - 0.15]
        if prev is not None:
            cands.sort(key=lambda x: np.hypot(x[1][0] - prev[0], x[1][1] - prev[1]))
        else:
            cands.sort(key=lambda x: -x[0])
        seq[f] = cands[0][1]
        prev = seq[f]
    if not seq:
        return {}
    dense = interp_fill(seq, REF_MAX_GAP)
    fs = sorted(seq)
    for f in range(max(0, fs[0] - REF_HOLD), fs[0]):
        dense[f] = seq[fs[0]]
    for f in range(fs[-1] + 1, min(n, fs[-1] + REF_HOLD + 1)):
        dense[f] = seq[fs[-1]]
    return ema_seq(dense)


def build_player_tracks(tracks, teams, Hs, track_len, ref_conf=None):
    """
    PLAYERS: exactly as before - one dot per tracker id (ids shorter than MIN_TRACK_FRAMES ignored),
    gaps inside one id bridged up to MAX_FILL_GAP, EMA smoothing, no joining of different ids.
    REFEREE: handled separately (build_ref): exactly one dot per frame, never disappears/respawns.
    """
    n = len(tracks)
    ref_conf = ref_conf or {}
    maj_all = {}
    for tid, per in teams.items():
        c = Counter(per.values())
        if c:
            maj_all[int(tid)] = c.most_common(1)[0][0]

    raw, labs = defaultdict(dict), defaultdict(dict)
    ref_pool = defaultdict(list)
    for i, dets in enumerate(tracks):
        H = Hs[i]
        for d in dets:
            x1, y1, x2, y2, _, cls, tid = d[:7]
            tid = int(tid)
            if int(cls) not in PLAYER_CLASSES:
                continue
            lab_f = teams.get(tid, {}).get(i)
            lab = lab_f if lab_f is not None else maj_all.get(tid)
            m = warp(H, [((x1 + x2) / 2.0, float(y2))])[0]
            if not in_pitch(m, PAD_PLAYER_M):
                continue
            p = (float(m[0]), float(m[1]))
            if lab == "ref":
                c = ref_conf.get(tid, {}).get(i)
                if c is None:
                    if track_len.get(tid, 0) < MIN_TRACK_FRAMES:
                        continue
                    c = 0.0
                ref_pool[i].append((c, p))
            elif lab in (1, 2):
                if track_len.get(tid, 0) < MIN_TRACK_FRAMES:
                    continue
                raw[tid][i] = p
                if lab_f in (1, 2):
                    labs[tid][i] = lab_f

    per_frame, pos_m, team_pos = defaultdict(list), defaultdict(list), defaultdict(list)
    for tid, fr_pos in raw.items():
        c = Counter(labs[tid].values())
        maj = c.most_common(1)[0][0] if c else maj_all.get(tid)
        sm = ema_seq(interp_fill(fr_pos, MAX_FILL_GAP))
        if HOLD and len(sm) >= 6:
            fs_ = sorted(sm)
            last = fs_[-1]
            v = (np.asarray(sm[last], float) - np.asarray(sm[fs_[-6]], float)) / max(1, last - fs_[-6])
            p_ = np.asarray(sm[last], float)
            for k in range(1, HOLD_FRAMES + 1):
                if last + k >= n or (last + k) in sm:
                    break
                v = v * 0.9
                p_ = p_ + v
                sm[last + k] = (float(p_[0]), float(p_[1]))
        for f, m in sm.items():
            lab = labs[tid].get(f, maj)
            if lab in (1, 2):
                px = to_px(m)
                per_frame[f].append((px[0], px[1], TEAM_COLOR[lab]))
                pos_m[f].append(m)
                team_pos[f].append((m, lab))

    ref = build_ref(ref_pool, n)
    for f, m in ref.items():
        px = to_px(m)
        per_frame[f].append((px[0], px[1], TEAM_COLOR["ref"]))
        pos_m[f].append(m)
    print("players: %d ids drawn (no stitching) | referee drawn in %d/%d frames" % (len(raw), len(ref), n))
    return per_frame, pos_m, team_pos


# ------------------------------------------------------------------- ball
def raw_ball_metres(ball, Hs):
    raw = {}
    for i, b in enumerate(ball):
        if not b:
            continue
        entry = b.get(1) or next(iter(b.values()), None)
        if entry is None:
            continue
        bbox = entry.get("bbox") or entry.get("bboxes", [None])[0]
        if bbox is None:
            continue
        x1, y1, x2, y2 = bbox[:4]
        m = warp(Hs[i], [((x1 + x2) / 2.0, (y1 + y2) / 2.0)])[0]
        if in_pitch(m, PAD_BALL_M):
            raw[i] = np.array([float(m[0]), float(m[1])])
    return raw


def fix_airborne(raw, pos_m):
    """
    A ball in the air is projected with the GROUND homography, so it lands further away
    from the camera than the point under it. At the two ends of a flight (kick, reception)
    the ball is at foot level, so the projection is right there. The point UNDER a flying
    ball moves in an almost straight line at almost constant speed, so between two trusted
    ground contacts we replace the bulging projected path with that straight line.
    Returns (fixed_positions {frame: xy}, list of (start, end) flight segments).
    """
    frames = sorted(raw)
    near = {}
    for f in frames:
        P = pos_m.get(f)
        near[f] = bool(P) and min(np.hypot(p[0] - raw[f][0], p[1] - raw[f][1]) for p in P) <= ANCHOR_DIST_M
    # trusted runs: >= ANCHOR_MIN_RUN consecutive detections all near a player
    runs, cur = [], []
    for f in frames:
        if near[f] and (not cur or f - cur[-1] <= 3):
            cur.append(f)
        else:
            if len(cur) >= ANCHOR_MIN_RUN:
                runs.append((cur[0], cur[-1]))
            cur = [f] if near[f] else []
    if len(cur) >= ANCHOR_MIN_RUN:
        runs.append((cur[0], cur[-1]))

    fixed = dict(raw)
    segs = []
    for (_, a), (b, _) in zip(runs, runs[1:]):          # leave run A's end -> enter run B's start
        if not (1 < b - a <= MAX_FLIGHT):
            continue
        inside = [f for f in frames if a < f < b]
        if not inside:
            continue
        pa, pb = raw[a], raw[b]
        lin = {f: pa + (f - a) / float(b - a) * (pb - pa) for f in range(a + 1, b)}
        dev = max(np.linalg.norm(raw[f] - lin[f]) for f in inside)
        if dev > FLIGHT_DEV_M:
            for f, p in lin.items():
                fixed[f] = p                             # also fills missed detections in flight
            segs.append((a, b))
    return fixed, segs


def smooth_ball(fixed):
    out, prev, last = {}, None, -999
    for f in sorted(fixed):
        cur = np.array(fixed[f])
        prev = cur if (f - last > MAX_BALL_GAP) else 0.5 * cur + 0.5 * prev
        out[f] = to_px(prev)
        last = f
    return out



# ---------------------------------------------------------------- analytics
def hull_px(pts_m):
    px = np.array([to_px(m) for m in pts_m], np.int32).reshape(-1, 1, 2)
    return cv2.convexHull(px)


def team_shape(frame, team_pos_f, alpha=0.16):
    """Convex hull + centroid per team; returns {team: (width_m, depth_m)}."""
    info = {}
    ov = frame.copy()
    for t in (1, 2):
        P = np.array([m for m, lab in team_pos_f if lab == t], float)
        if len(P) < MIN_SHAPE_PLAYERS:
            continue
        cv2.fillPoly(ov, [hull_px(P)], TEAM_COLOR[t])
        info[t] = (float(P[:, 1].max() - P[:, 1].min()), float(P[:, 0].max() - P[:, 0].min()), P.mean(axis=0))
    frame[:] = cv2.addWeighted(ov, alpha, frame, 1 - alpha, 0)
    for t, (wd, dp, c) in info.items():
        cx, cy = to_px(c)
        cv2.drawMarker(frame, (cx, cy), TEAM_COLOR[t], cv2.MARKER_DIAMOND, 16, 2)
        cv2.drawMarker(frame, (cx, cy), (0, 0, 0), cv2.MARKER_DIAMOND, 16, 1)
    return {t: (v[0], v[1]) for t, v in info.items()}


def draw_hud(frame, shape):
    names = {1: "EST (red)", 2: "JSK (white)"}
    cv2.rectangle(frame, (8, 6), (300, 62), (30, 30, 30), -1)
    cv2.rectangle(frame, (8, 6), (300, 62), (200, 200, 200), 1)
    for k, t in enumerate((1, 2)):
        cv2.circle(frame, (20, 22 + 20 * k), 6, TEAM_COLOR[t], -1)
        if t in shape:
            wd, dp = shape[t]
            txt = "%s  width %.0f m  depth %.0f m" % (names[t], wd, dp)
        else:
            txt = "%s  -" % names[t]
        cv2.putText(frame, txt, (34, 27 + 20 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)


def save_heatmaps(team_pos, n, path):
    """Where each team's players were (all frames, no ids needed). Density of visible dots."""
    from math import ceil
    res = 2                                           # px per metre of the density grid
    gw, gh = int(p5.L * res), int(p5.W * res)
    out = []
    for t in (1, 2):
        acc = np.zeros((gh, gw), np.float32)
        for f in range(n):
            for m, lab in team_pos.get(f, []):
                if lab == t:
                    x, y = int(m[0] * res), int(m[1] * res)
                    if 0 <= x < gw and 0 <= y < gh:
                        acc[y, x] += 1.0
        k = int(ceil(HEAT_SIGMA_M * res * 3)) | 1
        acc = cv2.GaussianBlur(acc, (k, k), HEAT_SIGMA_M * res)
        acc = acc / max(acc.max(), 1e-6)
        heat = cv2.applyColorMap((acc * 255).astype(np.uint8), cv2.COLORMAP_JET)
        heat = cv2.resize(heat, (int(p5.L * SCALE), int(p5.W * SCALE)), interpolation=cv2.INTER_CUBIC)
        base = p5.draw_pitch(SCALE, MARGIN)
        roi = base[MARGIN:MARGIN + heat.shape[0], MARGIN:MARGIN + heat.shape[1]]
        mask = (acc > 0.08).astype(np.float32)
        mask = cv2.resize(mask, (heat.shape[1], heat.shape[0]))[..., None] * 0.55
        roi[:] = (roi * (1 - mask) + heat * mask).astype(np.uint8)
        cv2.putText(base, "%s - where its players were" % ("EST (red)" if t == 1 else "JSK (white)"), (MARGIN, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        out.append(base)
    cv2.imwrite(path, np.vstack(out))


# -------------------------------------------------------------- footprint
class Footprint:
    """Mask of the radar = pitch area the broadcast camera actually sees."""

    def __init__(self, vw, vh):
        self.vw, self.vh = vw, vh
        xs = np.arange(MARGIN, MARGIN + int(p5.L * SCALE) + 1, FOOT_STEP)
        ys = np.arange(MARGIN, MARGIN + int(p5.W * SCALE) + 1, FOOT_STEP)
        gx, gy = np.meshgrid(xs, ys)
        self.shape = gx.shape
        self.px = (gx.ravel(), gy.ravel())
        m = np.stack([(gx.ravel() - MARGIN) / SCALE, (gy.ravel() - MARGIN) / SCALE,
                      np.ones(gx.size)])
        self.metres = m                                  # 3 x N

    def mask(self, G, full_hw):
        Hinv = np.linalg.inv(np.asarray(G, np.float64))
        P = Hinv @ self.metres
        c = Hinv @ np.array([[self.vw / 2.0], [self.vh / 2.0], [1.0]])   # sign of an in-view point
        # a pitch point is in front of the camera if its w has the sign of the view centre's w
        # (view centre -> pitch -> image is, by construction, in front)
        Gc = np.asarray(G, np.float64) @ np.array([self.vw / 2.0, self.vh / 2.0, 1.0])
        cm = Gc[:2] / Gc[2]
        wref = np.sign((Hinv @ np.array([cm[0], cm[1], 1.0]))[2])
        w = P[2]
        ok = np.sign(w) == wref
        u = P[0] / np.where(np.abs(w) < 1e-9, 1e-9, w)
        v = P[1] / np.where(np.abs(w) < 1e-9, 1e-9, w)
        ok &= (u >= 0) & (u < self.vw) & (v >= 0) & (v < self.vh)
        small = ok.reshape(self.shape).astype(np.uint8)
        # place on the full radar canvas
        full = np.zeros(full_hw, np.uint8)
        x0, y0 = MARGIN, MARGIN
        big = cv2.resize(small, (small.shape[1] * FOOT_STEP, small.shape[0] * FOOT_STEP),
                         interpolation=cv2.INTER_NEAREST)
        hh = min(big.shape[0], full_hw[0] - y0)
        ww = min(big.shape[1], full_hw[1] - x0)
        full[y0:y0 + hh, x0:x0 + ww] = big[:hh, :ww]
        return cv2.medianBlur(full, 5)


def main():
    print("analytics (team shape + heatmaps):", "ON" if ANALYTICS else "OFF - add --analytics")
    print("tracks:", os.path.basename(TRACKS), "(ids repaired)" if RELINKED else "(original ids)")
    tracks = load(TRACKS)
    teams = load(PERFRAME_FIXED if os.path.exists(PERFRAME_FIXED) else PERFRAME)
    print("team labels:", "FIXED" if os.path.exists(PERFRAME_FIXED) else "original")
    ball = load(BALL)
    Hs = load(HOMOG)["H"]
    n = min(len(tracks), len(Hs))

    track_len = Counter(int(d[6]) for fr in tracks for d in fr if int(d[5]) in PLAYER_CLASSES)
    ref_conf = load(REF_CONF) if os.path.exists(REF_CONF) else None
    print("referee confidence:", "used" if ref_conf else "missing (run fix_ref_labels.py)")
    players, pos_m, team_pos = build_player_tracks(tracks, teams, Hs, track_len, ref_conf)
    raw_b = raw_ball_metres(ball, Hs)
    fixed_b, flights = fix_airborne(raw_b, pos_m)
    ball_px = smooth_ball(fixed_b)
    air_frames = set()
    for a, b in flights:
        air_frames.update(range(a + 1, b))
    if ANALYTICS:
        save_heatmaps(team_pos, n, os.path.join(ROOT, "output_videos", "team_heatmaps.png"))
        print("heatmaps -> output_videos\\team_heatmaps.png")
    print("airborne flights corrected: %d (%d frames)" % (len(flights), sum(b - a - 1 for a, b in flights)))

    base = p5.draw_pitch(SCALE, MARGIN)
    h, w = base.shape[:2]
    cap = cv2.VideoCapture(VIDEO)
    vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    foot = Footprint(vw, vh)
    shade = np.array((90, 150, 90), np.uint8)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    writer = cv2.VideoWriter(OUT, cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (w, h))
    for i in range(n):
        frame = base.copy()
        m = foot.mask(Hs[i], (h, w)).astype(bool)
        frame[m] = (0.72 * frame[m] + 0.28 * shade).astype(np.uint8)
        for x, y, col in players.get(i, []):
            cv2.circle(frame, (x, y), 7, col, -1)
            cv2.circle(frame, (x, y), 7, (0, 0, 0), 1)
        if ANALYTICS:
            shape = team_shape(frame, team_pos.get(i, []))
        if i in ball_px:
            if i in air_frames:                                   # in flight: ring = 'this is the point under the ball'
                cv2.circle(frame, ball_px[i], 10, (255, 255, 255), 1)
            cv2.circle(frame, ball_px[i], 6, BALL_COLOR, -1)
            cv2.circle(frame, ball_px[i], 6, (0, 0, 0), 1)
        if ANALYTICS:
            draw_hud(frame, shape)
        writer.write(frame)
        if (i + 1) % 300 == 0:
            print("  %d/%d" % (i + 1, n))
    writer.release()
    print("Saved ->", OUT)


if __name__ == "__main__":
    main()