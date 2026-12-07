"""
pitch/render_combined.py
ONE 1920x1080 video that combines, for every frame:
    LEFT   : the broadcast video with coloured boxes (red EST / white JSK / yellow ref)
             and the ball marker  (NO id numbers - ids still swap sometimes)
    TOP-R  : the 2D radar (dots, ball, team hulls + centroid diamonds, camera footprint)
    STRIP  : team width x depth in metres (visible players)
    BOTTOM : one LIVE heatmap per team, filling up as the clip plays

Reuses everything from render_radar105.py - this script adds no new tracking logic.

    python pitch\\render_combined.py --relinked --hold
Output: output_videos\\final_video.mp4
"""
import os
import sys
from collections import Counter

import cv2
import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import render_radar105 as rr
import pitch105 as p5

RELINKED = "--relinked" in sys.argv
HOLD = "--hold" in sys.argv
_args = [a for a in sys.argv[1:] if not a.startswith("--")]
ROOT = _args[0] if _args else r"D:\Computer Vision\2DESTvsJSK"
S = lambda name: os.path.join(ROOT, "stubs", name)
VIDEO = os.path.join(ROOT, "input_videos", "video.mp4")
_sfx = "_relinked" if RELINKED else ""
OUT = os.path.join(ROOT, "output_videos", "final_video.mp4")

# make render_radar105 honour the same flags (it reads sys.argv at import for HOLD etc.)
rr.HOLD = HOLD

TEAM_NAME = {1: "EST", 2: "JSK"}
HEAT_RES = 2            # heatmap grid cells per metre
HEAT_EVERY = 8         # rebuild the coloured heatmap image every N frames (speed)
HEAT_SIGMA_M = 2.5
CW, CH = 1920, 1080


# -------------------------------------------------------- compositing helper
def paste(dst, img, x, y, w, h):
    r = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    dst[y:y + h, x:x + w] = r


def heat_image(acc, title, gw, gh):
    """Colour one team's accumulated density on a fresh pitch (native radar size)."""
    k = int(np.ceil(HEAT_SIGMA_M * HEAT_RES * 3)) | 1
    a = cv2.GaussianBlur(acc, (k, k), HEAT_SIGMA_M * HEAT_RES)
    a = a / max(a.max(), 1e-6)
    heat = cv2.applyColorMap((a * 255).astype(np.uint8), cv2.COLORMAP_JET)
    pw, ph = int(p5.L * rr.SCALE), int(p5.W * rr.SCALE)
    heat = cv2.resize(heat, (pw, ph), interpolation=cv2.INTER_CUBIC)
    base = p5.draw_pitch(rr.SCALE, rr.MARGIN)
    roi = base[rr.MARGIN:rr.MARGIN + ph, rr.MARGIN:rr.MARGIN + pw]
    mask = cv2.resize((a > 0.08).astype(np.float32), (pw, ph))[..., None] * 0.55
    roi[:] = (roi * (1 - mask) + heat * mask).astype(np.uint8)
    cv2.putText(base, title, (rr.MARGIN, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return base


def main():
    print("combining ->", "relinked ids" if RELINKED else "original ids", "| hold:", HOLD)
    tracks = rr.load(S("tracks%s.pkl" % _sfx))
    pf_fixed = S("team_perframe_relinked.pkl") if RELINKED else S("team_perframe_fixed.pkl")
    teams = rr.load(pf_fixed if os.path.exists(pf_fixed) else S("team_perframe.pkl"))
    Hs = rr.load(S("homographies_nbjw.pkl"))["H"]
    ball = rr.load(S("ball_track.pkl")) if os.path.exists(S("ball_track.pkl")) else []
    n = min(len(tracks), len(Hs))

    track_len = Counter(int(d[6]) for fr in tracks for d in fr if int(d[5]) in rr.PLAYER_CLASSES)
    ref_conf = rr.load(S("ref_conf%s.pkl" % _sfx)) if os.path.exists(S("ref_conf%s.pkl" % _sfx)) else None
    players, pos_m, team_pos = rr.build_player_tracks(tracks, teams, Hs, track_len, ref_conf)
    raw_b = rr.raw_ball_metres(ball, Hs)
    fixed_b, flights = rr.fix_airborne(raw_b, pos_m)
    ball_px = rr.smooth_ball(fixed_b)
    air = set()
    for a, b in flights:
        air.update(range(a + 1, b))
    print("airborne flights corrected: %d (%d frames)" % (len(flights), sum(b - a - 1 for a, b in flights)))

    # per-frame team label for drawing boxes on the broadcast video
    maj = {}
    for tid, per in teams.items():
        c = Counter(per.values())
        if c:
            maj[int(tid)] = c.most_common(1)[0][0]

    base_radar = p5.draw_pitch(rr.SCALE, rr.MARGIN)
    rh, rw = base_radar.shape[:2]

    cap = cv2.VideoCapture(VIDEO)
    ok = cap.isOpened()
    vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if vw <= 0 or vh <= 0:
        vw, vh = 1916, 1080
    foot = rr.Footprint(vw, vh)
    shade = np.array((90, 150, 90), np.uint8)

    # ---- layout (1920x1080) ----
    PAD = 10
    vid_h = 590
    vid_w = min(int(vid_h * vw / vh), 1070)
    vx, vy = PAD, PAD
    rx = vx + vid_w + PAD
    rw_box = CW - PAD - rx
    rscale = min(rw_box / rw, vid_h / rh)
    r_w, r_h = int(rw * rscale), int(rh * rscale)
    ry = PAD
    strip_y = ry + r_h + 6
    by = max(vy + vid_h, strip_y + 46) + PAD          # bottom row top
    bh = CH - by - PAD
    heat_h = bh
    heat_w = int(rw * (heat_h / rh))
    hx1, hx2 = PAD, PAD + heat_w + 15

    # ---- live heatmap accumulators ----
    gw, gh = int(p5.L * HEAT_RES), int(p5.W * HEAT_RES)
    acc = {1: np.zeros((gh, gw), np.float32), 2: np.zeros((gh, gw), np.float32)}
    heat_cache = {1: heat_image(acc[1], "EST - where its players were", gw, gh),
                  2: heat_image(acc[2], "JSK - where its players were", gw, gh)}

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    writer = cv2.VideoWriter(OUT, cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (CW, CH))

    for i in range(n):
        canvas = np.full((CH, CW, 3), 18, np.uint8)

        # ---------- LEFT: broadcast video with coloured boxes + ball ----------
        ret, frame = (cap.read() if ok else (False, None))
        if not ret:
            frame = np.full((vh, vw, 3), 40, np.uint8)
        for d in tracks[i]:
            x1, y1, x2, y2, _, cls, tid = d[:7]
            lab = teams.get(int(tid), {}).get(i) or maj.get(int(tid))
            if int(cls) == 3 or lab == "ref":
                col = rr.TEAM_COLOR["ref"]
            elif lab in (1, 2):
                col = rr.TEAM_COLOR[lab]
            else:
                continue
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), col, 2)
        for b in ([ball[i]] if i < len(ball) and ball[i] else []):
            e = b.get(1) or next(iter(b.values()), None)
            bb = e and (e.get("bbox") or (e.get("bboxes") or [None])[0])
            if bb:
                cx, cy = int((bb[0] + bb[2]) / 2), int((bb[1] + bb[3]) / 2)
                rad = max(10, int(0.6 * max(bb[2] - bb[0], bb[3] - bb[1])) + 6)
                cv2.circle(frame, (cx, cy), rad, rr.BALL_COLOR, 2)   # hollow ring, real ball stays visible
        paste(canvas, frame, vx, vy, vid_w, vid_h)

        # ---------- TOP-RIGHT: radar ----------
        radar = base_radar.copy()
        m = foot.mask(Hs[i], (rh, rw)).astype(bool)
        radar[m] = (0.72 * radar[m] + 0.28 * shade).astype(np.uint8)
        shape = rr.team_shape(radar, team_pos.get(i, []))
        for x, y, col in players.get(i, []):
            cv2.circle(radar, (x, y), 7, col, -1)
            cv2.circle(radar, (x, y), 7, (0, 0, 0), 1)
        if i in ball_px:
            if i in air:
                cv2.circle(radar, ball_px[i], 10, (255, 255, 255), 1)
            cv2.circle(radar, ball_px[i], 6, rr.BALL_COLOR, -1)
            cv2.circle(radar, ball_px[i], 6, (0, 0, 0), 1)
        paste(canvas, radar, rx, ry, r_w, r_h)

        # ---------- STRIP: width x depth ----------
        cv2.rectangle(canvas, (rx, strip_y), (rx + r_w, strip_y + 42), (30, 30, 30), -1)
        for k, t in enumerate((1, 2)):
            tx = rx + 14 + k * (r_w // 2)
            cv2.circle(canvas, (tx, strip_y + 21), 6, rr.TEAM_COLOR[t], -1)
            if t in shape:
                txt = "%s  %.0f x %.0f m" % (TEAM_NAME[t], shape[t][0], shape[t][1])
            else:
                txt = "%s  -" % TEAM_NAME[t]
            cv2.putText(canvas, txt, (tx + 14, strip_y + 27), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

        # ---------- BOTTOM: live heatmaps ----------
        for mpt, lab in team_pos.get(i, []):
            if lab in (1, 2):
                gx, gy = int(mpt[0] * HEAT_RES), int(mpt[1] * HEAT_RES)
                if 0 <= gx < gw and 0 <= gy < gh:
                    acc[lab][gy, gx] += 1.0
        if i % HEAT_EVERY == 0:
            heat_cache[1] = heat_image(acc[1], "EST - where its players were (so far)", gw, gh)
            heat_cache[2] = heat_image(acc[2], "JSK - where its players were (so far)", gw, gh)
        paste(canvas, heat_cache[1], hx1, by, heat_w, heat_h)
        paste(canvas, heat_cache[2], hx2, by, heat_w, heat_h)

        # header in the free bottom-right space
        hdr_x = hx2 + heat_w + 20
        if hdr_x < CW - 120:
            cv2.putText(canvas, "EST vs JSK", (hdr_x, by + 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(canvas, "frame %d / %d" % (i, n), (hdr_x, by + 78), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1, cv2.LINE_AA)
            cv2.putText(canvas, "%02d:%02d" % (i // 30 // 60, (i // 30) % 60), (hdr_x, by + 120), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (120, 220, 120), 2, cv2.LINE_AA)
            for k, (t, c) in enumerate([("EST", rr.TEAM_COLOR[1]), ("JSK", rr.TEAM_COLOR[2]), ("Ref", rr.TEAM_COLOR["ref"]), ("Ball", rr.BALL_COLOR)]):
                yy = by + 170 + 30 * k
                cv2.circle(canvas, (hdr_x + 8, yy), 7, c, -1)
                cv2.circle(canvas, (hdr_x + 8, yy), 7, (0, 0, 0), 1)
                cv2.putText(canvas, t, (hdr_x + 24, yy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 1, cv2.LINE_AA)

        writer.write(canvas)
        if (i + 1) % 300 == 0:
            print("  %d/%d" % (i + 1, n))

    cap.release()
    writer.release()
    print("Saved ->", OUT)


if __name__ == "__main__":
    main()