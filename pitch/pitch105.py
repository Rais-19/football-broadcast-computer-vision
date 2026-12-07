"""
pitch/pitch105.py
Standard 105 x 68 m pitch, CORNER origin:
    x : 0 (left goal line) -> 105 (right goal line)
    y : 0 (far touchline)  -> 68  (near touchline = bottom of the radar)
Matches the world used by the NBJW calibration after our conversion.
"""
import cv2
import numpy as np

L, W = 105.0, 68.0
CIRCLE_R = 9.15
PEN_X, PEN_Y0, PEN_Y1 = 16.5, 13.84, 54.16
GOAL_X, GOAL_Y0, GOAL_Y1 = 5.5, 24.84, 43.16
SPOT_X = 11.0


def _arc(cx, cy, r, a0, a1, n=60):
    t = np.deg2rad(np.linspace(a0, a1, n))
    return np.stack([cx + r * np.cos(t), cy + r * np.sin(t)], 1)


def polylines():
    """All pitch markings as a list of (N,2) arrays in metres."""
    a = np.degrees(np.arccos((PEN_X - SPOT_X) / CIRCLE_R))        # ~53.1 deg
    return [
        np.array([[0, 0], [L, 0], [L, W], [0, W], [0, 0]], float),                       # outline
        np.array([[L / 2, 0], [L / 2, W]], float),                                       # halfway
        np.array([[0, PEN_Y0], [PEN_X, PEN_Y0], [PEN_X, PEN_Y1], [0, PEN_Y1]], float),   # penalty areas
        np.array([[L, PEN_Y0], [L - PEN_X, PEN_Y0], [L - PEN_X, PEN_Y1], [L, PEN_Y1]], float),
        np.array([[0, GOAL_Y0], [GOAL_X, GOAL_Y0], [GOAL_X, GOAL_Y1], [0, GOAL_Y1]], float),   # goal areas
        np.array([[L, GOAL_Y0], [L - GOAL_X, GOAL_Y0], [L - GOAL_X, GOAL_Y1], [L, GOAL_Y1]], float),
        _arc(L / 2, W / 2, CIRCLE_R, 0, 360, 120),                                       # centre circle
        _arc(SPOT_X, W / 2, CIRCLE_R, -a, a),                                            # penalty arcs
        _arc(L - SPOT_X, W / 2, CIRCLE_R, 180 - a, 180 + a),
    ]


def to_px(m, scale=9, margin=40):
    return (int(m[0] * scale) + margin, int(m[1] * scale) + margin)


def draw_pitch(scale=9, margin=40, bg=(34, 110, 34), line=(235, 235, 235)):
    h, w = int(W * scale) + 2 * margin, int(L * scale) + 2 * margin
    img = np.full((h, w, 3), bg, np.uint8)
    for pl in polylines():
        pts = np.array([to_px(p, scale, margin) for p in pl], np.int32)
        cv2.polylines(img, [pts], False, line, 2, cv2.LINE_AA)
    for sx, sy in ((SPOT_X, W / 2), (L - SPOT_X, W / 2), (L / 2, W / 2)):
        cv2.circle(img, to_px((sx, sy), scale, margin), 3, line, -1)
    return img