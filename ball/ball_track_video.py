"""
Ball Track Visualizer
File: D:\Computer Vision\2DESTvsJSK\ball\ball_track_video.py

Draws the ball track on the video to visually verify quality.
Green triangle = real detection, Yellow triangle = interpolated.
Also draws a short trailing tail showing recent trajectory.
"""

import pickle
import cv2
import numpy as np
import os

ROOT      = r"D:\Computer Vision\2DESTvsJSK"
VIDEO     = os.path.join(ROOT, "input_videos", "video.mp4")
TRACK_PKL = os.path.join(ROOT, "stubs", "ball_track.pkl")
SAHI_PKL  = os.path.join(ROOT, "stubs", "ball_sahi.pkl")
OUT_VIDEO = os.path.join(ROOT, "output_videos", "ball_track.avi")

TAIL_LENGTH = 15  # frames of trajectory tail


def center(bbox):
    return (int((bbox[0] + bbox[2]) / 2), int((bbox[1] + bbox[3]) / 2))


def draw_ball_marker(frame, bbox, color, label=None):
    """Draw a triangle marker above the ball."""
    cx, cy = center(bbox)
    y_top = int(bbox[1])
    pts = np.array([
        [cx, y_top],
        [cx - 10, y_top - 20],
        [cx + 10, y_top - 20],
    ])
    cv2.drawContours(frame, [pts], 0, color, cv2.FILLED)
    cv2.drawContours(frame, [pts], 0, (0, 0, 0), 2)
    if label:
        cv2.putText(frame, label, (cx + 12, y_top - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    return frame


def main():
    # load ball track
    with open(TRACK_PKL, "rb") as f:
        ball_track = pickle.load(f)

    # load raw SAHI detections to know which frames had real detections
    with open(SAHI_PKL, "rb") as f:
        sahi_raw = pickle.load(f)
    real_frames = set()
    for frame_num, dets in sahi_raw.items():
        if len(dets) > 0:
            real_frames.add(frame_num)

    # open video
    cap = cv2.VideoCapture(VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    os.makedirs(os.path.dirname(OUT_VIDEO), exist_ok=True)
    writer = cv2.VideoWriter(OUT_VIDEO, cv2.VideoWriter_fourcc(*"XVID"),
                             fps, (w, h))

    print(f"Writing ball track video: {total} frames @ {fps:.0f}fps")
    trail = []

    for i in range(total):
        ret, frame = cap.read()
        if not ret:
            break

        if i < len(ball_track) and ball_track[i]:
            bbox = ball_track[i][1]["bbox"]
            cx, cy = center(bbox)
            trail.append((cx, cy))
            if len(trail) > TAIL_LENGTH:
                trail.pop(0)

            # draw trail
            for t in range(1, len(trail)):
                alpha = t / len(trail)
                thickness = max(1, int(alpha * 3))
                color_trail = (0, int(255 * alpha), int(255 * (1 - alpha)))
                cv2.line(frame, trail[t - 1], trail[t], color_trail, thickness)

            # draw marker: green = real detection, yellow = interpolated
            is_real = i in real_frames
            color = (0, 255, 0) if is_real else (0, 255, 255)
            label = None  # keep it clean
            draw_ball_marker(frame, bbox, color, label)

        # frame counter
        cv2.putText(frame, f"Frame {i}/{total}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        writer.write(frame)

        if i % 200 == 0:
            print(f"  Frame {i}/{total}")

    cap.release()
    writer.release()
    print(f"\nSaved -> {OUT_VIDEO}")


if __name__ == "__main__":
    main()