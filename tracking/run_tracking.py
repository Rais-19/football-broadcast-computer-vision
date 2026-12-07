"""
tracking/run_tracking_v2.py
Re-runs the tracker with the fixes, WITHOUT touching stubs\\tracks.pkl (saves to a new file).

  * conf 0.3 -> 0.1      the tracker's own thresholds (track_low_thresh 0.1 / high 0.4) now decide,
                         so its second matching pass on weak detections can actually work
  * referee class (3) is tracked too (was excluded) -> the referee no longer vanishes when the detector
    says "referee" instead of "player"
  * botsort_v2.yaml: track_high_thresh 0.5->0.4, new_track_thresh 0.6->0.4 (everything else unchanged)

Run from the project root (needs your venv with ultralytics + a GPU):
    python tracking\\run_tracking_v2.py
Options:
    --conf 0.1    --yaml tracking\\botsort_v2.yaml    --name tracks_v2   (output stub name, no .pkl)
Output: stubs\\tracks_v2.pkl   (same format: [x1, y1, x2, y2, conf, cls, track_id] per frame; cls 1/2/3)
Then:   python pitch\\diagnose_tracks.py "D:\\Computer Vision\\2DESTvsJSK" tracks_v2.pkl
"""
import argparse
import os
import pickle
import sys
import time
from collections import Counter

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import config
from tracking.tracker import Tracker


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conf", type=float, default=0.1)
    ap.add_argument("--yaml", default=os.path.join(config.PROJECT_ROOT, "tracking", "botsort_v2.yaml"))
    ap.add_argument("--name", default="tracks_v2")
    a = ap.parse_args()

    out_path = os.path.join(config.STUBS_DIR, a.name + ".pkl")
    if os.path.exists(out_path):
        raise SystemExit("%s already exists - pick another --name (or delete it) so nothing is overwritten by accident." % out_path)
    classes = [config.GOALKEEPER_ID, config.PLAYER_ID, config.REFEREE_ID]      # ball stays excluded

    cap = cv2.VideoCapture(os.path.join(config.INPUT_DIR, "video.mp4"))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    tracker = Tracker(config.MODEL_PATH, a.yaml, conf=a.conf, imgsz=config.IMG_SIZE)
    print("conf=%.2f | classes=%s | yaml=%s" % (a.conf, classes, os.path.basename(a.yaml)))

    all_tracks, t0, idx = [], time.time(), 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        all_tracks.append(tracker.track_frame(frame, classes=classes))
        idx += 1
        if idx % 100 == 0:
            el = time.time() - t0
            print("  %d/%d frames | %.1f fps | ~%.0f s left" % (idx, total, idx / el, (total - idx) / (idx / el)))
    cap.release()
    os.makedirs(config.STUBS_DIR, exist_ok=True)
    with open(out_path, "wb") as f:
        pickle.dump(all_tracks, f)

    ids = {c: set() for c in classes}
    ref_frames = 0
    for dets in all_tracks:
        if any(int(d[5]) == config.REFEREE_ID for d in dets):
            ref_frames += 1
        for d in dets:
            ids[int(d[5])].add(int(d[6]))
    print("\nSaved -> %s (%d frames)" % (out_path, len(all_tracks)))
    print("unique ids: goalkeeper %d | player %d | referee %d" %
          (len(ids[config.GOALKEEPER_ID]), len(ids[config.PLAYER_ID]), len(ids[config.REFEREE_ID])))
    print("frames with a referee-class box: %d / %d" % (ref_frames, len(all_tracks)))
    print('Next: python pitch\\diagnose_tracks.py "%s" %s.pkl' % (config.PROJECT_ROOT, a.name))


if __name__ == "__main__":
    main()