"""
team_assignment/apply_overrides.py

Applies manual team overrides to the saved per-frame labels, in seconds
(no need to re-run the slow clustering in assign_per_frame.py).

Run from the project root:
    python team_assignment\\apply_overrides.py
Then re-render:
    python tracking\\render_ids.py

First run makes a safe copy  stubs\\team_perframe_base.pkl  (the untouched
clustering result). Every later run starts from that copy, so you can change
the overrides below and re-run as often as you like.

Teams: 1 = red, 2 = white, "ref" = referee.
"""
import os
import pickle
import shutil
import sys
from collections import Counter

ROOT = sys.argv[1] if len(sys.argv) > 1 else r"D:\Computer Vision\2DESTvsJSK"
PERFRAME = os.path.join(ROOT, "stubs", "team_perframe.pkl")
BASE = os.path.join(ROOT, "stubs", "team_perframe_base.pkl")
TEAMS = os.path.join(ROOT, "stubs", "team_assignments.pkl")

# (track id, first frame, last frame or None = until the end, team)
OVERRIDES = [
    (15, 0, None, 1),     # red team (from your old config line)
    (50, 0, None, "ref"), # referee (from your old config line)
    (31, 0, None, 1),     # goalkeeper, red team, whole track
    (35, 450, None, 1),   # same goalkeeper, new id from frame 450 (second 15)
]


def main():
    if not os.path.exists(BASE):
        shutil.copyfile(PERFRAME, BASE)
        print("Saved untouched copy -> %s" % BASE)

    with open(BASE, "rb") as f:
        labels = pickle.load(f)           # {track_id: {frame: label}}
    labels = {tid: dict(d) for tid, d in labels.items()}

    for tid, start, end, team in OVERRIDES:
        if tid not in labels:
            print("  id %d: not in labels, skipped" % tid)
            continue
        before = Counter(labels[tid].values())
        n = 0
        for f in list(labels[tid]):
            if f >= start and (end is None or f <= end):
                labels[tid][f] = team
                n += 1
        print("  id %d: frames %s-%s -> team %s  (%d frames changed; before: %s)" %
              (tid, start, end if end is not None else "end", team, n, dict(before)))

    with open(PERFRAME, "wb") as f:
        pickle.dump(labels, f)

    # keep the per-track majority file in step for the overridden ids
    with open(TEAMS, "rb") as f:
        team_of = pickle.load(f)
    for tid in {t for t, _, _, _ in OVERRIDES}:
        if tid in labels and labels[tid]:
            team_of[tid] = Counter(labels[tid].values()).most_common(1)[0][0]
    with open(TEAMS, "wb") as f:
        pickle.dump(team_of, f)

    print("\nCheck (label every 50 frames):")
    for tid in sorted({t for t, _, _, _ in OVERRIDES}):
        if tid in labels:
            print("  id %d: %s" % (tid, sorted((fr, l) for fr, l in labels[tid].items() if fr % 50 == 0)))


if __name__ == "__main__":
    main()