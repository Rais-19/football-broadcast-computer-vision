
# EST vs JSK — Football Broadcast CV Pipeline

Automated computer-vision pipeline that turns a single broadcast-camera
football video into a combined analysis video: player/ball detection and
tracking, pitch calibration, a 2D tactical radar, and live team-shape and
heatmap analytics — all without needing persistent per-player identity.

**Match:** EST (red) vs JSK (white), Tunisian league. Referee in yellow.
Input: `input_videos/video.mp4` (1916x1080, 30 fps, 1895 frames).

## What it does

```
Broadcast video
      │
      ├─► Detection (YOLO, 4 classes: player / ref / ball / goalkeeper)
      │        │
      │        ▼
      ├─► Tracking (BoT-SORT + Re-ID)
      │        │
      │        ▼
      ├─► Team assignment (jersey-colour clustering) + referee fix
      │        │
      │        ▼
      ├─► Offline ID repair (relink broken tracks across short gaps)
      │        │
      ▼        ▼
Pitch calibration (NBJW)        Ball tracking + airborne correction
      │                                   │
      └──────────────┬────────────────────┘
                      ▼
         Combined output video (1920x1080):
         broadcast view + 2D radar + team hulls/
         centroids + width/depth strip + live
         team heatmaps
```

## Pipeline stages

1. **Detection** (`detection/`) — YOLO model (`models/best.pt`) detects
   players, goalkeepers, referee, and ball per frame.
2. **Tracking** (`tracking/`) — BoT-SORT with Re-ID assigns consistent
   track IDs frame to frame.
3. **Team assignment** (`team_assignment/`) — clusters jersey colours
   per frame to label each track EST / JSK / referee, with manual
   overrides and a referee-specific fix for low-confidence frames.
4. **ID repair** (`pitch/relink_tracks.py`) — tracks fragment when
   players are occluded or briefly lost. This offline pass reconnects
   fragments in pitch-metre space using motion cost, with a relaxed
   pass for short fragments (<40 frames) whose team label can't be
   trusted. Remaining unlinkable gaps are real tracker dropouts
   (frames ~1195–1265), not a repair bug.
5. **Pitch calibration** (`pitch/nbjw_extract.py`, `fuse_nbjw.py`,
   `camera_motion.py`) — per-frame homography from image pixels to
   real-world pitch coordinates (105x68 m), using the NBJW
   (No-Bells-Just-Whistles) keypoint model plus camera-motion
   smoothing.
6. **Ball tracking** (`ball/`) — ball detection/tracking with
   straight-line correction for airborne flight segments, where the
   ground-plane homography would otherwise misplace the ball on the
   2D radar.
7. **Rendering** (`pitch/render_radar105.py`, `render_combined.py`) —
   builds the final combined video: broadcast panel (coloured boxes,
   no IDs, hollow-ring ball marker) + 2D radar (team convex hulls,
   centroids, width/depth) + live-updating team heatmaps.

## Running it

```bash
pip install -r requirements.txt
python main.py
```

Output: `output_videos/final_video.mp4`

Useful flags (see `main.py --help`):

- `--check` — verify inputs exist without running anything
- `--extras` — also run diagnostic reports
- `--force` — rebuild stages even if outputs look up to date

Pitch calibration (NBJW) runs in its own environment
(`No-Bells-Just-Whistles/`, external to this repo) and produces
`stubs/homographies_nbjw.pkl`, which this pipeline consumes.

## Design choices / limitations

- **No persistent player identity across the whole match.** Tracking
  recovers most IDs, but broadcast cuts, occlusion, and camera motion
  still cause a handful of real, unrecoverable ID breaks. Analytics
  are therefore team-level (hulls, centroids, heatmaps), not
  per-player.
- **Ball possession was tried and dropped.** A nearest-team-to-ball
  heuristic was too noisy (frequent flips, ~9% implausible frames) to
  be useful, so it isn't in the final output.
- **Airborne ball correction** only fires on long, clearly-detected
  flights (a handful of events across the match) — short or
  ambiguous ball-in-air segments are left as-is rather than risking a
  worse correction.
- **Team heatmaps reflect what the broadcast camera shows**, not true
  full-pitch occupancy — players off-screen aren't counted for that
  frame.

## Project structure

```
pitch/              pitch geometry, calibration, ID repair, rendering
tracking/           YOLO + BoT-SORT tracking
team_assignment/    jersey-colour team labelling, referee fix, overrides
detection/          YOLO detection wrapper
ball/               ball tracking + visualization
training/           YOLO training script
stubs/              cached intermediate results (.pkl) — not in git
models/             trained weights (best.pt, ball.pt) — not in git
datasets/           training data — not in git
output_videos/      final rendered video
main.py             single entry point
config.py           paths, model weights, team overrides
```
