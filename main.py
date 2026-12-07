"""
main.py  -  EST vs JSK: broadcast video -> 2D radar + analytics.  ONE entry point for the whole project.

    python main.py              make the final video  (output_videos\\final_video.mp4)
    python main.py --extras     ... and also the radar-only video + team heatmap image
    python main.py --check      only verify that every required input exists, run nothing
    python main.py --force      redo the id-repair step even if its result is up to date

Pipeline (each stage's result is stored in stubs\\ so the final video can be re-rendered in minutes):
    1 detection + tracking  tracking\\run_tracking.py            -> stubs\\tracks.pkl
    2 teams + referee       team_assignment\\ , pitch\\fix_ref_labels.py
                                                              -> stubs\\team_perframe(_fixed).pkl, ref_conf.pkl
    3 ball                  ball\\ball_tracker.py              -> stubs\\ball_track.pkl
    4 pitch calibration     pitch\\nbjw_extract.py + fuse_nbjw.py (No-Bells-Just-Whistles)
                                                              -> stubs\\homographies_nbjw.pkl
    5 id repair             pitch\\relink_tracks.py --relaxed  -> stubs\\*_relinked.pkl      [run by main.py]
    6 final video           pitch\\render_combined.py          -> output_videos\\final_video.mp4 [run by main.py]

Stages 1-4 are heavy (detector / GPU) and already stored in stubs\\; main.py runs stages 5-6.
"""
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
P = lambda *a: os.path.join(ROOT, *a)

# file -> which stage produces it (shown when something is missing)
INPUTS = {
    P("input_videos", "video.mp4"): "the match video (put it in input_videos\\)",
    P("stubs", "tracks.pkl"): "stage 1: tracking\\run_tracking.py",
    P("stubs", "team_perframe_fixed.pkl"): "stage 2: team_assignment\\ + pitch\\fix_ref_labels.py",
    P("stubs", "ref_conf.pkl"): "stage 2: pitch\\fix_ref_labels.py",
    P("stubs", "ball_track.pkl"): "stage 3: ball\\ball_tracker.py",
    P("stubs", "homographies_nbjw.pkl"): "stage 4: pitch\\nbjw_extract.py + pitch\\fuse_nbjw.py",
}
RELINKED = [P("stubs", "tracks_relinked.pkl"), P("stubs", "team_perframe_relinked.pkl"),
            P("stubs", "ref_conf_relinked.pkl")]
FINAL = P("output_videos", "final_video.mp4")


def check():
    missing = [(p, why) for p, why in INPUTS.items() if not os.path.exists(p)]
    for p, why in missing:
        print("  MISSING  %-40s <- %s" % (os.path.relpath(p, ROOT), why))
    if not missing:
        print("inputs: all %d present" % len(INPUTS))
    return not missing


def stale():
    """Id repair must run if its outputs are missing or older than what it reads."""
    if not all(os.path.exists(p) for p in RELINKED):
        return True
    newest_in = max(os.path.getmtime(p) for p in INPUTS if "homographies" in p or "tracks.pkl" in p
                    or "team_perframe_fixed" in p or "ref_conf" in p)
    return min(os.path.getmtime(p) for p in RELINKED) < newest_in


def run(label, script, *flags):
    cmd = [PY, P(*script.split("/")), ROOT] + list(flags)
    print("\n== %s\n   %s" % (label, " ".join(os.path.basename(c) if i < 2 else c for i, c in enumerate(cmd))))
    t = time.time()
    r = subprocess.run(cmd, cwd=ROOT)
    if r.returncode != 0:
        sys.exit("\nSTOPPED: '%s' failed (exit %d). Fix that first, nothing after it was run." % (label, r.returncode))
    print("   done in %.0f s" % (time.time() - t))


def main():
    flags = set(a for a in sys.argv[1:] if a.startswith("--"))
    unknown = flags - {"--check", "--extras", "--force"}
    if unknown:
        sys.exit("unknown option(s): %s  (see: python main.py --help)" % ", ".join(sorted(unknown)))
    if "--help" in sys.argv or "-h" in sys.argv:
        print(__doc__)
        return
    print("project:", ROOT)
    ok = check()
    if "--check" in flags:
        sys.exit(0 if ok else 1)
    if not ok:
        sys.exit("\nCannot continue: run the stage(s) above first (their results live in stubs\\).")

    if "--force" in flags or stale():
        run("5/6  id repair (relink tracks)", "pitch/relink_tracks.py", "--relaxed")
    else:
        print("\n== 5/6  id repair: up to date, skipped (use --force to redo)")
    run("6/6  final video (broadcast + radar + live heatmaps)", "pitch/render_combined.py", "--relinked", "--hold")
    if "--extras" in flags:
        run("extra: radar-only video + team heatmap image", "pitch/render_radar105.py", "--relinked", "--hold", "--analytics")

    if os.path.exists(FINAL):
        print("\nFINAL VIDEO -> %s  (%.1f MB)" % (FINAL, os.path.getsize(FINAL) / 1048576.0))


if __name__ == "__main__":
    main()