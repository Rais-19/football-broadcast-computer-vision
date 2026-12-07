"""
nbjw_extract.py  -- run INSIDE the No-Bells-Just-Whistles repo folder.

Runs the NBJW keypoint+line models over a video (every STRIDE-th frame), loads the
models only once, and saves for each processed frame the estimated camera:
    P (3x4 projection) and the raw camera parameters.
Resumable: if the output file exists, finished frames are skipped.

Example (from the NBJW repo folder, with its venv active):
    python nbjw_extract.py --video "D:\\Computer Vision\\2DESTvsJSK\\input_videos\\video.mp4" ^
        --weights_kp weights\\SV_kp --weights_line weights\\SV_lines ^
        --out "D:\\Computer Vision\\2DESTvsJSK\\stubs\\nbjw_cams.pkl" --stride 3 --device cuda:0
Use --device cpu if you have no NVIDIA GPU.
"""
import argparse
import importlib.util
import os
import pickle
import time

import cv2
import numpy as np
import torch
import torchvision.transforms as T
import yaml
from tqdm import tqdm

from model.cls_hrnet import get_cls_net
from model.cls_hrnet_l import get_cls_net as get_cls_net_l
from utils.utils_calib import FramebyFrameCalib


def load_nbjw_inference():
    spec = importlib.util.spec_from_file_location("nbjw_inference", os.path.join(os.getcwd(), "inference.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def to_py(o):
    if isinstance(o, dict):
        return {k: to_py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_py(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--weights_kp", required=True)
    ap.add_argument("--weights_line", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=-1)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--kp_threshold", type=float, default=0.1486)
    ap.add_argument("--line_threshold", type=float, default=0.3880)
    a = ap.parse_args()

    nb = load_nbjw_inference()
    nb.device = a.device
    nb.transform2 = T.Resize((540, 960))

    cfg = yaml.safe_load(open("config/hrnetv2_w48.yaml"))
    cfg_l = yaml.safe_load(open("config/hrnetv2_w48_l.yaml"))
    model = get_cls_net(cfg)
    model.load_state_dict(torch.load(a.weights_kp, map_location=a.device))
    model.to(a.device).eval()
    model_l = get_cls_net_l(cfg_l)
    model_l.load_state_dict(torch.load(a.weights_line, map_location=a.device))
    model_l.to(a.device).eval()

    cap = cv2.VideoCapture(a.video)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    end = n if a.end < 0 else min(a.end, n)
    cam = FramebyFrameCalib(iwidth=W, iheight=H, denormalize=True)

    store = {"video": a.video, "width": W, "height": H, "n_frames": n, "stride": a.stride, "frames": {}}
    if os.path.exists(a.out):
        with open(a.out, "rb") as f:
            old = pickle.load(f)
        store["frames"] = old.get("frames", {})
        print("resuming: %d frames already done" % len(store["frames"]))

    todo = [i for i in range(a.start, end, a.stride) if i not in store["frames"]]
    print("video %dx%d, %d frames | to process: %d (stride %d) | device %s" % (W, H, n, len(todo), a.stride, a.device))
    t0, done = time.time(), 0
    for i in tqdm(todo):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, frame = cap.read()
        if not ok:
            continue
        try:
            final = nb.inference(cam, frame, model, model_l, a.kp_threshold, a.line_threshold)
        except Exception as e:                      # a failed frame must not kill a long run
            final = None
        if final is None:
            store["frames"][i] = {"P": None}
        else:
            P = nb.projection_from_cam_params(final)
            store["frames"][i] = {"P": np.asarray(P, np.float64).tolist(), "cam": to_py(final.get("cam_params", {}))}
        done += 1
        if done == 5:
            print("  ~%.1f s/frame" % ((time.time() - t0) / 5))
        if done % 25 == 0:
            with open(a.out, "wb") as f:
                pickle.dump(store, f)
    cap.release()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "wb") as f:
        pickle.dump(store, f)
    ok_n = sum(1 for v in store["frames"].values() if v["P"] is not None)
    print("done: %d frames stored, %d with a camera (%.1f%%) | %.1f min" %
          (len(store["frames"]), ok_n, 100.0 * ok_n / max(1, len(store["frames"])), (time.time() - t0) / 60))
    print("Saved ->", a.out)


if __name__ == "__main__":
    main()