"""
pitch/relink_tracks.py
Repairs the tracker's broken ids OFFLINE (one person split into several ids).

For every pair (A, B) where track B starts shortly after track A ended it asks: "is B the same person
as A?" using the PITCH positions (metres, camera-motion free via the NBJW homographies):
  * A's last positions are extrapolated forward, B's first positions backward -> they must meet
  * same team (kit label at the end of A vs the start of B; ref only links with ref)
  * plausible speed
A link is accepted ONLY if it is clearly the best for both tracks (ratio test): if two same-team players
cross and the match is ambiguous, the tracks are left unlinked -> no id swaps are created.

Input : stubs\\tracks.pkl, stubs\\team_perframe_fixed.pkl (or team_perframe.pkl), stubs\\homographies_nbjw.pkl,
        stubs\\ref_conf.pkl (optional)
Output: stubs\\tracks_relinked.pkl, stubs\\team_perframe_relinked.pkl, stubs\\ref_conf_relinked.pkl
        (the original files are untouched)

Run from the project root:
    python pitch\\relink_tracks.py
Then check:   python pitch\\diagnose_tracks.py "D:\\Computer Vision\\2DESTvsJSK" tracks_relinked.pkl
"""
import os
import pickle
import sys
from collections import Counter, defaultdict

import cv2
import numpy as np

_a = [x for x in sys.argv[1:] if not x.startswith("--")]
ROOT = _a[0] if _a else r"D:\Computer Vision\2DESTvsJSK"
S = lambda n: os.path.join(ROOT, "stubs", n)
TRACKS = S("tracks.pkl")
TEAMS = S("team_perframe_fixed.pkl") if os.path.exists(S("team_perframe_fixed.pkl")) else S("team_perframe.pkl")
HOMOG = S("homographies_nbjw.pkl")
REFCONF = S("ref_conf.pkl")

PLAYER_CLASSES = (1, 2)
MAX_GAP = 60             # frames (2 s) between the end of A and the start of B
SPEED_MS, SLACK_M = 10.0, 2.5
MAX_COST = 6.0           # metres: extrapolation error allowed
RATIO = 1.5              # best link must be this much better than the 2nd best (for A and for B)
RELAXED = "--relaxed" in sys.argv     # second pass: short gaps, global matching, no ratio test (radar-grade)
RX_GAP = 20              # frames
SHORT_LEN = 40           # a fragment shorter than this has an unreliable team vote: label mismatch is allowed, the longer label wins
RX_DIST = 3.0            # metres between the end of one chain and the start of the next
K_END = 8                # frames used to estimate velocity
V_CAP = 10.0 / 30.0      # m/frame
DAMP = 0.7               # extrapolation damping


def load(p):
    with open(p, "rb") as f:
        return pickle.load(f)


def feet(H, box):
    p = cv2.perspectiveTransform(np.array([[[(box[0] + box[2]) / 2.0, box[3]]]], np.float32),
                                 np.asarray(H, np.float64))[0, 0]
    return np.array([float(p[0]), float(p[1])])


SPLIT_WIN = 5            # +/- labelled frames used to smooth the team label
SPLIT_MIN_RUN = 8        # a new team label must persist this many labelled frames to count as a person switch


def split_tracks(tracks, teams, conf):
    """
    A tracker id sometimes jumps from one person to another (e.g. referee -> white player). The relinker can
    only JOIN ids, so first cut such a track where its team label changes PERSISTENTLY (flicker is ignored).
    Returns new tracks / teams / ref_conf using fresh ids for the later pieces, and the number of cuts.
    """
    frames_of = defaultdict(list)
    for i, dets in enumerate(tracks):
        for d in dets:
            if int(d[5]) in PLAYER_CLASSES:
                frames_of[int(d[6])].append(i)
    next_id = max(frames_of) + 1 if frames_of else 1
    seg_of = {}                                   # (tid, frame) -> new tid
    cuts = 0
    for tid, fs in frames_of.items():
        per = teams.get(tid, {})
        lab_f = [f for f in fs if f in per]
        if len(lab_f) < 2 * SPLIT_MIN_RUN:
            continue
        seq = [per[f] for f in lab_f]
        sm = []
        for k in range(len(seq)):
            w = seq[max(0, k - SPLIT_WIN):k + SPLIT_WIN + 1]
            sm.append(Counter(w).most_common(1)[0][0])
        runs, start = [], 0                       # (label, first_idx, last_idx)
        for k in range(1, len(sm) + 1):
            if k == len(sm) or sm[k] != sm[start]:
                runs.append((sm[start], start, k - 1))
                start = k
        runs = [r for r in runs if r[2] - r[1] + 1 >= SPLIT_MIN_RUN]
        merged = []
        for r in runs:                            # neighbours with the same label (a short run between them was dropped)
            if merged and merged[-1][0] == r[0]:
                merged[-1] = (r[0], merged[-1][1], r[2])
            else:
                merged.append(r)
        if len(merged) < 2:
            continue
        bounds = [(lab_f[merged[k][2]] + lab_f[merged[k + 1][1]]) // 2 for k in range(len(merged) - 1)]
        cur = tid
        ids = [tid]
        for _ in bounds:
            ids.append(next_id)
            next_id += 1
        cuts += len(bounds)
        for f in fs:
            k = sum(f > b for b in bounds)
            seg_of[(tid, f)] = ids[k]
    if not seg_of:
        return tracks, teams, conf, 0
    new_tracks = [[list(d[:6]) + [seg_of.get((int(d[6]), i), int(d[6]))] + list(d[7:]) for d in dets] for i, dets in enumerate(tracks)]
    new_teams, new_conf = defaultdict(dict), defaultdict(dict)
    for tid, per in teams.items():
        for f, v in per.items():
            new_teams[seg_of.get((int(tid), f), int(tid))][f] = v
    if conf is not None:
        for tid, per in conf.items():
            for f, v in per.items():
                new_conf[seg_of.get((int(tid), f), int(tid))][f] = v
    return new_tracks, dict(new_teams), (dict(new_conf) if conf is not None else None), cuts


def vel(pos, frames, end=True):
    """velocity (m/frame) at the end (or start) of a track."""
    k = min(K_END, len(frames))
    if k < 3:
        return np.zeros(2)
    idx = range(len(frames) - k, len(frames)) if end else range(0, k)
    a, b = list(idx)[0], list(idx)[-1]
    df = frames[b] - frames[a]
    if df <= 0:
        return np.zeros(2)
    v = (pos[b] - pos[a]) / df
    n = np.linalg.norm(v)
    return v if n <= V_CAP else v / n * V_CAP


def main():
    tracks, teams, Hs = load(TRACKS), load(TEAMS), load(HOMOG)["H"]
    conf0 = load(REFCONF) if os.path.exists(REFCONF) else None
    tracks, teams, conf0, n_cuts = split_tracks(tracks, teams, conf0)
    n = len(tracks)
    box = defaultdict(dict)
    for i, dets in enumerate(tracks):
        for d in dets:
            if int(d[5]) in PLAYER_CLASSES:
                box[int(d[6])][i] = [float(v) for v in d[:4]]

    T = {}
    for tid, fr in box.items():
        fs = sorted(fr)
        pos = np.array([feet(Hs[f], fr[f]) for f in fs])
        per = teams.get(tid, {})
        head = Counter(per[f] for f in fs[:12] if f in per).most_common(1)
        tail = Counter(per[f] for f in fs[-12:] if f in per).most_common(1)
        T[tid] = {"f": fs, "p": pos, "start": fs[0], "end": fs[-1],
                  "lab_start": head[0][0] if head else None, "lab_end": tail[0][0] if tail else None,
                  "v_end": vel(pos, fs, True), "v_start": vel(pos, fs, False)}

    def compatible(a, b):
        la, lb = T[a]["lab_end"], T[b]["lab_start"]
        return la is None or lb is None or la == lb

    cost = defaultdict(dict)                     # cost[a][b]
    cost_rev = defaultdict(dict)
    for a, ta in T.items():
        for b, tb in T.items():
            gap = tb["start"] - ta["end"]
            if a == b or gap < 1 or gap > MAX_GAP or not compatible(a, b):
                continue
            pa, pb = ta["p"][-1], tb["p"][0]
            if np.linalg.norm(pb - pa) > SPEED_MS * gap / 30.0 + SLACK_M:
                continue
            fwd = pa + ta["v_end"] * gap * DAMP          # where A should be when B starts
            bwd = pb - tb["v_start"] * gap * DAMP        # where B should have been when A ended
            c = 0.5 * (np.linalg.norm(fwd - pb) + np.linalg.norm(bwd - pa)) + 0.03 * gap
            if c <= MAX_COST:
                cost[a][b] = c
                cost_rev[b][a] = c

    def ok_ratio(table, x, y):
        cs = sorted(table[x].values())
        return len(cs) == 1 or cs[1] >= RATIO * table[x][y]

    links, ambiguous = {}, 0
    for a in cost:
        b = min(cost[a], key=cost[a].get)
        if min(cost_rev[b], key=cost_rev[b].get) != a:
            ambiguous += 1
            continue
        if ok_ratio(cost, a, b) and ok_ratio(cost_rev, b, a):
            links[a] = b
        else:
            ambiguous += 1

    # chains
    pred = {b: a for a, b in links.items()}
    chains = []
    for t in T:
        if t in pred:
            continue
        ch = [t]
        while ch[-1] in links:
            ch.append(links[ch[-1]])
        chains.append(ch)

    n_relaxed = 0
    relabel = {}
    if RELAXED:
        # second pass over CHAINS: a dropout makes many ids die and be reborn within a few frames. Match all of them at
        # once (global assignment, no ratio test): swaps between close same-colour players are invisible on the radar,
        # a vanishing dot is not.
        def label_of(ch, first):
            t = T[ch[0]] if first else T[ch[-1]]
            return t["lab_start"] if first else t["lab_end"]
        nc = len(chains)
        clen = [sum(len(T[m]["f"]) for m in ch) for ch in chains]
        mism = set()
        INF = 1e6
        C = np.full((nc, nc), INF)
        for ia, ca in enumerate(chains):
            ea, pa, la = T[ca[-1]]["end"], T[ca[-1]]["p"][-1], label_of(ca, False)
            for ib, cb in enumerate(chains):
                sb, pb, lb = T[cb[0]]["start"], T[cb[0]]["p"][0], label_of(cb, True)
                gap = sb - ea
                if ia == ib or gap < 1 or gap > RX_GAP:
                    continue
                bad = not (la is None or lb is None or la == lb)
                if bad and not (min(clen[ia], clen[ib]) < SHORT_LEN and "ref" not in (la, lb)):
                    continue
                d = float(np.linalg.norm(pb - pa))
                if d <= RX_DIST:
                    C[ia, ib] = d + 0.02 * gap + (1.0 if bad else 0.0)
                    if bad:
                        mism.add((ia, ib))
        pairs = []
        try:
            from scipy.optimize import linear_sum_assignment
            r, c = linear_sum_assignment(C)
            pairs = [(a, b) for a, b in zip(r, c) if C[a, b] < INF / 2]
        except ImportError:                       # greedy fallback
            used_a, used_b = set(), set()
            flat = sorted((C[a, b], a, b) for a in range(nc) for b in range(nc) if C[a, b] < INF / 2)
            for _, a, b in flat:
                if a not in used_a and b not in used_b:
                    used_a.add(a); used_b.add(b); pairs.append((a, b))
        for a, b in pairs:                        # short fragment takes the label of the longer one
            if (a, b) in mism:
                short, long_ = (a, b) if clen[a] < clen[b] else (b, a)
                lab = label_of(chains[long_], long_ == b)
                for m in chains[short]:
                    if lab is not None:
                        relabel[m] = lab
        succ2 = dict(pairs)
        pred2 = {b: a for a, b in pairs}
        n_relaxed = len(pairs)
        merged = []
        for ia in range(nc):
            if ia in pred2:
                continue
            ch, cur = list(chains[ia]), ia
            while cur in succ2:
                cur = succ2[cur]
                ch += chains[cur]
            merged.append(ch)
        chains = merged

    new_id = {}
    for ch in chains:
        for m in ch:
            new_id[m] = ch[0]

    out = []
    for dets in tracks:
        fr = []
        for d in dets:
            d = list(d)
            tid = int(d[6])
            d[6] = new_id.get(tid, tid)
            fr.append(d)
        out.append(fr)

    new_teams = defaultdict(dict)
    for tid, per in teams.items():
        if int(tid) in relabel:
            per = {f: (relabel[int(tid)] if v in (1, 2) else v) for f, v in per.items()}
        new_teams[new_id.get(int(tid), int(tid))].update(per)
    new_conf = None
    if conf0 is not None:
        new_conf = defaultdict(dict)
        for tid, per in conf0.items():
            new_conf[new_id.get(int(tid), int(tid))].update(per)

    with open(S("tracks_relinked.pkl"), "wb") as f:
        pickle.dump(out, f)
    with open(S("team_perframe_relinked.pkl"), "wb") as f:
        pickle.dump(dict(new_teams), f)
    if new_conf is not None:
        with open(S("ref_conf_relinked.pkl"), "wb") as f:
            pickle.dump(dict(new_conf), f)

    before = len(T)
    after = len(set(new_id.get(t, t) for t in T))
    chain_len = Counter(new_id[t] for t in T if t in new_id)
    print("=" * 60)
    print("tracks cut where the team label switches persistently (a person swap inside one id): %d cuts" % n_cuts)
    print("player ids: %d (after cutting) -> %d   (real people ~ 23)" % (before, after))
    print("links accepted: %d | ambiguous / rejected (left unlinked on purpose): %d" % (len(links), ambiguous))
    if RELAXED:
        print("relaxed second pass (gap <= %d frames, <= %.1f m, global matching): %d extra links" % (RX_GAP, RX_DIST, n_relaxed))
    print("longest chain: %d ids joined | chains with >= 3 ids: %d" % (max(chain_len.values()), sum(1 for v in chain_len.values() if v >= 3)))
    mixed = 0
    for head in set(new_id.values()):
        labs = Counter(v for v in new_teams.get(head, {}).values() if v in (1, 2, "ref"))
        if labs and labs.most_common(1)[0][1] < 0.8 * sum(labs.values()):
            mixed += 1
    print("merged tracks whose team label is mixed (>20%% minority): %d  <- suspicious, should be ~0" % mixed)
    print("Saved -> stubs\\tracks_relinked.pkl, team_perframe_relinked.pkl%s" % (", ref_conf_relinked.pkl" if new_conf is not None else ""))
    print('Check : python pitch\\diagnose_tracks.py "%s" tracks_relinked.pkl' % ROOT)
    print("Radar : python pitch\\render_radar105.py --relinked")
    print("(re-run with --relaxed to add the short-gap second pass)" if not RELAXED else "(relaxed mode ON)")


if __name__ == "__main__":
    main()