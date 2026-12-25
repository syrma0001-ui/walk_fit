"""bvh_reference.py  自分のモーション（.bvh）から、お手本の角度を作る

    python bvh_reference.py walk1.bvh walk2.bvh --out ref.json
    python walk_on_glb.py model.glb --ref ref.json

まっすぐ歩いている収録を渡すと、1周ごとに切りそろえて、その真ん中の値（中央値）をお手本にする。
使えるのは脚の3つの角度だけで、上半身は写さない。
収録には、それぞれ使ってよい範囲がある。作った ref.json や歩きを配る前に、元の収録の規約を確かめること。
"""
import argparse
import json
import re

from common import say  # numpy より先に読む
import numpy as np
from scipy.signal import find_peaks

import walk_fit as wf

NAMES = dict(hip=r"up_?leg|thigh|upper_?leg|hip$", knee=r"lower_?leg|shin|calf|knee|leg$", foot=r"foot|ankle", toe=r"toe")


def read_bvh(path):
    """→ 骨の名前, 1コマの秒, 位置 (T, 骨, 3)"""
    head, motion = open(path, encoding="utf8", errors="replace").read().split("MOTION")
    names, parents, offsets, channels, stack = [], [], [], [], []
    for line in head.splitlines():
        w = line.split()
        if not w:
            continue
        if w[0] in ("ROOT", "JOINT", "End"):
            parents.append(stack[-1] if stack else -1)
            names.append(w[1] if w[0] != "End" else names[stack[-1]] + "_end")
            channels.append([])
            offsets.append([0, 0, 0])
        elif w[0] == "{":
            stack.append(len(names) - 1)
        elif w[0] == "}":
            stack.pop()
        elif w[0] == "OFFSET":
            offsets[-1] = [float(v) for v in w[1:4]]
        elif w[0] == "CHANNELS":
            channels[-1] = w[2:]
    lines = motion.strip().splitlines()
    dt = float(lines[1].split()[-1])
    data = np.array([[float(v) for v in ln.split()] for ln in lines[2:] if ln.strip()])
    T, k = len(data), 0
    pos, rot = np.zeros((T, len(names), 3)), np.zeros((T, len(names), 3, 3))
    for i, ch in enumerate(channels):
        p, R = np.repeat([offsets[i]], T, 0).astype(float), np.repeat(np.eye(3)[None], T, 0)
        for c in ch:
            v, axis = data[:, k], "XYZ".index(c[0])
            k += 1
            if c.endswith("position"):
                p[:, axis] = v
            else:
                a, b = (axis + 1) % 3, (axis + 2) % 3
                r = np.repeat(np.eye(3)[None], T, 0)
                r[:, a, a] = r[:, b, b] = np.cos(np.radians(v))
                r[:, b, a] = np.sin(np.radians(v))
                r[:, a, b] = -r[:, b, a]
                R = R @ r
        j = parents[i]
        pos[:, i] = p if j < 0 else pos[:, j] + np.einsum("tij,tj->ti", rot[:, j], p)
        rot[:, i] = R if j < 0 else rot[:, j] @ R
    return names, dt, pos


def find_leg(names, side):
    """股関節・ひざ・足首・つま先の番号。名前に left/right か、L/R の区切りが要る"""
    mine = [i for i, n in enumerate(names) if side in n.lower() or re.search(rf"(^|[._]){side[0]}([._]|$)", n.lower())]
    out = {}
    for k, pat in NAMES.items():
        hit = [i for i in mine if re.search(pat, names[i].lower().replace("_end", "")) and i not in out.values()]
        if not hit:
            raise SystemExit(say(f"{side} の {k} が見つかりません。骨の名前: {names}", f"Could not find the {side} {k}. Bone names: {names}"))
        out[k] = hit[0]
    return [out[k] for k in ("hip", "knee", "foot", "toe")]


def cycles(path):
    """→ 1周ごとの角度のリスト [{thigh, knee, foot}]（それぞれ N 個）と、1周の秒"""
    names, dt, pos = read_bvh(path)
    out, periods = [], []
    legs = [find_leg(names, side) for side in ("left", "right")]
    travel = sum(pos[-1, g[0]] - pos[0, g[0]] for g in legs) * [1, 0, 1]
    if np.linalg.norm(travel) < 1e-6:
        raise SystemExit(path + say(": 前へ進んでいない収録は使えません", ": the recording must move forward"))
    front = travel / np.linalg.norm(travel)                                 # 進んだ向き = 前
    for g in legs:
        h, k, a, t = (pos[:, i] for i in g)
        lean = lambda d: np.degrees(np.arctan2(d @ front, -d[:, 1]))        # 真下を 0 とした、前への傾き
        thigh, shin = lean(k - h), lean(a - k)
        d = t - a
        foot = np.degrees(np.arctan2(d[:, 1], d @ front))
        reach = (a - h) @ front
        peaks = find_peaks(reach, distance=int(0.7 / dt), prominence=0.4 * np.ptp(reach))[0]    # 足が一番前 = ほぼ着地
        for i, j in zip(peaks[:-1], peaks[1:]):
            if not 0.7 < (j - i) * dt < 1.8:
                continue
            at = i + wf.phases() * (j - i)
            c = {n: np.interp(at, np.arange(len(v)), v) for n, v in (("thigh", thigh), ("knee", thigh - shin), ("foot", foot))}
            c["foot"] -= np.median(c["foot"][(wf.phases() > .15) & (wf.phases() < .30)])        # 体重が乗った時を、足裏が平らとみなす
            out.append(c)
            periods.append((j - i) * dt)
    return out, periods


def main():
    ap = argparse.ArgumentParser(description=say("BVH から、お手本の角度を作る", "make reference angles from a BVH"))
    ap.add_argument("bvh", nargs="+")
    ap.add_argument("--out", default="ref.json")
    a = ap.parse_args()
    all_c, all_t = [], []
    for f in a.bvh:
        c, t = cycles(f)
        all_c += c
        all_t += t
    if not all_c:
        raise SystemExit(say("1周ぶんの歩きが見つかりません。まっすぐ歩いている収録を渡してください", "Could not find a full walking cycle. Please give a recording of someone walking straight"))
    ref = {k: np.round(np.median([c[k] for c in all_c], 0), 3).tolist() for k in ("thigh", "knee", "foot")}
    ref.update(period=float(np.median(all_t)), cycles=len(all_c))
    with open(a.out, "w", encoding="utf8") as f:
        json.dump(ref, f)
    print(say(f"{len(all_c)} 周ぶんの中央値を {a.out} に書いた（1周 {ref['period']:.2f} 秒、ひざ {min(ref['knee']):.0f}〜{max(ref['knee']):.0f} 度）",
              f"Wrote the median of {len(all_c)} cycles to {a.out} ({ref['period']:.2f} s per cycle, knee {min(ref['knee']):.0f} to {max(ref['knee']):.0f} deg)"))


if __name__ == "__main__":
    main()
