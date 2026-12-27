"""walk_on_glb.py  骨の入ったモデル（.glb / .vrm）を、その体に合わせて歩かせる

    python walk_on_glb.py model.glb                    # → model_walk.glb（1周の歩きが入る。その場で歩く）
    python walk_on_glb.py model.vrm --cycles 4 --travel     # 4周ぶん、前へ進む
    python walk_on_glb.py model.glb --bones bones.json      # 脚がうまく見つからない時に、骨の名前を自分で渡す
        bones.json の例  {"thigh.L": "左足", "shin.L": "左ひざ", "foot.L": "左足首", "toe.L": "左つま先", "thigh.R": "右足", ...}

骨の名前には頼らない。床に触れている頂点を動かしている骨を「足」とみなし、そこから親へたどって、ひざと股関節を見つける。
元のファイルは書き換えない。元の姿勢は、まっすぐ立って足裏が床に着いていること（T字でもA字でもよい）。
"""
import argparse
import json
import os
import re
import struct

from common import positive_int, say  # numpy より先に読む
import numpy as np

import walk_fit as wf

UP = np.array([0.0, 1.0, 0.0])      # glTF は Y が上
COUNT = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
DTYPE = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}


# ---------------------------------------------------------------- 回転の道具
def quat_to_mat(q):
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def mats_to_quats(R):
    """(T,3,3) → (T,4)。隣どうしで符号をそろえて、途中で裏返らないようにする"""
    from scipy.spatial.transform import Rotation
    q = Rotation.from_matrix(R).as_quat()
    for i in range(1, len(q)):
        if q[i] @ q[i - 1] < 0:
            q[i] = -q[i]
    return q


def turn(axis, deg):
    """axis のまわりに deg 度（時刻ごとの配列）まわす行列 (T,3,3)"""
    from scipy.spatial.transform import Rotation
    return Rotation.from_rotvec(np.radians(np.atleast_1d(deg))[:, None] * axis).as_matrix()


def swing_to(a, b):
    """向き a を、向き b（時刻ごと）へ最短で向ける行列 (T,3,3)"""
    from scipy.spatial.transform import Rotation
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    axis = np.cross(np.broadcast_to(a, b.shape), b)
    s = np.linalg.norm(axis, axis=1, keepdims=True)
    return Rotation.from_rotvec(axis / np.maximum(s, 1e-9) * np.arctan2(s, (b @ a)[:, None])).as_matrix()


# ---------------------------------------------------------------- glTF の読み書き
class Model:
    def __init__(self, path):
        raw = open(path, "rb").read()
        if raw[:4] != b"glTF":
            raise SystemExit(say(".glb か .vrm を渡してください（.gltf や .fbx は、Blender などで .glb に書き出してから）", "Please give a .glb or .vrm file (convert .gltf or .fbx to .glb first, for example in Blender)"))
        n = struct.unpack("<I", raw[12:16])[0]
        self.js, rest = json.loads(raw[20:20 + n]), raw[20 + n:]
        self.bin = bytearray(rest[8:8 + struct.unpack("<I", rest[:4])[0]])
        nodes = self.nodes = self.js["nodes"]
        self.parent = [None] * len(nodes)
        for i, nd in enumerate(nodes):
            for c in nd.get("children", []):
                self.parent[c] = i
        self.name = [nd.get("name", f"node{i}") for i, nd in enumerate(nodes)]
        self.local = [self._local(nd) for nd in nodes]
        self.world = [None] * len(nodes)
        for i in range(len(nodes)):
            self._world(i)
        self.pos = np.array([w[:3, 3] for w in self.world])

    @staticmethod
    def _local(nd):
        if "matrix" in nd:
            return np.array(nd["matrix"], float).reshape(4, 4).T
        m = np.eye(4)
        m[:3, :3] = quat_to_mat(nd.get("rotation", [0, 0, 0, 1])) * np.array(nd.get("scale", [1, 1, 1]), float)
        m[:3, 3] = nd.get("translation", [0, 0, 0])
        return m

    def _world(self, i):
        if self.world[i] is None:
            p = self.parent[i]
            self.world[i] = self.local[i] if p is None else self._world(p) @ self.local[i]
        return self.world[i]

    def rot(self, m):
        """拡大を除いた回転だけ"""
        return m[:3, :3] / np.linalg.norm(m[:3, :3], axis=0)

    def up_path(self, i):
        out = []
        while i is not None:
            out.append(i)
            i = self.parent[i]
        return out

    def family(self, i):
        """その骨と一緒に動く骨（自分と、子・孫）"""
        return [i] + [k for c in self.nodes[i].get("children", []) for k in self.family(c)]

    def common(self, a, b):
        """2つの骨の、一番近い共通の親"""
        pb = set(self.up_path(b))
        return next(i for i in self.up_path(a) if i in pb)

    def read(self, k):
        a = self.js["accessors"][k]
        if "bufferView" not in a:
            raise SystemExit(say("圧縮されたメッシュは読めません。圧縮なしで書き出した .glb を渡してください", "Compressed meshes are not supported. Please export the .glb without compression"))
        v, c, t = self.js["bufferViews"][a["bufferView"]], COUNT[a["type"]], np.dtype(DTYPE[a["componentType"]])
        start, step = v.get("byteOffset", 0) + a.get("byteOffset", 0), v.get("byteStride") or c * t.itemsize
        raw = np.frombuffer(self.bin, "u1", (a["count"] - 1) * step + c * t.itemsize, start)
        rows = np.lib.stride_tricks.as_strided(raw, (a["count"], c * t.itemsize), (step, 1))
        out = np.ascontiguousarray(rows).view(t).reshape(a["count"], c)
        return out / np.iinfo(t).max if a.get("normalized") else out

    def vertices(self):
        """皮の頂点の、元の姿勢での位置と、一番強くつながっている骨 → (V,3), (V,)"""
        P, J = [], []
        for nd in self.nodes:
            if "skin" not in nd or "mesh" not in nd:
                continue
            skin = self.js["skins"][nd["skin"]]
            joints = np.array(skin["joints"])
            bind = self.read(skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1).astype(float)
            M = np.array([self.world[j] for j in joints]) @ bind
            for pr in self.js["meshes"][nd["mesh"]]["primitives"]:
                at = pr["attributes"]
                if "JOINTS_0" not in at:
                    continue
                p, j, w = self.read(at["POSITION"]), self.read(at["JOINTS_0"]).astype(int), self.read(at["WEIGHTS_0"])
                P.append(sum(w[:, k:k + 1] * (np.einsum("vij,vj->vi", M[j[:, k], :3, :3], p) + M[j[:, k], :3, 3]) for k in range(4)))
                J.append(joints[j[np.arange(len(j)), w.argmax(1)]])
        if not P:
            raise SystemExit(say("骨につながったメッシュがありません", "This file has no mesh attached to bones"))
        return np.concatenate(P), np.concatenate(J)

    def add(self, data, kind):
        """数字の並びを足して、その番号を返す"""
        data = np.asarray(data, "<f4")
        self.bin += b"\0" * (-len(self.bin) % 4)
        self.js["bufferViews"].append(dict(buffer=0, byteOffset=len(self.bin), byteLength=data.nbytes))
        self.bin += data.tobytes()
        a = dict(bufferView=len(self.js["bufferViews"]) - 1, componentType=5126, count=len(data), type=kind)
        if kind == "SCALAR":
            a.update(min=[float(data.min())], max=[float(data.max())])
        self.js["accessors"].append(a)
        return len(self.js["accessors"]) - 1

    def save(self, path):
        self.bin += b"\0" * (-len(self.bin) % 4)
        self.js["buffers"][0]["byteLength"] = len(self.bin)
        js = json.dumps(self.js, ensure_ascii=False).encode()
        js += b" " * (-len(js) % 4)
        with open(path, "wb") as f:
            f.write(struct.pack("<4sII", b"glTF", 2, 28 + len(js) + len(self.bin)))
            f.write(struct.pack("<I4s", len(js), b"JSON") + js + struct.pack("<I4s", len(self.bin), b"BIN\0") + self.bin)


# ---------------------------------------------------------------- 脚と腕を見つける
def find_legs(m, P, J):
    """床の近くの頂点 → それを動かす骨 → 親をたどって、足首・ひざ・股関節"""
    floor, tall = P[:, 1].min(), np.ptp(P[:, 1])
    x = m.pos[:, 0] - np.median(P[:, 0])
    sole = P[:, 1] < floor + 0.02 * tall
    out = {}
    for side in (1, -1):
        ids, hits = np.unique(J[sole], return_counts=True)
        ids = ids[(x[ids] * side > 0.01 * tall) & (hits > 0.05 * hits.max())]
        if not len(ids):
            raise SystemExit(say("足が見つかりません。--bones で骨の名前を渡してください", "Could not find the feet. Please give the bone names with --bones"))
        foot = ids[0]
        for i in ids[1:]:
            foot = m.common(foot, i)
        chain = [i for i in m.up_path(foot) if x[i] * side > 0.25 * x[foot] * side and m.pos[i, 1] > floor]
        hip = max(chain, key=lambda i: round(m.pos[i, 1], 4))       # 補助の骨（MMD の腰キャンセルなど）は、股関節より低い所にある
        chain = chain[:chain.index(hip) + 1]
        full = np.linalg.norm(m.pos[hip] - m.pos[foot])
        knee = min(chain[1:-1], key=lambda i: abs(np.linalg.norm(m.pos[i] - m.pos[foot]) / full - 0.5), default=None)
        if knee is None:
            raise SystemExit(say("ひざが見つかりません。--bones で骨の名前を渡してください", "Could not find the knees. Please give the bone names with --bones"))
        # つま先: 足首の子のうち、床に近く、前後に一番離れた骨
        kids = [c for c in m.nodes[foot].get("children", []) if (J == c).sum() > 0 and m.pos[c, 1] < m.pos[foot, 1]]
        toe = max(kids, key=lambda c: np.linalg.norm((m.pos[c] - m.pos[foot])[[0, 2]]), default=None)
        out[side] = dict(thigh=hip, shin=knee, foot=foot, toe=toe)
    return out


def find_by_name(m, names):
    where = {n: i for i, n in enumerate(m.name)}
    missing = [n for n in names.values() if n and n not in where]
    if missing:
        raise SystemExit(say("この名前の骨がありません: ", "No bones with these names: ") + str(missing))
    return {k: where[n] for k, n in names.items() if n}


def find_arms(m):
    """腕は、よくある名前から探す。見つからなければ動かさない → {(部位, 'L' か 'R'): 骨}"""
    vrm = m.js.get("extensions", {}).get("VRM", {}).get("humanoid", {}).get("humanBones", [])
    vrm = {b["bone"]: b["node"] for b in vrm} or {k: v["node"] for k, v in m.js.get("extensions", {}).get("VRMC_vrm", {}).get("humanoid", {}).get("humanBones", {}).items()}
    part = dict(upper=r"upperarm|uparm|^(left|right)arm$|^(左|右)腕$", fore=r"forearm|lowerarm|elbow|^(左|右)ひじ$", hand=r"hand$|wrist|^(左|右)手首$")
    out = {}
    for s, full, kanji in (("L", "left", "左"), ("R", "right", "右")):
        for k, v in dict(upper="UpperArm", fore="LowerArm", hand="Hand").items():
            if full + v in vrm:
                out[k, s] = vrm[full + v]
                continue
            for i, n in enumerate(m.name):
                low = re.sub(r"^.*[:|]", "", n).lower()
                mine = full in low or kanji in low or re.search(rf"(^|[._\- ]){s.lower()}([._\- ]|$)", low)
                if mine and re.search(part[k], re.sub(r"[._\- ]|(?<=[._\- ])[lr]$", "", re.sub(r"[._\- ][lr]$|^[lr][._\- ]", "", low))):
                    out.setdefault((k, s), i)
    return out if len(out) == 6 else {}


def finger_curl(m):
    """力を抜いた手の、指の曲がり → [(骨, 度, 回す軸)]。親指のほかの4本を、根元から順に"""
    vrm = getattr(m, "js", {}).get("extensions", {})
    vrm = {b["node"]: b["bone"] for b in vrm.get("VRM", {}).get("humanoid", {}).get("humanBones", [])} or \
          {v["node"]: k for k, v in vrm.get("VRMC_vrm", {}).get("humanoid", {}).get("humanBones", {}).items()}
    out = []
    for word, more in (("index|人指|人差", 0), ("middle|中指", 4), ("ring|薬指", 8), ("little|pinky|小指", 10)):
        for i in range(len(m.name)):
            if not re.search(word, (vrm.get(i, "") if vrm else m.name[i]).lower()):
                continue
            up = m.parent[i]
            root = up is None or not re.search(word, (vrm.get(up, "") if vrm else m.name[up]).lower())
            tip = next((c for c in range(len(m.name)) if m.parent[c] == i), None)
            d = m.pos[tip] - m.pos[i] if tip is not None else m.pos[i] - m.pos[up]
            axis = np.cross(d, -UP)                 # 指先が、手のひらの側（T字の姿勢では下）へ向かう回し方
            if np.linalg.norm(axis) > 1e-6:
                out.append((i, (12 if root else 18) + more, axis / np.linalg.norm(axis)))
    return sorted(out, key=lambda k: len(m.up_path(k[0])))


# ---------------------------------------------------------------- 体を測る
def measure(m, legs, P, J):
    """→ 前の向き, 体の寸法, {左右: 元の姿勢の数字}"""
    feet = {}
    for s, g in legs.items():
        v = P[np.isin(J, m.family(g["foot"]))]
        feet[s] = v[v[:, 1] < v[:, 1].min() + 0.35 * (m.pos[g["foot"], 1] - v[:, 1].min())]    # 靴底の近くだけ
    # 前 = 足首から足の真ん中へ向かう向き。左右を足すと、がに股や内股が打ち消される
    f = sum((feet[s].min(0) + feet[s].max(0)) / 2 - m.pos[g["foot"]] for s, g in legs.items()) * [1, 0, 1]
    f /= np.linalg.norm(f)
    rest, sizes = {}, []
    for s, g in legs.items():
        a, k, h = m.pos[g["foot"]], m.pos[g["shin"]], m.pos[g["thigh"]]
        floor, reach = feet[s][:, 1].min(), (feet[s] - a) @ f
        flat = lambda d: (np.hypot(d @ f, d[1]), np.degrees(np.arctan2(d @ f, -d[1])))      # 横から見た長さと傾き
        (thigh, t0), (shin, s0) = flat(k - h), flat(a - k)
        lowest = lambda deg: reach[np.argmin(wf.rotate(reach, feet[s][:, 1] - floor, deg)[1])]      # deg 度傾けた時に、一番下に来る所
        toe = g["toe"] is not None
        ball = (m.pos[g["toe"]] - a) @ f if toe else lowest(-30)
        sizes.append([thigh, shin, a[1] - floor, -lowest(15), ball, max(0, reach.max() - ball) if toe else 0, m.pos[g["toe"]][1] - floor if toe else 0])
        rest[s] = dict(thigh=t0, shin=s0, hip=h[1] - floor)
    names = ("thigh", "shin", "ankle", "heel", "ball", "toe", "joint")
    return f, wf.Body(**dict(zip(names, map(float, np.mean(sizes, 0))))), rest


# ---------------------------------------------------------------- 骨へ写す
def body_motion(m, legs, arms, front, body, rest, gait, x, t, travel=False):
    """時刻 t（周の数。1.0 = 2歩）の姿勢 → {骨: 世界での回転 (T,3,3)}, 体全体の移動 (T,3)"""
    side_axis = np.cross(front, UP)                 # このまわりに + へ回すと、真下を向いた脚が前へ上がる
    want = {}
    sides = sorted(legs, key=lambda s: -s)
    for s, shift in zip(sides, (0.0, 0.5)):
        a, _ = wf.pose(x, t + shift, body, gait)
        g, r = legs[s], rest[s]
        angle = dict(thigh=a["thigh"] - r["thigh"], shin=a["thigh"] - a["knee"] - r["shin"], foot=a["foot"], toe=a["foot"] + a["toe"])
        for k, i in g.items():
            if i is not None:
                want[i] = turn(side_axis, angle[k]) @ m.rot(m.world[i])
    if arms:                                        # 腕は、脚と逆に振るだけの簡単な物
        middle = np.mean([m.pos[g["thigh"]] for g in legs.values()], 0)
        for s in "LR":
            u, e, h = (arms[k, s] for k in ("upper", "fore", "hand"))
            out = m.pos[h] - m.pos[u]
            out = out - (out @ front) * front
            out = np.sign(out @ side_axis) * side_axis
            same = next(k for k, g in legs.items() if (m.pos[g["thigh"]] - middle) @ out > 0)          # 同じ側の脚
            c = -np.cos(2 * np.pi * (t + (0.0 if same == sides[0] else 0.5) - 0.03))        # 同じ側の脚が前の時に、後ろ
            a1, a2 = np.radians(2 + 16 * c), np.radians(2 + 16 * c + 18 + 8 * c)
            for i, j, a in ((u, e, a1), (e, h, a2)):
                d = np.sin(a)[:, None] * front - np.cos(a)[:, None] * UP + np.tan(np.radians(12)) * out
                v = m.pos[j] - m.pos[i]
                want[i] = swing_to(v / np.linalg.norm(v), d) @ m.rot(m.world[i])
            want[h] = want[e] @ m.rot(m.world[e]).T @ m.rot(m.world[h])
        for i, deg, axis in finger_curl(m):
            up = next((k for k in m.up_path(i)[1:] if k in want), None)
            if up is not None:
                want[i] = want[up] @ m.rot(m.world[up]).T @ turn(axis, deg) @ m.rot(m.world[i])
    y = wf.pose(x, t, body, gait)[1]["hip"][1] - np.mean([r["hip"] for r in rest.values()])
    return want, y[:, None] * UP + (gait.stride * t[:, None] * front if travel else 0)


def animate(m, legs, arms, front, body, rest, gait, x, fps=60, cycles=1, travel=False):
    """歩きを、モデルのアニメとして書き込む"""
    n = int(round(gait.period * fps)) * cycles
    t = np.arange(n + 1) / n * cycles               # 最後のコマは最初のコマと同じ姿勢（くり返せる）
    want, move = body_motion(m, legs, arms, front, body, rest, gait, x, t, travel)
    cache = {}

    def world_rot(i):
        if i is None:
            return np.eye(3)
        if i in want:
            return want[i]
        if i not in cache:
            cache[i] = world_rot(m.parent[i]) @ m.rot(m.local[i])
        return cache[i]
    channels, samplers = [], []
    time = m.add(t * gait.period, "SCALAR")

    def put(node, path, data, kind):
        nd = m.nodes[node]
        if "matrix" in nd:                          # 動かす骨は、移動・回転・拡大に分けて書く決まり
            L = m.local[node]
            nd.pop("matrix")
            nd.update(translation=L[:3, 3].tolist(), rotation=mats_to_quats(m.rot(L)[None])[0].tolist(), scale=np.linalg.norm(L[:3, :3], axis=0).tolist())
        samplers.append(dict(input=time, output=m.add(data, kind), interpolation="LINEAR"))
        channels.append(dict(sampler=len(samplers) - 1, target=dict(node=int(node), path=path)))
    for i, R in want.items():
        put(i, "rotation", mats_to_quats(np.swapaxes(world_rot(m.parent[i]), -1, -2) @ R), "VEC4")

    # 体全体を動かす骨 = 脚と頭の、共通の親
    thighs = [g["thigh"] for g in legs.values()]
    used = sorted({j for sk in m.js["skins"] for j in sk["joints"]})
    root = m.common(m.common(*thighs), max(used, key=lambda i: m.pos[i, 1]))
    if root in want or root in thighs:
        raise SystemExit(say("体全体を動かす骨が見つかりません", "Could not find the bone that moves the whole body"))
    up = m.parent[root]
    inv = np.eye(3) if up is None else np.linalg.inv(m.world[up][:3, :3])
    put(root, "translation", m.local[root][:3, 3] + move @ inv.T, "VEC3")
    m.js.setdefault("animations", []).append(dict(name="walk_fit", channels=channels, samplers=samplers))
    return root


def main():
    ap = argparse.ArgumentParser(description=say("骨の入ったモデルを、その体に合わせて歩かせる", "make a rigged model walk in a way that fits its body"))
    ap.add_argument("model")
    ap.add_argument("--out", help=say("書き出す .glb（無ければ 元の名前_walk.glb）", "output .glb (default: yourmodel_walk.glb)"))
    ap.add_argument("--ref", help=say("お手本の角度の JSON（bvh_reference.py で作れる）", "JSON of reference angles (made by bvh_reference.py)"))
    ap.add_argument("--bones", help=say("骨の名前の JSON（自動で見つからない時だけ）", "JSON of bone names (only when they are not found automatically)"))
    ap.add_argument("--cycles", type=positive_int, default=1, help=say("何周ぶん書くか（1周 = 2歩）", "how many cycles to write (one cycle = two steps)"))
    ap.add_argument("--travel", action="store_true", help=say("前へ進む（付けないと、その場で歩く）", "move forward (default: walk on the spot)"))
    ap.add_argument("--no-arms", action="store_true", help=say("腕を動かさない", "leave the arms alone"))
    ap.add_argument("--fps", type=positive_int, default=60)
    ap.add_argument("--period", type=float, help=say("1周の秒", "seconds per cycle"))
    ap.add_argument("--stride", type=float, help=say("1周で進む距離（m）", "distance per cycle (m)"))
    a = ap.parse_args()

    m = Model(a.model)
    P, J = m.vertices()
    if a.bones:
        with open(a.bones, encoding="utf8") as f:
            b = find_by_name(m, json.load(f))
        legs = {s: {k: b.get(f"{k}.{n}") for k in ("thigh", "shin", "foot", "toe")} for s, n in ((1, "L"), (-1, "R"))}
    else:
        legs = find_legs(m, P, J)
    arms = {} if a.no_arms else find_arms(m)
    front, body, rest = measure(m, legs, P, J)
    for g in legs.values():
        print(say("脚:", "Leg:"), " → ".join(m.name[i] if i is not None else say("（つま先の骨なし）", "(no toe bone)") for i in g.values()))
    print(say("腕: 見つかったので、軽く振る", "Arms: found, swinging lightly") if arms else say("腕: 動かさない", "Arms: left alone"))
    print(say("寸法(cm):", "Sizes (cm):"), " ".join(f"{k} {v * 100:.1f}" for k, v in vars(body).items()), say("/ 前の向き", "/ facing"), np.round(front, 2))

    gait, ref = wf.Gait(period=a.period or wf.reference_period(a.ref), stride=a.stride), wf.load_reference(a.ref)
    x, r = wf.solve(body, gait, wf.Weights(), ref)
    c = wf.check(x, body, gait)
    print(say(f"1周 {gait.period:.2f} 秒で {gait.stride:.2f} m / すべり {c['slide']:.1f} mm / もぐり {c['sink']:.1f} mm / 浮き {c['float']:.1f} mm",
              f"{gait.stride:.2f} m per {gait.period:.2f} s cycle / slip {c['slide']:.1f} mm / sink {c['sink']:.1f} mm / gap {c['float']:.1f} mm"))
    root = animate(m, legs, arms, front, body, rest, gait, x, a.fps, a.cycles, a.travel)
    out = a.out or os.path.splitext(a.model)[0] + "_walk.glb"
    if os.path.abspath(out) == os.path.abspath(a.model):
        raise SystemExit(say("元のファイルと同じ名前には書きません", "The output must not have the same name as the input"))
    m.save(out)
    print(say(f"体を動かす骨: {m.name[root]} / 書いた: {out}", f"Body bone: {m.name[root]} / wrote: {out}"))


if __name__ == "__main__":
    main()
