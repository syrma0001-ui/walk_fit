"""walk_on_mmd.py  MMD のモデル（.pmx / .pmd）を、その体に合わせて歩かせる

    python walk_on_mmd.py model.pmx                 # → model_walk.vmd（6周 = 12歩、前へ進む）
    python walk_on_mmd.py model.pmx --in-place      # その場で歩く（MMD の「リピート」でつながる）
    python walk_on_mmd.py model.pmx --cycles 20

出来た .vmd を、MMD に読み込んだモデルへドラッグすると歩く。モデルのファイルは書き換えない。
書き込む骨: センター・左右の足ＩＫ・足・ひざ・足首・足先EX（あれば）・上半身・下半身・首・腕・ひじ・手首・指。ほかの骨には触らない。
"""
import argparse
import os
import struct

from common import positive_int, say  # numpy より先に読む
import numpy as np

import walk_fit as wf
import walk_on_glb as rig

UNIT = 0.08         # MMD の長さ 1 は、およそ 8cm
FPS = 30            # VMD は1秒30コマと決まっている
EYE = np.eye(3)


# ---------------------------------------------------------------- モデルを読む
class Reader:
    def __init__(self, path):
        with open(path, "rb") as f:
            self.b, self.p = f.read(), 0

    def u(self, fmt):
        v = struct.unpack_from("<" + fmt, self.b, self.p)
        self.p += struct.calcsize("<" + fmt)
        return v if len(v) > 1 else v[0]

    def skip(self, n):
        self.p += n

    def index(self, size, n=1):
        """骨や画像の番号。無い時は -1"""
        v = self.u({1: "b", 2: "h", 4: "i"}[size] * n)
        return v if n > 1 else int(v)

    def table(self, dtype, n):
        v = np.frombuffer(self.b, dtype, n, self.p)
        self.p += v.nbytes
        return v

    def sjis(self, n):
        return self.u(f"{n}s").split(b"\0")[0].decode("cp932", "replace")


class Model:
    """walk_on_glb.Model と同じ名前で使えるようにした、MMD のモデル。長さは m に直してある"""

    def __init__(self, path):
        self.path, r = path, Reader(path)
        magic = r.b[:4]
        if magic == b"PMX ":
            self._pmx(r)
        elif magic[:3] == b"Pmd":
            self._pmd(r)
        else:
            raise SystemExit(say(".pmx か .pmd を渡してください", "Please give a .pmx or .pmd file"))
        self.P, self.pos = np.array(self.P, float) * UNIT, np.array(self.pos, float) * UNIT
        self.world = [np.block([[EYE, p[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]]) for p in self.pos]
        self.where = {n: i for i, n in reversed(list(enumerate(self.name)))}

    def _pmx(self, r):
        r.u("4sf")
        size = r.u(f"{r.u('B')}B")
        code, extra, vi, ti, bi = ("utf-16-le", "utf-8")[size[0]], size[1], size[2], size[3], size[5]

        def text():
            return r.u(f"{r.u('i')}s").decode(code, "replace")
        self.title = [text() for _ in range(4)][0]
        n = r.u("i")
        self.P, self.UV, self.W, self.B = np.zeros((n, 3)), np.zeros((n, 2)), np.zeros((n, 4)), np.zeros((n, 4), int)
        for i in range(n):
            v = r.u("8f")
            self.P[i], self.UV[i] = v[:3], v[6:8]
            r.skip(16 * extra)
            kind = r.u("B")
            if kind == 0:
                self.B[i, 0], self.W[i, 0] = r.index(bi), 1
            elif kind in (1, 3):
                self.B[i, :2] = r.index(bi, 2)
                w = r.u("f")
                self.W[i, :2] = w, 1 - w
                r.skip(36 * (kind == 3))
            else:
                self.B[i], self.W[i] = r.index(bi, 4), r.u("4f")
            r.skip(4)
        self.F = r.table({1: "u1", 2: "<u2", 4: "<i4"}[vi], r.u("i")).reshape(-1, 3).astype(int)
        images = [text() for _ in range(r.u("i"))]
        self.materials = []                 # (色と透明度, 画像の場所, 面の数)
        for _ in range(r.u("i")):
            text(), text()
            color = r.u("4f")
            r.skip(28 + 1 + 20)
            tex = r.index(ti)
            r.skip(ti + 1)
            r.skip(1 if r.u("B") else ti)
            text()
            self.materials.append((color, images[tex] if tex >= 0 else "", r.u("i") // 3))
        self.name, self.pos, self.parent, self.grant, self.ik = [], [], [], {}, {}
        for i in range(r.u("i")):
            self.name.append(text())
            text()
            self.pos.append(r.u("3f"))
            up = r.index(bi)
            self.parent.append(up if up >= 0 else None)
            r.skip(4)
            flag = r.u("H")
            r.skip(bi if flag & 0x0001 else 12)
            if flag & 0x0300:               # 付与: ほかの骨の回転を、決まった割合でもらう
                src, ratio = r.index(bi), r.u("f")
                if flag & 0x0100 and src >= 0:
                    self.grant[i] = src, ratio
            r.skip(12 * bool(flag & 0x0400) + 24 * bool(flag & 0x0800) + 4 * bool(flag & 0x2000))
            if flag & 0x0020:
                target = r.index(bi)
                r.skip(8)
                links = []
                for _ in range(r.u("i")):
                    links.append(r.index(bi))
                    r.skip(24 * r.u("B"))
                self.ik[i] = target, links

    def _pmd(self, r):
        r.p = 7
        self.title = r.sjis(20)
        r.skip(256)
        v = r.table([("p", "<f4", 3), ("n", "<f4", 3), ("uv", "<f4", 2), ("b", "<u2", 2), ("w", "u1"), ("e", "u1")], r.u("I"))
        n = len(v)
        self.P, self.UV, self.W, self.B = v["p"], v["uv"], np.zeros((n, 4)), np.zeros((n, 4), int)
        self.B[:, :2], self.W[:, 0], self.W[:, 1] = v["b"], v["w"] / 100, 1 - v["w"] / 100
        self.F = r.table("<u2", r.u("I")).reshape(-1, 3).astype(int)
        self.materials = []
        for _ in range(r.u("I")):
            color = r.u("4f")
            r.skip(28 + 2)
            count = r.u("I") // 3
            self.materials.append((color, r.sjis(20).split("*")[0], count))
        self.name, self.pos, self.parent, self.grant, self.ik = [], [], [], {}, {}
        for _ in range(r.u("H")):
            self.name.append(r.sjis(20))
            up = r.u("H")
            self.parent.append(up if up != 0xFFFF else None)
            r.skip(5)
            self.pos.append(r.u("3f"))
        for _ in range(r.u("H")):
            bone, target, count = r.u("HHB")
            r.skip(6)
            self.ik[bone] = target, [int(k) for k in r.table("<u2", count)]

    rot = staticmethod(lambda m: m[:3, :3])

    def up_path(self, i):
        out = []
        while i is not None and i not in out:
            out.append(i)
            i = self.parent[i]
        return out

    def common(self, a, b):
        pb = set(self.up_path(b))
        return next((i for i in self.up_path(a) if i in pb), None)

    def family(self, i):
        """その骨と一緒に動く骨（子・孫と、回転をもらっている骨）"""
        out, todo = [], [i]
        while todo:
            k = todo.pop()
            if k not in out:
                out.append(k)
                todo += [c for c, p in enumerate(self.parent) if p == k] + [c for c, (src, _) in self.grant.items() if src == k]
        return out

    def vertices(self):
        return self.P, self.B[np.arange(len(self.P)), self.W.argmax(1)]


# ---------------------------------------------------------------- 歩きに使う骨を見つける
def find_legs(m):
    """足ＩＫ = ひざと股関節の2本を曲げる、一番低い所にあるＩＫ。名前ではなく、つながり方で見つける"""
    legs = {}
    for side in (1, -1):
        x = m.pos[:, 0] * side
        found = [(m.pos[t, 1], k) for k, (t, links) in m.ik.items() if len(links) == 2 and x[t] > 0.01]
        if not found:
            raise SystemExit(say("足ＩＫの骨が見つかりません。MMD 用の骨が入ったモデルを渡してください", "Could not find the leg IK bones. Please give a model with standard MMD bones"))
        goal = min(found)[1]
        foot, (shin, thigh) = m.ik[goal]
        toe_goal = next((k for k, (t, links) in m.ik.items() if links == [foot]), None)
        ex = m.where.get(("左" if side > 0 else "右") + "足先EX")
        if ex is not None and not np.isin(m.vertices()[1], m.family(ex)).any():
            ex = None                       # 骨だけあって、皮がつながっていない
        legs[side] = dict(thigh=thigh, shin=shin, foot=foot, toe=ex, goal=goal, toe_goal=toe_goal)
    return legs


def find_arms(m):
    arms = {(k, s): m.where.get(w + n) for s, w in (("L", "左"), ("R", "右")) for k, n in (("upper", "腕"), ("fore", "ひじ"), ("hand", "手首"))}
    return arms if None not in arms.values() else {}


# ---------------------------------------------------------------- MMD のキーにする
def make_keys(m, legs, arms, front, body, rest, gait, x, t, travel=True):
    """→ {骨: (移動 (T,3), 回転 (T,3,3))}。脚は、足ＩＫの場所と、もも・ひざ・足首の角度の両方を書く"""
    chain = {s: {k: g[k] for k in ("thigh", "shin", "foot", "toe")} for s, g in legs.items()}
    want, move = rig.body_motion(m, chain, arms, front, body, rest, gait, x, t, travel)
    still, same = np.zeros((len(t), 3)), np.broadcast_to(EYE, (len(t), 3, 3))
    axis, keys = np.cross(front, rig.UP), {}
    center = m.where.get("センター")
    if center is None:
        raise SystemExit(say("「センター」の骨がありません", "This model has no センター (center) bone"))
    keys[center] = move, same

    # 着いた足の側の腰を前へ出し、胸は逆へひねる。顔は前を向いたまま
    left = m.pos[legs[1]["thigh"]] - m.pos[legs[-1]["thigh"]]
    c = np.sign(np.cross(rig.UP, left) @ front) * np.cos(2 * np.pi * t)
    world = {}
    for name, deg in (("下半身", 4 * c), ("上半身", -5 * c), ("首", 0 * c)):
        if name in m.where:
            world[m.where[name]] = rig.turn(rig.UP, deg)
    for i, R in {**world, **{i: want[i] for i in arms.values()}}.items():
        up = next((world.get(k, want.get(k)) for k in m.up_path(i)[1:] if k in world or (k in want and k in arms.values())), same)
        keys[i] = still, np.swapaxes(up, -1, -2) @ R

    if arms:                                # 指は軽く曲げたままにする（キーは最初の1つだけ）
        for i, deg, finger in rig.finger_curl(m):
            keys[i] = still[:1], rig.turn(finger, deg)

    for s, shift in ((1, 0.0), (-1, 0.5)):
        g = legs[s]
        a, j = wf.pose(x, t + shift, body, gait)
        z, y = j["ankle"] - [gait.stride * (t + shift), 0 * t]
        hip, foot = m.pos[g["thigh"]], m.pos[g["foot"]]
        floor = hip[1] - rest[s]["hip"]
        ahead = z - (foot - hip) @ front + (gait.stride * t if travel else 0)
        pos, turned = ahead[:, None] * front + (y - (foot[1] - floor))[:, None] * rig.UP, rig.turn(axis, a["foot"])
        keys[g["goal"]] = pos, turned
        if g["toe_goal"] is None:           # つま先ＩＫが無いモデルは、足首を直接まわす
            shin = rig.turn(axis, a["thigh"] - a["knee"] - rest[s]["shin"])
            keys[g["foot"]] = still, np.swapaxes(shin, -1, -2) @ turned
        if g["toe"] is not None:
            keys[g["toe"]] = still, rig.turn(axis, a["toe"])

    # MMD の足ＩＫは、脚が伸びきる手前だと目標に届く前に計算をやめ、足が数mm沈む。
    # 解けた角度も書いておくと、そこから始まるので、ぴったり届く（ＩＫを切っても歩く）
    R, _ = evaluate(m, legs, keys)
    for g in legs.values():
        for i in (g["thigh"], g["shin"], g["foot"]):
            keys[i] = still, np.swapaxes(R[m.parent[i]], -1, -2) @ R[i]
    return keys


def write_vmd(path, m, keys):
    def fixed(text, n):
        raw = text.encode("cp932", "ignore")[:n]
        while raw:                          # 日本語の文字の途中では切らない
            try:
                raw.decode("cp932")
                break
            except UnicodeDecodeError:
                raw = raw[:-1]
        return raw.ljust(n, b"\0")
    row = bytes([20] * 8 + [107] * 8)       # コマの間は、まっすぐつなぐ
    curve = bytearray(b"".join((row[k:] + bytes([1, 0, 0][:k])).ljust(16, b"\0") for k in range(4)))
    curve[2:4] = 0, 0
    out, count = bytearray(), 0
    for i, (pos, R) in keys.items():
        name = fixed(m.name[i], 15)
        for f, (p, q) in enumerate(zip(pos / UNIT, rig.mats_to_quats(np.array(R)))):
            out += name + struct.pack("<I7f", f, *p, *q) + curve
            count += 1
    with open(path, "wb") as f:
        f.write(b"Vocaloid Motion Data 0002".ljust(30, b"\0") + fixed(m.title, 20) + struct.pack("<I", count) + out + bytes(4 * 5))


# ---------------------------------------------------------------- MMD と同じように骨を動かす（検査と動画に使う）
def evaluate(m, legs, keys):
    """キー → 全部の骨の、世界での回転 (B,T,3,3) と位置 (B,T,3)。足ＩＫと付与も解く。物理は無し"""
    from scipy.spatial.transform import Rotation
    T = len(next(iter(keys.values()))[0])
    local = {i: R for i, (_, R) in keys.items()}

    def world():
        R, G, own = {}, {}, {}

        def turn_of(i):
            if i not in own:
                own[i] = local.get(i, np.tile(EYE, (T, 1, 1)))
                if i in m.grant:
                    src, ratio = m.grant[i]
                    own[i] = own[i] @ Rotation.from_rotvec(ratio * Rotation.from_matrix(turn_of(src)).as_rotvec()).as_matrix()
            return own[i]

        def go(i):
            if i not in R:
                up, shift = m.parent[i], keys[i][0] if i in keys else np.zeros((T, 3))
                if up is None:
                    R[i], G[i] = turn_of(i), m.pos[i] + shift
                else:
                    go(up)
                    R[i] = R[up] @ turn_of(i)
                    G[i] = G[up] + np.einsum("tij,tj->ti", R[up], m.pos[i] - m.pos[up] + shift)
        for i in range(len(m.name)):
            go(i)
        return R, G
    for g in legs.values():
        R, G = world()
        thigh, shin, foot = g["thigh"], g["shin"], g["foot"]
        a, b = m.pos[shin] - m.pos[thigh], m.pos[foot] - m.pos[shin]
        up = R[m.parent[thigh]]
        to = np.einsum("tji,tj->ti", up, G[g["goal"]] - G[thigh])
        # |a + ひざの回転 b| が、股関節から足ＩＫまでの長さになる曲げ角。MMD と同じで X 軸まわり、-0.5 度まで
        C, S = 2 * (a[1] * b[1] + a[2] * b[2]), 2 * (a[2] * b[1] - a[1] * b[2])
        D = (to ** 2).sum(1) - a @ a - b @ b - 2 * a[0] * b[0]
        bend = np.arctan2(S, C) - np.arccos(np.clip(D / np.hypot(C, S), -1, 1))
        knee = rig.turn(np.array([1.0, 0, 0]), np.minimum(np.degrees(bend), -0.5))
        v = a + knee @ b
        cross = np.cross(v, to)
        n = np.linalg.norm(cross, axis=1, keepdims=True)
        hip = Rotation.from_rotvec(cross / np.maximum(n, 1e-12) * np.arctan2(n, (v * to).sum(1, keepdims=True))).as_matrix()
        local[thigh], local[shin] = hip, knee
        if g["toe_goal"] is not None:       # つま先ＩＫ: 足首を、つま先がＩＫを向くまで回す
            shin_w = up @ hip @ knee
            goal_rot = R[g["goal"]]
            tip = m.pos[m.ik[g["toe_goal"]][0]] - m.pos[foot]
            aim = np.einsum("tji,tj->ti", shin_w, goal_rot @ tip)
            local[foot] = rig.swing_to(tip / np.linalg.norm(tip), aim)
    R, G = world()
    n = range(len(m.name))
    return np.array([R[i] for i in n]), np.array([G[i] for i in n])


def skin(m, R, G):
    """1コマぶんの骨 (B,3,3),(B,3) → 皮の頂点 (V,3)"""
    shift = G - np.einsum("bij,bj->bi", R, m.pos)
    M = np.einsum("vk,vkij->vij", m.W, R[m.B])
    return np.einsum("vij,vj->vi", M, m.P) + np.einsum("vk,vki->vi", m.W, shift[m.B])


def solve(m, ref=None, period=None, stride=None, use_arms=True, history=None, start=None):
    """モデル → 歩きに要る物ぜんぶ"""
    legs, arms = find_legs(m), find_arms(m) if use_arms else {}
    front, body, rest = rig.measure(m, legs, *m.vertices())
    period = period or wf.reference_period(ref) or 1.10 * np.sqrt(body.length())
    gait = wf.Gait(period=max(1, round(period * FPS)) / FPS, stride=stride)      # 1周をコマの数で割り切れる長さにする
    x, _ = wf.solve(body, gait, wf.Weights(), wf.load_reference(ref), history, start)
    return legs, arms, front, body, rest, gait, x


def main():
    ap = argparse.ArgumentParser(description=say("MMD のモデルを、その体に合わせて歩かせる", "make an MMD model walk in a way that fits its body"))
    ap.add_argument("model")
    ap.add_argument("--out", help=say("書き出す .vmd（無ければ 元の名前_walk.vmd）", "output .vmd (default: yourmodel_walk.vmd)"))
    ap.add_argument("--ref", help=say("お手本の角度の JSON（bvh_reference.py で作れる）", "JSON of reference angles (made by bvh_reference.py)"))
    ap.add_argument("--cycles", type=positive_int, default=6, help=say("何周ぶん書くか（1周 = 2歩）", "how many cycles to write (one cycle = two steps)"))
    ap.add_argument("--in-place", action="store_true", help=say("前へ進まず、その場で歩く", "walk on the spot instead of moving forward"))
    ap.add_argument("--no-arms", action="store_true", help=say("腕を動かさない", "leave the arms alone"))
    ap.add_argument("--period", type=float, help=say("1周の秒", "seconds per cycle"))
    ap.add_argument("--stride", type=float, help=say("1周で進む距離（m。MMD の長さ 1 = 0.08m）", "distance per cycle (m; 1 MMD unit = 0.08 m)"))
    a = ap.parse_args()

    m = Model(a.model)
    legs, arms, front, body, rest, gait, x = solve(m, a.ref, a.period, a.stride, not a.no_arms)
    for g in legs.values():
        print(say("脚:", "Leg:"), " → ".join(m.name[g[k]] for k in ("thigh", "shin", "foot", "toe", "goal") if g[k] is not None))
    print(say("寸法(cm):", "Sizes (cm):"), " ".join(f"{k} {v * 100:.1f}" for k, v in vars(body).items()))
    c = wf.check(x, body, gait)
    print(say(f"1周 {gait.period:.2f} 秒で {gait.stride:.2f} m / すべり {c['slide']:.1f} mm / もぐり {c['sink']:.1f} mm / 浮き {c['float']:.1f} mm",
              f"{gait.stride:.2f} m per {gait.period:.2f} s cycle / slip {c['slide']:.1f} mm / sink {c['sink']:.1f} mm / gap {c['float']:.1f} mm"))
    n = round(gait.period * FPS) * a.cycles
    t = np.arange(n + 1) / n * a.cycles
    out = a.out or os.path.splitext(a.model)[0] + "_walk.vmd"
    write_vmd(out, m, make_keys(m, legs, arms, front, body, rest, gait, x, t, not a.in_place))
    print(say(f"書いた: {out}（{n} コマ）", f"Wrote: {out} ({n} frames)"))


if __name__ == "__main__":
    main()
