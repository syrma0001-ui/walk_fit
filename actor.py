"""actor.py  モデルに姿勢を付けて、絵にする（walk_video.py が使う）

描くのは、三角形を細かい点に分けて、手前の点だけを残す方法。GPU は使わない。
"""
import io
import os

import numpy as np
from PIL import Image

import walk_fit as wf
import walk_on_glb as rig
import walk_on_mmd as mmd


class Actor:
    """どの形式のモデルでも、同じ使い方にそろえる。
    F 面 (F,3) / UV (V,2) / face_mat 面ごとの質感 / mats [(色, 画像か None, 両面か, 光る色と画像か None)] / left 本人の左の向き"""

    def __init__(self, path, ref=None, period=None, stride=None, history=None, start=None):
        self.is_mmd = path.lower().endswith((".pmx", ".pmd"))
        if self.is_mmd:
            m = self.m = mmd.Model(path)
            self.legs, self.arms, self.front, self.body, self.rest, self.gait, self.x = mmd.solve(m, ref, period, stride, history=history, start=start)
            self._mmd_look()
            self.left = np.array([1.0, 0, 0]) if self.front[2] < 0 else np.array([-1.0, 0, 0])         # MMD は左手系
        else:
            m = self.m = rig.Model(path)
            P, J = m.vertices()
            self.legs, self.arms = rig.find_legs(m, P, J), rig.find_arms(m)
            self.front, self.body, self.rest = rig.measure(m, self.legs, P, J)
            self.gait = wf.Gait(period=period or wf.reference_period(ref), stride=stride)
            self.x, _ = wf.solve(self.body, self.gait, wf.Weights(), wf.load_reference(ref), history, start)
            self._glb_look()
            self.left = np.cross(rig.UP, self.front)
        self.floor = float(np.mean([m.pos[g["thigh"], 1] - self.rest[s]["hip"] for s, g in self.legs.items()]))
        self.middle = np.mean([m.pos[g["thigh"]] for g in self.legs.values()], 0)

    # ------------------------------------------------ 見た目を読む
    def _mmd_look(self):
        m, folder = self.m, os.path.dirname(os.path.abspath(self.m.path))
        self.F, self.UV, self.color, self.mats, face = m.F, m.UV, None, [], []
        for k, (color, name, count) in enumerate(m.materials):
            image, file = None, os.path.join(folder, name.replace("\\", os.sep))
            if name and os.path.isfile(file):
                try:
                    image = np.asarray(Image.open(file).convert("RGBA"))
                except OSError:
                    pass
            self.mats.append((np.array(color), image, False, None))
            face += [k] * count
        self.face_mat = np.array(face)

    def _glb_look(self):
        m = self.m
        self.mats, self.parts, F, UV, face, paint, at = [], [], [], [], [], [], 0
        bright = lambda c: np.clip(np.asarray(c, np.float32), 0, 1) ** (1 / 2.2)      # glTF の色は、光の量で書いてある
        images = {}

        def texture(info):
            if info is None:
                return None
            k = m.js["textures"][info["index"]].get("source")
            if k is None or "bufferView" not in m.js["images"][k]:
                return None
            if k not in images:
                v = m.js["bufferViews"][m.js["images"][k]["bufferView"]]
                a = v.get("byteOffset", 0)
                images[k] = np.asarray(Image.open(io.BytesIO(bytes(m.bin[a:a + v["byteLength"]]))).convert("RGBA"))
            return images[k]
        old = m.js.get("extensions", {}).get("VRM", {}).get("materialProperties", [])
        for k, mt in enumerate(m.js.get("materials", [{}])):
            pbr = mt.get("pbrMetallicRoughness", {})
            info = pbr.get("baseColorTexture")
            if info is None and k < len(old) and "_MainTex" in old[k].get("textureProperties", {}):
                info = dict(index=old[k]["textureProperties"]["_MainTex"])
            tint = pbr.get("baseColorFactor", [1, 1, 1, 1])
            glow = mt.get("emissiveFactor", [0, 0, 0])
            glow = (bright(glow), texture(mt.get("emissiveTexture"))) if max(glow) > 0 else None
            self.mats.append((np.r_[bright(tint[:3]), tint[3]], texture(info), mt.get("doubleSided", False), glow))
        for nd in m.nodes:
            if "skin" not in nd or "mesh" not in nd:
                continue
            skin = m.js["skins"][nd["skin"]]
            bind = m.read(skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1).astype(float)
            for pr in m.js["meshes"][nd["mesh"]]["primitives"]:
                a = pr["attributes"]
                if "JOINTS_0" not in a or "indices" not in pr or pr.get("mode", 4) != 4:
                    continue
                p = m.read(a["POSITION"]).astype(float)
                self.parts.append((np.array(skin["joints"]), bind, p, m.read(a["JOINTS_0"]).astype(int), m.read(a["WEIGHTS_0"]).astype(float)))
                f = m.read(pr["indices"]).reshape(-1, 3).astype(int)
                F.append(f + at)
                UV.append(m.read(a["TEXCOORD_0"]) if "TEXCOORD_0" in a else np.zeros((len(p), 2)))
                face.append(np.full(len(f), pr.get("material", 0)))
                c = np.ones((len(p), 4), np.float32)
                if "COLOR_0" in a and "VRM" not in " ".join(m.js.get("extensions", {})):     # VRM では使わない決まり
                    v = m.read(a["COLOR_0"])
                    c[:, :3] = bright(v[:, :3])
                    c[:, 3:v.shape[1]] = v[:, 3:]
                paint.append(c)
                at += len(p)
        self.F, self.UV, self.face_mat, self.color = (np.concatenate(k) for k in (F, UV, face, paint))

    # ------------------------------------------------ 姿勢
    def vertices(self, x, gait, t):
        """時刻 t（周の数）の頂点 (V,3)。体は前へ進めず、床からの高さと前後は元の場所のまま"""
        m, t = self.m, np.array([float(t)])
        if self.is_mmd:
            R, G = mmd.evaluate(m, self.legs, mmd.make_keys(m, self.legs, self.arms, self.front, self.body, self.rest, gait, x, t, False))
            return mmd.skin(m, R[:, 0], G[:, 0])
        want, move = rig.body_motion(m, self.legs, self.arms, self.front, self.body, self.rest, gait, x, t)
        world = {}

        def go(i):
            if i not in world:
                up, L = m.parent[i], m.local[i].copy()
                if i in want:
                    size = np.linalg.norm(L[:3, :3], axis=0)
                    L[:3, :3] = (m.rot(go(up)).T if up is not None else np.eye(3)) @ want[i][0] * size
                world[i] = L if up is None else go(up) @ L
            return world[i]
        out = []
        for joints, bind, p, j, w in self.parts:
            M = np.array([go(k) for k in joints]) @ bind
            out.append(np.einsum("vk,vki->vi", w, np.einsum("vkij,vj->vki", M[j][..., :3, :3], p) + M[j][..., :3, 3]))
        return np.concatenate(out) + move[0]

    def leg_points(self, x, gait, t):
        """{左右: {関節: 位置}}。重ねて描く骨と、足あとに使う"""
        out = {}
        for s, shift in zip(sorted(self.legs, key=lambda s: -s), (0.0, 0.5)):
            a, j = wf.pose(x, np.array([t + shift]), self.body, gait)
            hip = self.m.pos[self.legs[s]["thigh"]]
            out[s] = {k: hip + (v[0, 0] - gait.stride * (t + shift)) * self.front + (v[1, 0] + self.floor - hip[1]) * rig.UP for k, v in j.items()}
            out[s]["angle"] = {k: float(v[0]) for k, v in a.items()}
        return out


class Camera:
    """体の左前から見る。体の前が、画面の左になる"""

    def __init__(self, actor, height, size, scale, turn=28, tilt=7, distance=9.0):
        a, b = np.radians(turn), np.radians(tilt)
        side = np.cos(a) * actor.left + np.sin(a) * actor.front
        self.right = np.sin(a) * actor.left - np.cos(a) * actor.front
        self.back = np.cos(b) * side + np.sin(b) * rig.UP
        self.up = np.cos(b) * rig.UP - np.sin(b) * side
        self.look = np.array([actor.middle[0], actor.floor + height / 2, actor.middle[2]])
        self.size, self.scale, self.distance = size, scale, distance

    def __call__(self, p):
        """→ 画面の x, y（画素）と、手前ほど大きい奥行き（m）"""
        d = np.asarray(p, float) - self.look
        z = d @ self.back
        k = self.scale * self.distance / (self.distance - z)
        return self.size[0] / 2 + (d @ self.right) * k, self.size[1] / 2 - (d @ self.up) * k, z


class Painter:
    def __init__(self, actor, camera, step=0.95):
        """面を、画面の1画素より細かい点に分けておく（姿勢が変わっても使い回す）"""
        self.actor, self.cam = actor, camera
        F, P = actor.F, actor.vertices(actor.x, actor.gait, 0.0)
        shown = np.ones(len(F), bool)
        for k, (color, *_) in enumerate(actor.mats):
            if color[3] < 0.1:
                shown[actor.face_mat == k] = False
        F, mat = F[shown], actor.face_mat[shown]
        edge = np.stack([np.linalg.norm(P[F[:, (k + 1) % 3]] - P[F[:, k]], axis=1) for k in range(3)], 1)
        first = edge.argmax(1)                      # 一番長い辺を底辺にする
        F = np.stack([F[np.arange(len(F)), (first + k) % 3] for k in range(3)], 1)
        a, b, c = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]
        base = np.maximum(edge.max(1), 1e-9)
        tall = np.linalg.norm(np.cross(b - a, c - a), axis=1) / base
        step = step / camera.scale
        rows = np.ceil(tall / step).astype(int)
        rows[rows < 1] = 1
        tri = np.repeat(np.arange(len(F)), rows)
        h = (np.arange(len(tri)) - np.repeat(np.cumsum(rows) - rows, rows) + 0.5) / rows[tri]
        cols = np.ceil((1 - h) * base[tri] / step).astype(int)
        cols[cols < 1] = 1
        row = np.repeat(np.arange(len(tri)), cols)
        u = (np.arange(len(row)) - np.repeat(np.cumsum(cols) - cols, cols) + 0.5) / cols[row]
        self.tri, h = tri[row].astype(np.int32), h[row]
        self.w = np.stack([(1 - h) * (1 - u), (1 - h) * u, h], 1).astype(np.float32)
        self.F, self.single = F, ~np.array([k[2] for k in actor.mats])[mat]
        uv = np.einsum("nk,nki->ni", self.w, actor.UV[F][self.tri].astype(np.float32))
        color, alpha = np.empty((len(uv), 3), np.float32), np.ones(len(uv), np.float32)

        def pick(image, on):
            H, W = image.shape[:2]
            return image[(np.floor(uv[on, 1] * H).astype(int)) % H, (np.floor(uv[on, 0] * W).astype(int)) % W].astype(np.float32)
        glows = []
        for k, (tint, image, _, glow) in enumerate(actor.mats):
            on = np.flatnonzero(mat[self.tri] == k)
            tone = np.clip(tint[:3] * 1.25, 0, 1) if actor.is_mmd else tint[:3]         # MMD では、色に環境光が足される
            color[on], alpha[on] = tone * 255, tint[3]
            if image is not None:
                px = pick(image, on)
                color[on], alpha[on] = px[:, :3] * tone, px[:, 3] / 255 * tint[3]
            if glow is not None:
                glows.append((on, (pick(glow[1], on)[:, :3] if glow[1] is not None else 255) * glow[0]))
        if actor.color is not None:                 # 頂点に付いた色
            paint = np.einsum("nk,nki->ni", self.w, actor.color[F][self.tri])
            color *= paint[:, :3]
            alpha *= paint[:, 3]
        for on, add in glows:                       # 光の量で足す
            color[on] = np.minimum(color[on] ** 2.2 + add ** 2.2, 255 ** 2.2) ** (1 / 2.2)
        keep = alpha > 0.5
        self.tri, self.w, self.color = self.tri[keep], self.w[keep], color[keep]
        _, self.weld = np.unique(np.round(P, 5), axis=0, return_inverse=True)      # 同じ場所の頂点は、なめらかにつなぐ
        self.weld = self.weld.ravel()

    def __call__(self, V):
        """頂点 → RGBA の絵"""
        cam, F, V = self.cam, self.F, V.astype(np.float32)
        W, H = cam.size
        flat = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        N = np.stack([np.bincount(self.weld[F].ravel(), np.repeat(flat[:, k], 3), self.weld.max() + 1) for k in range(3)], 1)
        sign = getattr(self, "sign", None)
        if sign is None:                            # 面の表がどちら向きに並んでいるかを、体の外向きから決める
            out = V[F].mean(1) - V.mean(0)
            sign = self.sign = 1.0 if (flat * out).sum() > 0 else -1.0
        N = N * sign
        N = (N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12))[self.weld]
        eye = cam.look + cam.back * cam.distance
        faces = ((eye - V[F[:, 0]]) * flat).sum(1) * sign > 0
        see = (faces | ~self.single)[self.tri]
        tri, w = self.tri[see], self.w[see]
        X, Y, Z = (np.asarray(v, np.float32) for v in cam(V))
        f = F[tri]
        x, y, z = (np.einsum("nk,nk->n", w, v[f]) for v in (X, Y, Z))
        ix, iy = x.astype(np.int32), y.astype(np.int32)
        ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
        order = np.argsort(z[ok], kind="stable")
        pix = (iy[ok] * W + ix[ok])[order]
        top = np.full(W * H, -1, np.int64)
        top[pix] = np.flatnonzero(ok)[order]        # 奥から順に置くので、手前の点が残る
        hit = np.flatnonzero(top >= 0)
        s = top[hit]
        n = np.einsum("nk,nki->ni", w[s], N[f[s]].astype(np.float32))
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6)
        n *= np.where(n @ cam.back < 0, -1, 1)[:, None]
        light = 0.35 * cam.back - 0.45 * cam.right + 0.8 * rig.UP
        lit = np.clip((n @ (light / np.linalg.norm(light)) + 0.02) / 0.10, 0, 1)[:, None]
        rgb = self.color[see][s] * (lit + (1 - lit) * np.array([0.80, 0.74, 0.80]))
        image, depth = np.zeros((H * W, 3), np.float32), np.full(H * W, -99, np.float32)
        image[hit], depth[hit] = rgb, z[s]
        image, depth = image.reshape(H, W, 3), depth.reshape(H, W)
        for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):       # 1画素だけのすき間を、となりで埋める
            near, d = np.roll(image, (dy, dx), (0, 1)), np.roll(depth, (dy, dx), (0, 1))
            d2 = np.roll(depth, (-dy, -dx), (0, 1))
            gap = (np.minimum(d, d2) > depth + 0.02) & (np.abs(d - d2) < 0.02)
            image[gap], depth[gap] = near[gap], d[gap]
        line = np.zeros((H, W), bool)               # 奥行きが急に変わる所に、輪郭の線を引く
        for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (-1, -1), (1, -1), (-1, 1)):
            line |= np.roll(depth, (dy, dx), (0, 1)) > depth + 0.03
        full = depth > -90
        image[line & full] *= np.array([0.50, 0.42, 0.46])
        image[line & ~full] = np.array([70, 58, 66])
        return np.dstack([np.clip(image, 0, 255), (full | line) * 255.0]).astype(np.uint8)
