"""試すための無地の人形 dummy.glb を作る（骨と皮だけの、いちばん小さな見本）"""
import json
import os
import struct

import numpy as np

BONES = {"hips": (None, (0, .92, 0)), "spine": ("hips", (0, 1.05, 0)), "chest": ("spine", (0, 1.20, 0)), "neck": ("chest", (0, 1.375, 0)), "head": ("neck", (0, 1.45, 0))}
for s, n in ((1, "left"), (-1, "right")):
    BONES.update({f"{n}Thigh": ("hips", (.085 * s, .87, 0)), f"{n}Shin": (f"{n}Thigh", (.085 * s, .47, .005)), f"{n}Foot": (f"{n}Shin", (.085 * s, .085, -.015)), f"{n}Toe": (f"{n}Foot", (.085 * s, .025, .095)),
                  f"{n}Arm": ("chest", (.155 * s, 1.325, 0)), f"{n}Forearm": (f"{n}Arm", (.40 * s, 1.325, 0)), f"{n}Hand": (f"{n}Forearm", (.62 * s, 1.325, 0))})
NAMES = list(BONES)
at = lambda n: np.array(BONES[n][1], float)
P, N, F, J, C = [], [], [], [], []
SKIN, JOINT = (.93, .90, .86), (.72, .14, .22)


def blob(bone, center, radius, color=SKIN, frame=np.eye(3), power=1.0, floor=False):
    """だ円の玉。power を小さくすると、角ばる"""
    a, b = np.meshgrid(np.linspace(0, 2 * np.pi, 33), np.linspace(0, np.pi, 17))
    f = lambda v: np.sign(v) * np.abs(v) ** power
    v = np.stack([f(np.sin(b)) * f(np.cos(a)), f(np.cos(b)), f(np.sin(b)) * f(np.sin(a))], -1).reshape(-1, 3)
    p = v * radius @ frame.T + center
    if floor:
        p[:, 1] = np.maximum(p[:, 1], 0)
    k = np.arange(16)[:, None] * 33 + np.arange(32)
    F.append(np.concatenate([np.stack([k, k + 1, k + 34], -1).reshape(-1, 3), np.stack([k, k + 34, k + 33], -1).reshape(-1, 3)]) + sum(map(len, P)))
    P.append(p)
    N.append(v)
    J.append(np.full(len(p), NAMES.index(bone)))
    C.append(np.tile((*color, 1), (len(p), 1)))


def limb(bone, a, b, r0, r1, color=SKIN):
    """a から b へ、だんだん細くなる棒"""
    d = b - a
    y = d / np.linalg.norm(d)
    x = np.cross(y, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    frame = np.stack([x, y, np.cross(x, y)], 1)
    before = len(P)
    blob(bone, (a + b) / 2, (r0, np.linalg.norm(d) / 2 + .01, r0), color, frame, .62)
    u = np.clip((P[before] - a) @ y / np.linalg.norm(d), 0, 1)[:, None]
    line = a + ((P[before] - a) @ y)[:, None] * y
    P[before] = line + (P[before] - line) * (1 - u + u * r1 / r0)


limb("hips", at("hips") + [0, -.07, 0], at("spine") + [0, .01, 0], .118, .092)
limb("spine", at("spine") + [0, -.01, 0], at("chest") + [0, .02, 0], .088, .100)
blob("chest", (0, 1.275, 0), (.142, .105, .088), power=.85)
limb("neck", at("neck") + [0, -.03, 0], at("head") + [0, .03, 0], .036, .034)
blob("head", (0, 1.545, .01), (.080, .112, .094))
for s in ("left", "right"):
    limb(f"{s}Thigh", at(f"{s}Thigh"), at(f"{s}Shin"), .070, .045)
    limb(f"{s}Shin", at(f"{s}Shin"), at(f"{s}Foot"), .046, .029)
    limb(f"{s}Arm", at(f"{s}Arm"), at(f"{s}Forearm"), .037, .029)
    limb(f"{s}Forearm", at(f"{s}Forearm"), at(f"{s}Hand"), .029, .020)
    blob(f"{s}Hand", at(f"{s}Hand") + np.array([.060, 0, 0]) * np.sign(at(f"{s}Hand")[0]), (.068, .014, .034), power=.8)
    x = at(f"{s}Foot")[0]
    blob(f"{s}Foot", (x, .030, .018), (.040, .045, .092), power=.6, floor=True)
    blob(f"{s}Toe", (x, .018, .125), (.041, .022, .045), power=.7, floor=True)
    for n, r in (("Thigh", .058), ("Shin", .050), ("Foot", .034), ("Arm", .043), ("Forearm", .034), ("Hand", .024)):
        blob(s + n, at(s + n), (r, r, r), JOINT)

data, views, acc = bytearray(), [], []


def put(v, dtype, kind, size=5126, target=None):
    v = np.asarray(v, dtype)
    views.append(dict(buffer=0, byteOffset=len(data), byteLength=v.nbytes, **(dict(target=target) if target else {})))
    acc.append(dict(bufferView=len(views) - 1, componentType=size, count=len(v), type=kind, **(dict(min=v.min(0).tolist(), max=v.max(0).tolist()) if target == 34962 and kind == "VEC3" else {})))
    data.extend(v.tobytes() + b"\0" * (-v.nbytes % 4))
    return len(acc) - 1


V, JJ = np.concatenate(P), np.concatenate(J)
bind = np.tile(np.eye(4), (len(NAMES), 1, 1))
bind[:, 3, :3] = [-at(n) for n in NAMES]            # glTF の行列は、縦に読む
prim = dict(attributes=dict(POSITION=put(V, "<f4", "VEC3", target=34962), NORMAL=put(np.concatenate(N), "<f4", "VEC3", target=34962), COLOR_0=put(np.concatenate(C), "<f4", "VEC4", target=34962),
                            JOINTS_0=put(np.stack([JJ, 0 * JJ, 0 * JJ, 0 * JJ], 1), "u1", "VEC4", 5121, 34962), WEIGHTS_0=put(np.tile([1, 0, 0, 0], (len(V), 1)), "<f4", "VEC4", target=34962)),
            indices=put(np.concatenate(F).ravel(), "<u4", "SCALAR", 5125, 34963), material=0)
nodes = [dict(name=n, translation=(at(n) - (at(up) if up else 0)).tolist(), children=[NAMES.index(c) for c in NAMES if BONES[c][0] == n]) for n, (up, _) in BONES.items()]
nodes = [{k: v for k, v in n.items() if v != []} for n in nodes] + [dict(name="body", mesh=0, skin=0)]
js = dict(asset=dict(version="2.0"), scene=0, scenes=[dict(nodes=[0, len(NAMES)])], nodes=nodes, meshes=[dict(primitives=[prim])], skins=[dict(joints=list(range(len(NAMES))), inverseBindMatrices=put(bind.reshape(-1, 16), "<f4", "MAT4"))],
          materials=[dict(name="body", pbrMetallicRoughness=dict(metallicFactor=0, roughnessFactor=.8), doubleSided=True)], accessors=acc, bufferViews=views, buffers=[dict(byteLength=len(data))])
text = json.dumps(js).encode()
text += b" " * (-len(text) % 4)
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "dummy.glb"), "wb") as f:
    f.write(struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(data)) + struct.pack("<I4s", len(text), b"JSON") + text + struct.pack("<I4s", len(data), b"BIN\0") + data)
