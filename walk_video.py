"""walk_video.py  モデルを渡すと、歩きを計算していく様子の動画を1本作る

    python walk_video.py model.pmx                      # → model_walk.mp4（.glb / .vrm でもよい）
    python walk_video.py model.vrm --credit "モデル: だれそれ"
    python walk_video.py model.glb --lang ja --still    # 日本語の画面で、最後の1枚だけを png に描く

真ん中にモデル、周りに関節の角度・式・計算の進み具合が並ぶ。前半は、サイン波で脚を振るだけの適当な歩き、
途中で最小二乗法を1回ずつ進め、後半は計算した後の歩き。数字は全部、そのモデルで計算した物。
"""
import argparse
import os
import shutil
import subprocess
import tempfile
import time
from multiprocessing import Pool

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import walk_fit as wf
from lang import say
from actor import Actor, Camera, Painter

W, H, S, FPS = 1920, 1080, 2, 30        # 画面の大きさ、描く時の倍率（あとで縮めて、線をなめらかにする）、1秒のコマ数
CREDIT = "made with walk_fit / しるま(@syrmaumauma)"
PAPER, INK, INK2, INK3, HAIR = (246, 247, 249), (24, 27, 34), (92, 99, 112), (150, 157, 168), (222, 226, 232)
RED, BLUE = (200, 32, 60), (70, 130, 200)
BEFORE, SOLVE, AFTER = 2.6, 4.2, 5.2     # 適当な歩き / 計算中 / 計算した後 の秒

# 画面の割り付け（x, y, 幅, 高さ）
CURVE = {"thigh": (70, 104, 440, 128), "knee": (70, 278, 440, 128), "foot": (70, 452, 440, 128)}
LOOP = {"cyc": (70, 640, 196, 170), "por": (314, 640, 196, 170)}
SCROLL = (70, 868, 440, 138)
STAGE = (560, 70, 800, 770)
TRAIL = (560, 872, 800, 134)
ALGO, BASIS, JACOB, COST, ERROR, TABLE = (1410, 76, 450, 338), (1410, 452, 450, 46), (1410, 552, 450, 100), (1440, 704, 180, 118), (1680, 704, 180, 118), (1410, 872, 450, 108)
RANGE = {"thigh": (-32, 40), "knee": (-6, 78), "foot": (-72, 38)}
LINES = [        # 式の行。(字下げ, 式, 日本語, 英語)
    (0, r"$\mathbf{Input:}\;\;\theta^{*},\kappa^{*},\varphi^{*}\in\mathbb{R}^{N},\;\;\ell_1,\ell_2,\ell_f$", "お手本の角度、体の寸法", "reference angles, body size"),
    (0, r"$\mathbf{x}_0\leftarrow\;\theta=6+26\cos 2\pi p,\;\ldots$", "適当に脚を振るだけの歩きから", "start from a crude sine walk"),
    (0, r"$\mathbf{repeat}\;\;k=0,1,2,\ldots$", "", ""),
    (1, r"$(\theta,\kappa,\varphi)(p)\leftarrow\Sigma_{j}\,\mathbf{c}_{j}B_{j,4}(p)$", "角度の曲線", "joint angle curves"),
    (1, r"$\mathbf{a}\leftarrow\mathbf{h}-\ell_1\mathbf{u}(\theta)-\ell_2\mathbf{u}(\theta-\kappa)$", "足首の位置", "ankle position"),
    (1, r"$\mathbf{e}\leftarrow\mathbf{a}-\mathbf{a}^{*}(p)\;\;\mathbf{if}\;p\leq 0.57$", "着いた足は動かさない", "planted foot must not move"),
    (1, r"$\mathbf{e}\leftarrow\max(0,\,\epsilon_y-y_{\mathrm{sole}})\;\;\mathbf{else}$", "浮いた足は床に触れない", "swing foot clears the floor"),
    (1, r"$\mathbf{r}\leftarrow\left(\frac{\mathbf{e}}{\varepsilon},\;\frac{\theta-\theta^{*}}{\sigma},\;\frac{\dot{\theta}-\dot{\theta}^{*}}{\nu}\right)$", "ずれを1列に並べる", "stack the residuals"),
    (1, r"$\mathbf{J}\leftarrow\partial\mathbf{r}/\partial\mathbf{x}$", "少し動かした時の変わり方", "Jacobian"),
    (1, r"$\boldsymbol{\delta}\leftarrow\mathrm{argmin}\,\|\mathbf{J}\boldsymbol{\delta}+\mathbf{r}\|^{2}\;\;\mathrm{s.t.}\;\|\mathbf{D}^{-1}\boldsymbol{\delta}\|\leq\Delta$", "次の一歩", "trust-region step"),
    (1, r"$\mathbf{x}_{k+1}\leftarrow\mathbf{x}_k+\boldsymbol{\delta}$", "", ""),
    (0, r"$\mathbf{until}\;\;|\Delta J|<10^{-5}J\,,\quad J=\|\mathbf{r}\|^{2}$", "もう減らなくなるまで", "until J stops falling"),
    (0, r"$\mathbf{return}\;\;\mathbf{x}$", "", ""),
]


# ---------------------------------------------------------------- 字
def japanese_font():
    """日本語の字の入ったフォント → (matplotlib での名前, ファイル) か None"""
    from matplotlib import font_manager as fm
    have = {}
    for f in fm.fontManager.ttflist:
        if f.weight in (400, 500, "normal", "regular", "medium", "book") and f.style == "normal":
            have.setdefault(f.name, f.fname)
    for n in ("Yu Gothic", "Hiragino Sans", "Noto Sans CJK JP", "Noto Sans JP", "Meiryo", "BIZ UDGothic", "IPAexGothic", "TakaoGothic", "MS Gothic"):
        if n in have:
            return n, have[n]
    return None


_fonts = {}


def font(px, kind="serif"):
    if (px, kind) not in _fonts:
        import matplotlib
        base = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")
        file = dict(serif=os.path.join(base, "STIXGeneral.ttf"), sans=(japanese_font() or (0, os.path.join(base, "DejaVuSans.ttf")))[1])[kind]
        _fonts[px, kind] = ImageFont.truetype(file, int(px * S))
    return _fonts[px, kind]


# ---------------------------------------------------------------- 計算する
class Story:
    """モデルで計算した物と、動画のコマごとの (x, 歩き方, 時期, 進んだ距離, 反復)"""

    def __init__(self, a):
        history, period = [], a.period or wf.reference_period(a.ref)
        if period is None:
            period = Actor(a.model, a.ref).gait.period
        period = round(period * FPS) / FPS      # 1周をコマの数で割り切れる長さにすると、同じ姿勢の絵を使い回せる
        self.actor = act = Actor(a.model, a.ref, period, a.stride, history, wf.crude)
        self.ref = wf.load_reference(a.ref)
        self.x1, self.g1 = act.x, act.gait
        self.B = [wf.basis(wf.phases(), d) for d in (0, 1)]
        xs = [h[0] for h in history] + [self.x1]
        cost = np.array([np.sum(self.res(x, self.g1) ** 2) for x in xs])
        pick = [0]                              # 反復が多い時は、大きく変わった所だけを見せる
        while pick[-1] < len(xs) - 1 and len(pick) < 9:
            now = cost[pick[-1]]
            pick.append(next((i for i in range(pick[-1] + 1, len(xs)) if cost[i] < 0.75 * now), len(xs) - 1))
        if pick[-1] != len(xs) - 1:
            pick.append(len(xs) - 1)
        self.steps, self.cost, self.iters = [xs[i] for i in pick], cost[pick], pick
        self.J = history[-1][1]
        self.err = [self.contact(x, self.g1) for x in self.steps]
        self.x0, self.err0 = xs[0], self.err[0]
        n, K = int((BEFORE + SOLVE + AFTER) * FPS), len(self.steps) - 1
        smooth = lambda u: (lambda v: v * v * (3 - 2 * v))(np.clip(u, 0, 1))
        self.frames, p, d = [], 0.0, 0.0
        for f in range(n):
            t = f / FPS
            u = (t - BEFORE) / SOLVE * (K + 1) - 0.6
            k = float(np.clip(np.floor(u) + smooth((u % 1) / 0.6), 0, K)) if u > 0 else 0.0
            i = min(int(k), K - 1) if K else 0
            x = self.steps[i] * (1 - k + i) + self.steps[min(i + 1, K)] * (k - i)
            self.frames.append(dict(x=x, p=p, d=d, k=k if t >= BEFORE else -1.0))
            p, d = p + 1 / (FPS * self.g1.period), d + self.g1.stride / (FPS * self.g1.period)
        B1 = wf.basis(np.array([f["p"] for f in self.frames]), 1)
        self.speed = np.array([B1[i] @ wf.unpack(f["x"])["knee"] for i, f in enumerate(self.frames)]) / self.g1.period
        turn = round(period * FPS)              # 同じ姿勢になるコマは、最初の1枚を使う
        still = lambda f: "a" if self.frames[f]["k"] < 0 else "b" if f / FPS > BEFORE + SOLVE else f
        first = {}
        self.same = [first.setdefault((still(f), f % turn), f) for f in range(n)]
        self.points = [act.leg_points(f["x"], self.g1, f["p"]) for f in self.frames]

    def res(self, x, gait):
        return wf.residuals(x, self.actor.body, gait, wf.Weights(), self.ref, self.B)

    def contact(self, x, gait):
        """着いている足の、床の目標とのずれ（mm）。時期ごと"""
        n = int((wf.phases() <= gait.duty).sum())
        r = self.res(x, gait)[:2 * n].reshape(2, n)
        return np.hypot(*r) * wf.Weights().contact * self.actor.body.length() * 1000


# ---------------------------------------------------------------- 止まっている部分（matplotlib で1回だけ描く）
def backdrop(story, lang, title, credit):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ja = lang == "ja"
    c = lambda v: tuple(k / 255 for k in v)
    plt.rcParams.update({"font.family": [japanese_font()[0]] if ja else ["DejaVu Sans", *(japanese_font() or ())[:1]], "mathtext.fontset": "stix", "axes.linewidth": .6, "axes.edgecolor": c(INK3), "xtick.color": c(INK2), "ytick.color": c(INK2), "axes.unicode_minus": False})
    pt = lambda px: px * 72 / 100
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100 * S, facecolor=c(PAPER))
    T = lambda x, y, s, size=12.5, color=INK, **k: fig.text(x / W, 1 - y / H, s, fontsize=pt(size), color=c(color), **k)
    rule = lambda x0, x1, y, w=1.0, color=INK: fig.add_artist(plt.Line2D([x0 / W, x1 / W], [1 - y / H] * 2, color=c(color), lw=pt(w)))

    def ax(box, xl, yl, xt=(), yt=(), xs=None, ys=None, grid=True):
        x, y, w, h = box
        a = fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H], facecolor="none")
        a.set(xlim=xl, ylim=yl)
        a.set_xticks(xt, xs)
        a.set_yticks(yt, ys)
        a.tick_params(length=2, width=.5, labelsize=pt(10.5), pad=2)
        a.spines[["top", "right"]].set_visible(False)
        if grid:
            a.grid(color=c(HAIR), lw=pt(.8))
            a.set_axisbelow(True)
        return a
    name = lambda box, letter, j, e, math="", gap=8: T(box[0], box[1] - gap, f"({letter}) {j if ja else e}   {math}", 13)

    T(40, 40, title or ("足がすべらない歩きを、最小二乗法で解く" if ja else "Solving a slip-free walk by least squares"), 21)
    T(W - 40, 38, "Periodic quartic B-splines, foot contact residuals, trust-region least squares", 11.5, INK2, ha="right")
    rule(40, W - 40, 54, 1.0)
    P = wf.phases()
    for k, letter, j, e, m in (("thigh", "a", "もも", "thigh", r"$\theta(p)$"), ("knee", "b", "ひざ", "knee", r"$\kappa(p)$"), ("foot", "c", "足", "foot", r"$\varphi(p)$")):
        a = ax(CURVE[k], (0, 1), RANGE[k], np.arange(0, 1.01, .2), {"thigh": (-20, 0, 20), "knee": (0, 30, 60), "foot": (-60, -30, 0, 30)}[k], xs=None if k == "foot" else [""] * 6)
        a.axvspan(0, story.g1.duty, color=c((234, 238, 244)), lw=0)
        a.plot(P, story.ref[k], color=c(BLUE), lw=pt(4), alpha=.35)
        a.plot(P, wf.basis(P) @ wf.unpack(story.steps[0])[k], color=c(INK3), lw=pt(1))
        name(CURVE[k], letter, j, e, m)
    T(510, 96, "お手本" if ja else "reference", 11, BLUE, ha="right")
    T(452, 96, "はじめ" if ja else "start", 11, INK3, ha="right")
    T(510, 444, "色の付いた間は、足が床に着いている" if ja else "shaded: foot on floor", 10.5, INK2, ha="right")
    a = ax(LOOP["cyc"], (-30, 38), (-8, 80), (-20, 0, 20), (0, 30, 60))
    a.plot(story.ref["thigh"], story.ref["knee"], color=c(BLUE), lw=pt(4), alpha=.35)
    name(LOOP["cyc"], "d", "", "", r"$\theta$ – $\kappa$")
    a = ax(LOOP["por"], (-8, 80), (-620, 620), (0, 30, 60), (-400, 0, 400))
    a.plot(story.ref["knee"], wf.slope(story.ref["knee"]) / story.g1.period, color=c(BLUE), lw=pt(4), alpha=.35)
    name(LOOP["por"], "e", "", "", r"$\kappa$ – $\dot{\kappa}$")
    x, y, w, h = SCROLL
    ax((x, y + 34, w, h - 34), (-4, 0), (-620, 620), (-4, -3, -2, -1, 0), (-400, 0, 400), xs=["-4 s", "-3", "-2", "-1", "0"])
    name(SCROLL, "f", "接地と、ひざの速さ", "contact and knee speed", r"$\dot{\kappa}(t)$  [deg/s]")
    name(TRAIL, "g", "脚の軌跡", "leg trail")
    x, y, w, h = ALGO
    rule(x, x + w, y - 12, 1.6)
    T(x, y + 6, "Algorithm 1   " + ("足を床に固定する非線形最小二乗法" if ja else "Contact-constrained nonlinear least squares"), 13)
    rule(x, x + w, y + 14, .8)
    for i, (deep, math, j, e) in enumerate(LINES):
        T(x + 26 + 18 * deep, y + 35 + 24.2 * i, math, 13.5)
        T(x + 2, y + 35 + 24.2 * i, str(i) if i else "", 9.5, INK3)
        T(x + w, y + 35 + 24.2 * i, j if ja else e, 9.5, INK2, ha="right")
    rule(x, x + w, y + h, 1.6)
    a = ax(BASIS, (0, 1), (0, .66), np.arange(0, 1.01, .2), (), grid=False)
    a.spines["left"].set_visible(False)
    p = np.linspace(0, 1, 500, endpoint=False)
    a.plot(p, wf.basis(p), color=c(INK2), lw=pt(.8))
    name(BASIS, "h", "角度を作る26個の山", "26 spline bumps", r"$B_{j,4}(p)$")
    A = np.log10(np.abs(story.J.T) + 1e-4)
    cut = np.linspace(0, A.shape[1], 701).astype(int)
    A = np.stack([A[:, i:j].max(1) for i, j in zip(cut[:-1], cut[1:])], 1)
    a = ax(JACOB, (0, 1), (0, 1), grid=False)
    from matplotlib.colors import LinearSegmentedColormap
    a.imshow(A, aspect="auto", extent=(0, 1, 0, 1), interpolation="nearest", vmin=-3, vmax=1.8, cmap=LinearSegmentedColormap.from_list("ink", [c(PAPER), c((186, 193, 204)), c(INK)]))
    name(JACOB, "i", "ヤコビ行列", "Jacobian", rf"$\partial\mathbf{{r}}/\partial\mathbf{{x}}\in\mathbb{{R}}^{{{story.J.shape[0]}\times {story.J.shape[1]}}}$")
    lo, hi = np.floor(np.log10(story.cost.min())), np.ceil(np.log10(story.cost.max()))
    story.cost_range = (-.3, max(len(story.cost) - .7, 1)), (lo, hi)
    ax(COST, *story.cost_range, range(len(story.cost)), np.arange(lo, hi + 1), xs=[str(i) for i in story.iters], ys=[f"$10^{{{int(v)}}}$" for v in np.arange(lo, hi + 1)])
    T(COST[0] - 30, COST[1] - 8, ("(j) 目的関数" if ja else "(j) cost") + r"   $J(\mathbf{x}_k)$", 13)
    ax(ERROR, (0, .6), (-2, 2.3), (0, .2, .4, .6), (-2, -1, 0, 1, 2), ys=[".01", ".1", "1", "10", "100"])
    T(ERROR[0] - 30, ERROR[1] - 8, ("(k) 足と床のずれ" if ja else "(k) foot error") + "  [mm]", 13)
    x, y, w, h = TABLE
    rule(x, x + w, y - 12, 1.2)
    for tx, s, col in ((x + 316, "はじめ" if ja else "start", INK2), (x + 400, "今" if ja else "now", RED), (x + w, "", INK2)):
        T(tx, y + 6, s, 11.5, col, ha="right")
    rule(x, x + w, y + 14, .8)
    story.table0 = table(story, story.x0, story.g1)
    for i, (j, e, unit) in enumerate(ROWS):
        T(x, y + 36 + 25 * i, j if ja else e, 12.5)
        T(x + 316, y + 36 + 25 * i, f"{story.table0[i]:.1f}", 13, INK2, ha="right", family="STIXGeneral")
        T(x + w, y + 36 + 25 * i, unit, 11, INK2, ha="right")
    rule(x, x + w, y + h, 1.2)
    b, g = story.actor.body, story.g1
    T(40, H - 24, ("脚の長さ %.0f cm、1周 %.2f 秒、歩幅 %.2f m。髪と服は動かしていない" if ja else "leg %.0f cm, cycle %.2f s, stride %.2f m. Hair and cloth are not simulated.") % (b.length() * 100, g.period, g.stride), 10.5, INK2)
    T(W - 40, H - 24, credit, 12, INK2, ha="right")
    fig.canvas.draw()
    image = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    plt.close(fig)
    return image


ROWS = [("着いた足のすべり", "slip of planted foot", "mm"), ("床へのもぐり", "sink into floor", "mm"), ("着いた足の浮き", "gap under foot", "mm")]


def table(story, x, gait):
    c = wf.check(x, story.actor.body, gait, 400)
    return [c["slide"], c["sink"], c["float"]]


# ---------------------------------------------------------------- 動く部分
class Pen:
    def __init__(self, image):
        self.d = ImageDraw.Draw(image)

    def line(self, pts, color, w=1.5):
        if len(pts) > 1:
            self.d.line([(float(x) * S, float(y) * S) for x, y in pts], fill=color, width=max(1, round(w * S)), joint="curve")

    def dot(self, p, r, color, edge=None):
        x, y = p[0] * S, p[1] * S
        self.d.ellipse([x - r * S, y - r * S, x + r * S, y + r * S], fill=color, outline=edge, width=round(1.2 * S))

    def box(self, x, y, w, h, color):
        self.d.rectangle([x * S, y * S, (x + w) * S, (y + h) * S], fill=color)

    def text(self, x, y, s, px, color, anchor="ls", kind="serif"):
        self.d.text((x * S, y * S), s, font=font(px, kind), fill=color, anchor=anchor)


def place(box, xl, yl, x, y):
    X = box[0] + box[2] * (np.asarray(x, float) - xl[0]) / (xl[1] - xl[0])
    Y = box[1] + box[3] * (1 - np.clip((np.asarray(y, float) - yl[0]) / (yl[1] - yl[0]), 0, 1))
    return np.stack([X, Y], -1)


_w = {}


def start(story, back, folder=None):
    """描く係を1つ用意する"""
    act = story.actor
    V = act.vertices(story.x1, story.g1, 0.0)
    tall = float(np.percentile(V[:, 1], 99.95) - act.floor)
    cam = Camera(act, tall, (STAGE[2] * S, STAGE[3] * S), STAGE[3] * S * 0.90 / tall)
    x = np.arange(W * S) / S                    # 床は、真ん中の場所の外へ出ないように、端をぼかす
    fade = np.clip(np.minimum(x - STAGE[0] + 20, STAGE[0] + STAGE[2] - 5 - x) / 90, 0, 1)
    y = np.arange(H * S)[:, None] / S < STAGE[1] + STAGE[3]
    fade = Image.fromarray((np.broadcast_to(fade, (H * S, W * S)) * y * 255).astype(np.uint8))
    _w.update(story=story, back=back, cam=cam, painter=Painter(act, cam), tall=tall, fade=fade, folder=folder)


def paint(f):
    """キャラだけを描いて、しまっておく"""
    st = _w["story"]
    fr = st.frames[f]
    image = Image.fromarray(_w["painter"](st.actor.vertices(fr["x"], st.g1, fr["p"])))
    if _w["folder"] is None:
        return image
    image.save(os.path.join(_w["folder"], f"{f}.png"), compress_level=1)


def draw(f):
    """1コマを描いて、RGB のバイト列で返す"""
    st, cam, act = _w["story"], _w["cam"], _w["story"].actor
    fr, pts = st.frames[f], st.points[f]
    x, p, k, u, P = fr["x"], fr["p"] % 1, fr["k"], wf.unpack(fr["x"]), wf.phases()
    gait = st.g1
    im = _w["back"].copy()

    # 計算中の行に、色を付ける
    if k >= 0:
        done = f / FPS > BEFORE + SOLVE
        row = 12 if done else 3 + int((f / FPS * 6) % 8)
        X, Y, w, _ = ALGO
        strip = Image.new("RGB", (int(w * S), 23 * S), (250, 214, 219))
        at = (int(X * S), int((Y + 19 + 24.2 * row) * S))
        from PIL import ImageChops
        im.paste(ImageChops.multiply(im.crop((*at, at[0] + strip.width, at[1] + strip.height)), strip), at)

    # 床の升目。体が進んだぶんだけ、後ろへ流れる
    screen = lambda q: np.stack([(lambda a: STAGE[0] + a / S)(cam(q)[0]), STAGE[1] + cam(q)[1] / S], -1)
    ground = im.copy()
    under = Pen(ground)
    base = act.middle * [1, 0, 1] + [0, act.floor, 0]
    size = 0.25 * _w["tall"] / 1.6
    off = fr["d"] % size
    for i in range(-5, 7):
        a = base + act.front * (i * size - off)
        q = np.array([a + act.left * v for v in np.linspace(-3 * size, 3 * size, 2)])
        under.line(screen(q), HAIR if abs(i) > 3 else (206, 211, 219), 1)
    for i in range(-3, 4):
        under.line(screen(np.array([base + act.left * i * size + act.front * v for v in (-5 * size, 6 * size)])), (206, 211, 219), 1)
    # 足あと: 着いた足の支点が、床のどこにあったか。すべっていれば線に伸びる
    for i in range(max(0, f - int(1.6 * FPS)), f + 1):
        for s, shift in zip(sorted(act.legs, key=lambda s: -s), (0, .5)):
            q, ph = st.points[i][s], (st.frames[i]["p"] + shift) % 1
            if ph <= gait.duty:
                spot = q["heel"] if q["angle"]["foot"] > 0 else q["ball"]
                under.dot(screen((spot - act.front * (fr["d"] - st.frames[i]["d"]))[None])[0], 2.2, RED if s == max(act.legs) else BLUE)

    im.paste(ground, (0, 0), _w["fade"])
    body = paint(f) if _w["folder"] is None else Image.open(os.path.join(_w["folder"], f"{st.same[f]}.png"))
    im.paste(body, (STAGE[0] * S, STAGE[1] * S), body)
    pen = Pen(im)
    near = pts[max(act.legs)] if act.left @ (act.m.pos[act.legs[max(act.legs)]["thigh"]] - act.middle) > 0 else pts[min(act.legs)]
    near_shift = 0.0 if near is pts[max(act.legs)] else 0.5
    ph = (p + near_shift) % 1
    bones = screen(np.array([near[n] for n in ("hip", "knee", "ankle", "ball", "toe")]))
    pen.line(bones, RED, 2.2)

    # 角度のグラフと、関節への引き出し線
    B, b1 = wf.basis(P), wf.basis(np.array([ph]), 1)
    angle = {n: B @ u[n] for n in CURVE}
    for n, joint, sign in (("thigh", 0, "θ"), ("knee", 1, "κ"), ("foot", 2, "φ")):
        box, yl = CURVE[n], RANGE[n]
        now = near["angle"][n]
        pen.line(place(box, (0, 1), yl, np.r_[P, 1], np.r_[angle[n], angle[n][0]]), RED, 2)
        at = place(box, (0, 1), yl, ph, now)
        pen.line([(at[0], box[1]), (at[0], box[1] + box[3])], INK3, 1)
        pen.dot(at, 4.2, RED, PAPER)
        y = box[1] + 30
        pen.text(box[0] + box[2] + 10, y - 5, f"{sign}  {now:.1f}°".replace("-", "−"), 14, RED)
        pen.line([(box[0] + box[2] + 10, y), (box[0] + box[2] + 74, y), bones[joint]], INK2, .9)
        pen.dot(bones[joint], 4, PAPER, RED)
    for i in (3, 4):
        pen.dot(bones[i], 2.6, PAPER, RED)
    speed = wf.basis(P, 1) @ u["knee"] / gait.period
    ring = lambda v: np.r_[v, v[0]]
    for n, a, b, now in (("cyc", angle["thigh"], angle["knee"], (near["angle"]["thigh"], near["angle"]["knee"])),
                         ("por", angle["knee"], speed, (near["angle"]["knee"], (b1 @ u["knee"])[0] / gait.period))):
        lim = ((-30, 38), (-8, 80)) if n == "cyc" else ((-8, 80), (-620, 620))
        pen.line(place(LOOP[n], *lim, ring(a), ring(b)), RED, 1.8)
        pen.dot(place(LOOP[n], *lim, *now), 4, RED, PAPER)

    # 流れるグラフ
    X, Y, w, h = SCROLL
    old = np.arange(max(0, f - 4 * FPS), f + 1)
    tx = (old - f) / FPS
    pen.line(place((X, Y + 34, w, h - 34), (-4, 0), (-620, 620), tx, st.speed[old]), RED, 1.8)
    for r, (shift, color, name) in enumerate(((0, INK, "L"), (.5, INK3, "R"))):
        pen.text(X - 8, Y + 13 + 14 * r, name, 11, INK2, "rs")
        for i in old[1:]:
            if (st.frames[i]["p"] + shift) % 1 <= gait.duty:
                a = X + w * (1 + (i - f - 1) / (4 * FPS))
                pen.box(max(a, X), Y + 4 + 14 * r, w / (4 * FPS) + .5, 9, color)

    # 脚の軌跡（進んだ道のりに沿って並べる）
    X, Y, w, h = TRAIL
    scale = (h - 14) / (act.body.length() * 1.08)
    side = lambda q, d: (X + 90 + (fr["d"] - d - (q - act.middle) @ act.front) * scale, Y + h - 6 - (q[1] - act.floor) * scale)
    pen.line([(X, Y + h - 6), (X + w, Y + h - 6)], INK3, 1)
    for i in [*range(f % 2, f, 2), f]:
        q, d = st.points[i], st.frames[i]["d"]
        q = q[max(act.legs)] if near_shift == 0 else q[min(act.legs)]
        line = [side(q[n], d) for n in ("hip", "knee", "ankle", "ball", "toe")]
        if line[0][0] > X + w:
            continue
        fade = float(np.clip((X + w - line[0][0]) / 120, 0, 1))
        mix = lambda c, v: tuple(int(PAPER[j] + (c[j] - PAPER[j]) * v * fade) for j in range(3))
        pen.line(line, RED if i == f else mix(RED, .38), 2.4 if i == f else .8)
        if (st.frames[i]["p"] + near_shift) % 1 <= gait.duty and i != f:
            pen.dot(line[3], 1.5, mix(INK, .9))

    # 右側: 使っている山、目的関数、ずれ、表
    at = place(BASIS, (0, 1), (0, .66), [ph, ph], [0, .66])
    pen.line(at, RED, 1.4)
    if k >= 0:
        done = int(k) + 1
        C = np.log10(st.cost)
        xs = np.r_[np.arange(done), k]
        path = place(COST, *st.cost_range, xs, np.r_[C[:done], np.interp(k, np.arange(len(C)), C)])
        pen.line(path, RED, 1.8)
        for q in path[:-1]:
            pen.dot(q, 3, RED, PAPER)
        pen.dot(path[-1], 4, RED, PAPER)
    e0, e = np.log10(st.err0 + 1e-3), np.log10(st.contact(x, gait) + 1e-3)
    on = P[:len(e)]
    pen.line(place(ERROR, (0, .6), (-2, 2.3), on, e0), INK3, 1)
    pen.line(place(ERROR, (0, .6), (-2, 2.3), on, e), RED, 1.8)
    X, Y, w, _ = TABLE
    for i, v in enumerate(table(st, x, gait)):
        pen.text(X + 400, Y + 36 + 25 * i, f"{v:.1f}", 14, RED, "rs")
    X, Y = STAGE[0] + 16, STAGE[1] + STAGE[3] - 86
    J = np.sum(st.res(x, gait) ** 2)
    number = "–" if k < 0 else str(int(np.interp(k, np.arange(len(st.iters)), st.iters)))
    for i, (a, b) in enumerate((("p", f"{ph:.3f}"), ("k", number), ("J", f"{J:,.0f}"))):
        pen.text(X, Y + 26 * i, f"{a}  =  {b}", 17, INK)
    return im.reduce(S).tobytes()


# ---------------------------------------------------------------- 書き出す
def find_ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        raise SystemExit(say("動画の書き出しに ffmpeg が要ります:  pip install imageio-ffmpeg", "Writing a video needs ffmpeg:  pip install imageio-ffmpeg"))


def main():
    ap = argparse.ArgumentParser(description=say("歩きを計算していく様子の動画を作る", "make a video of the walk being solved"))
    ap.add_argument("model")
    ap.add_argument("--out", help=say("書き出す .mp4（無ければ 元の名前_walk.mp4）", "output .mp4 (default: yourmodel_walk.mp4)"))
    ap.add_argument("--ref", help=say("お手本の角度の JSON（bvh_reference.py で作れる）", "JSON of reference angles (made by bvh_reference.py)"))
    ap.add_argument("--title", help=say("左上の題", "title at the top left"))
    ap.add_argument("--credit", help=say("右下に足す名前（モデルの作者や自分の名前）", "name to add at the bottom right (the model's author or you)"))
    ap.add_argument("--lang", choices=("en", "ja"), default="en", help=say("動画の言葉（無ければ英語）", "language of the video (default: en)"))
    ap.add_argument("--still", type=float, nargs="?", const=11.0, help=say("動画ではなく、この秒の1枚だけを .png に描く", "draw only the frame at this second, as a .png"))
    ap.add_argument("--jobs", type=int, default=min(4, max(1, (os.cpu_count() or 2) // 2)), help=say("同時に描く数", "how many frames to draw at once"))
    ap.add_argument("--period", type=float, help=say("1周の秒", "seconds per cycle"))
    ap.add_argument("--stride", type=float, help=say("1周で進む距離（m）", "distance per cycle (m)"))
    a = ap.parse_args()
    if a.lang == "ja" and not japanese_font():
        raise SystemExit(say("日本語の字が見つかりません。--lang ja を外してください", "No Japanese font was found. Please leave out --lang ja"))
    credit = " / ".join(k for k in (a.credit, CREDIT if japanese_font() else CREDIT.replace("しるま(@syrmaumauma)", "@syrmaumauma")) if k)
    out = a.out or os.path.splitext(a.model)[0] + ("_walk.png" if a.still is not None else "_walk.mp4")
    exe = None if a.still is not None else find_ffmpeg()
    begin = time.time()
    story = Story(a)
    print(say(f"計算した（反復 {story.iters[-1]} 回）。絵を描く", f"Solved in {story.iters[-1]} iterations. Drawing"))
    back = backdrop(story, a.lang, a.title, credit)
    if a.still is not None:
        start(story, back)
        Image.frombytes("RGB", (W, H), draw(min(int(a.still * FPS), len(story.frames) - 1))).save(out)
        print(say(f"書いた: {out}（{time.time() - begin:.0f} 秒）", f"Wrote: {out} ({time.time() - begin:.0f} s)"))
        return
    n = len(story.frames)
    pipe = subprocess.Popen([exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    show = lambda v: print(f"\r{v:.0f}%", end="", flush=True)
    with tempfile.TemporaryDirectory() as folder, Pool(a.jobs, start, (story, back, folder)) as pool:
        poses = sorted(set(story.same))
        for i, _ in enumerate(pool.imap_unordered(paint, poses)):
            show(70 * i / len(poses))
        for i, frame in enumerate(pool.imap(draw, range(n), chunksize=4)):
            pipe.stdin.write(frame)
            show(70 + 30 * i / n)
        pool.close()
        pool.join()
    pipe.stdin.close()
    if pipe.wait():
        raise SystemExit(say("動画の書き出しに失敗しました", "Could not write the video"))
    print("\r" + say(f"書いた: {out}（{time.time() - begin:.0f} 秒）", f"Wrote: {out} ({time.time() - begin:.0f} s)"))


if __name__ == "__main__":
    main()
