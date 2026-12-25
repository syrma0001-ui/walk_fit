"""walk_fit.py  足がすべらない歩きを、最小二乗法で作る見本

お手本の関節の角度を、脚の長さが違うキャラにそのまま写すと、足が床ですべったり浮いたりする。
そこで、次の J が一番小さくなる歩きを、数値計算で探す。

    J = Σ |足 - 床|^2 / ε^2  +  Σ |角度 - お手本|^2 / σ^2  +  Σ |角度の速さ - お手本|^2 / ν^2
        着いた足は動かない        お手本に近い                 カクッと曲がらない

（浮いている足が床に触れた時だけ、その分を1つ目に足す）

    pip install numpy scipy matplotlib
    python walk_fit.py                                 # 内蔵のお手本と体で解いて、out/ に結果を書く
    python walk_fit.py --thigh 0.30 --shin 0.28        # 脚の短いキャラ
    python walk_fit.py --ref ref.json                 # 自分のモーションをお手本にする

座標と角度の決まり（横から見た2次元）
    z = 前（m）, y = 上（m）, p = 1周の中の時期（0〜1。0 はその足が着いた瞬間）
    thigh  ももの傾き。真下が 0 度、前へ振ると +
    knee   ひざの曲がり。伸びきって 0 度、曲げると +
    foot   足の傾き。足裏が床と平行で 0 度、つま先が上がると +
"""
import argparse
import json
import os
from dataclasses import asdict, dataclass, replace

from common import say  # numpy より先に読む
import numpy as np
from scipy.interpolate import BSpline, PchipInterpolator
from scipy.optimize import least_squares

N = 240       # 1周を何個に分けて調べるか
KNOTS = 26    # 角度の曲線1本を、何個の数字で表すか
DEGREE = 4    # スプラインの次数。4次なら、速さも加速度も途中で飛ばない


# ---------------------------------------------------------------- 1. 体と歩き方
@dataclass
class Body:
    """体の寸法（m）。足の寸法は、足首の関節から見た位置"""
    thigh: float = 0.42     # 股関節 → ひざ
    shin: float = 0.41      # ひざ → 足首
    ankle: float = 0.08     # 足首の、床からの高さ
    heel: float = 0.05      # 足首 → かかとの角（後ろへ）
    ball: float = 0.13      # 足首 → つま先の付け根（前へ）
    toe: float = 0.07       # つま先の付け根 → つま先
    joint: float = 0.02     # つま先の付け根の関節の、床からの高さ。厚底の靴では高くなる

    def length(self):
        return self.thigh + self.shin + self.ankle


@dataclass
class Gait:
    """歩き方。None の所は、体の大きさとお手本から自動で決める"""
    duty: float = 0.57          # 1周のうち、足が床に着いている割合
    period: float = None        # 1周（2歩）の秒。脚が長いほどゆっくりになる
    stride: float = None        # 1周で進む距離（m）


@dataclass
class Weights:
    """「これくらいのずれなら 1 点」という目安。小さくするほど、強く守られる"""
    contact: float = 0.0004     # ε 足と床のずれ（脚の長さに対する割合。脚 90cm なら 0.36mm）
    angle: float = 3.0          # σ 角度の、お手本との差（度）
    speed: float = 50.0         # ν 角度の速さの、お手本との差（度/秒）


# おとなのふつうの歩きの、おおよその形を手で置いた物。計測したデータではない。
# 自分のモーションを使う時は bvh_reference.py で作った ref.json を --ref で渡す
DEFAULT_REF = {
    "thigh": [(0, 23), (.12, 22), (.30, 2), (.46, -16), (.53, -16), (.62, -7), (.72, 9), (.84, 25), (.93, 26)],
    "knee": [(0, 5), (.13, 17), (.28, 10), (.40, 6), (.50, 14), (.60, 38), (.72, 62), (.85, 32), (.96, 3)],
    "foot": [(0, 20), (.08, 0), (.20, 0), (.32, -2), (.46, -15), (.60, -50), (.68, -57), (.80, -14), (.90, 17), (.96, 22)],
}


def phases(n=N):
    return np.arange(n) / n


def reference_period(path):
    """収録から作ったお手本なら、その1周の秒。無ければ None"""
    if not path:
        return None
    with open(path, encoding="utf8") as f:
        return json.load(f).get("period")


def load_reference(path=None):
    """→ {名前: 1周を N 個に分けた角度}。1周の終わりと始まりはつながる"""
    if path:
        with open(path, encoding="utf8") as f:
            data = json.load(f)
        curves = {k: list(zip(phases(len(data[k])), data[k])) for k in ("thigh", "knee", "foot")}
    else:
        curves = DEFAULT_REF
    out = {}
    for name, keys in curves.items():
        p, v = np.array(keys, float).T
        p, v = np.r_[p[-3:] - 1, p, p[:3] + 1], np.r_[v[-3:], v, v[:3]]
        out[name] = PchipInterpolator(p, v)(phases())
    return out


# ---------------------------------------------------------------- 2. 角度の曲線（周期Bスプライン）
def basis(p, deriv=0):
    """小さな山を26個、輪のように並べた表 (len(p), 26)。 角度 = basis(p) @ 山の高さ"""
    t = np.arange(-DEGREE, KNOTS + DEGREE + 1) / KNOTS
    count = KNOTS + DEGREE
    spline = BSpline(t, np.eye(KNOTS)[np.arange(count) % KNOTS], DEGREE)
    return (spline.derivative(deriv) if deriv else spline)(np.asarray(p, float) % 1.0)


def fit_curve(values):
    """お手本の曲線に一番近い山の高さ（線形最小二乗法）"""
    B, ridge = basis(phases()), 0.02 * np.eye(KNOTS)
    return np.linalg.lstsq(np.r_[B, ridge], np.r_[values, np.zeros(KNOTS)], rcond=None)[0]


# ---------------------------------------------------------------- 3. 解く数字 x（26×3 + 4 = 82個）
def unpack(x):
    k = KNOTS
    return dict(thigh=x[:k], knee=x[k:2 * k], foot=x[2 * k:3 * k],
                hip=x[3 * k:3 * k + 3],     # 腰の高さ: 平均 + 1歩ごとの波（cos, sin）
                z0=x[3 * k + 3])            # 足が着く位置（腰から前へ）


def hip_height(p, u):
    """腰の高さ。左右の脚が同じ腰を使うので、半周ごとに同じ形になる波だけを使う"""
    a = 4 * np.pi * np.asarray(p, float)
    return u["hip"][0] + u["hip"][1] * np.cos(a) + u["hip"][2] * np.sin(a)


def leg(body, thigh, knee, hy):
    """角度 → 足首の（腰から前へ, 床からの高さ）"""
    a, b = np.radians(thigh), np.radians(thigh - knee)
    return (body.thigh * np.sin(a) + body.shin * np.sin(b),
            hy - body.thigh * np.cos(a) - body.shin * np.cos(b))


def rotate(z, y, deg):
    """足に付いた点 (z, y) を、つま先が上がる向きに deg 度まわす"""
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return z * c - y * s, z * s + y * c


def ankle_on_floor(body, foot):
    """着いた足の転がり。つま先が上がっていれば「かかと」、かかとが上がっていれば「つま先の付け根の関節」が支点になる。
    → 支点を動かさない時の、足首の（前後, 高さ）。足裏が平らな時の足首を、前後の 0 とする"""
    pivot, high = np.where(foot > 0, -body.heel, body.ball), np.where(foot > 0, 0, body.joint)
    z, y = rotate(pivot, high - body.ankle, foot)
    return pivot - z, high - y


def toe_bend(p, foot, duty):
    """つま先の付け根の曲がり（度）。床にある間は、つま先を床と平行に保つ。離れたら、ゆっくり戻す"""
    u = np.clip((p - duty) / 0.20, 0, 1)
    return np.maximum(0, -foot) * (1 - u * u * (3 - 2 * u))


def sole(body, p, foot, duty):
    """靴底の（かかと, つま先の付け根, つま先）の位置。足首から見た（前後, 高さ）"""
    heel = np.array(rotate(-body.heel, -body.ankle, foot))
    joint = np.array(rotate(body.ball, body.joint - body.ankle, foot))
    flat = foot + toe_bend(p, foot, duty)       # つま先の部分の傾き。床にある間は 0
    return heel, joint + rotate(0, -body.joint, flat), joint + rotate(body.toe, -body.joint, flat)


# ---------------------------------------------------------------- 4. ずれを1列に並べる
def residuals(x, body, gait, w, ref, B):
    """least_squares は、ここで返した数字の2乗の合計（= J）が一番小さくなる x を探す"""
    p, u, size = phases(), unpack(x), body.length()
    on = p <= gait.duty
    angle = {k: B[0] @ u[k] for k in ref}
    speed = {k: B[1] @ u[k] / gait.period for k in ref}
    az, ay = leg(body, angle["thigh"], angle["knee"], hip_height(p, u))

    # 1. 着いた足は床に固定。腰から見ると、歩く速さで後ろへ流れていく
    fz, fy = ankle_on_floor(body, angle["foot"][on])
    slide = az[on] - (u["z0"] - gait.stride * p[on] + fz)
    height = ay[on] - fy
    #    浮いている足は、床から脚の長さの 1.5% くらい離す（それより高ければ 0 点）
    lift = 0.015 * size * np.sin(np.pi * (p[~on] - gait.duty) / (1 - gait.duty))
    touch = np.maximum(0, lift - ay[~on] - np.min([k[1] for k in sole(body, p[~on], angle["foot"][~on], gait.duty)], 0))

    return np.concatenate(
        [v / (w.contact * size) for v in (slide, height)] + [touch / (4 * w.contact * size)]
        # 2. 角度がお手本に近い
        + [(angle[k] - ref[k]) / w.angle for k in ref]
        # 3. 角度の速さもお手本に近い。これが無いと、足が離れる時にひざがカクッと折れる
        + [(speed[k] - slope(ref[k]) / gait.period) / w.speed for k in ref])


def slope(v):
    """1周ぶんの曲線の傾き"""
    return (np.roll(v, -1) - np.roll(v, 1)) * N / 2


# ---------------------------------------------------------------- 5. 解く
def initial_guess(body, gait, ref, stretch=0.85):
    """お手本の角度をそのまま写した状態。ここから始める。
    stretch  お手本の脚の振りにちょうど合う歩幅を 1 とした、歩幅の大きさ。少し短くすると、脚に余裕が出る"""
    p, on = phases(), phases() <= gait.duty
    az, ay = leg(body, ref["thigh"], ref["knee"], 0)
    fz, fy = ankle_on_floor(body, ref["foot"])
    if gait.period is None:     # 振り子と同じで、脚の長さの平方根に比例させる
        gait.period = 1.10 * np.sqrt(body.length())
    if gait.stride is None:     # 着いている間に足が後ろへ流れる速さから決める
        gait.stride = -stretch * float(np.polyfit(p[on], (az - fz)[on], 1)[0])
    hip_y = float(np.mean((fy - ay)[on]))
    z0 = float(np.mean((az - fz)[on] + gait.stride * p[on]))
    return np.concatenate([fit_curve(ref[k]) for k in ("thigh", "knee", "foot")] + [[hip_y, 0, 0, z0]])


def copied(body, gait, ref):
    """比べるための「写しただけ」の歩き。すべりが一番少なくなる歩幅にする → x, 歩き方"""
    g = replace(gait, stride=None)
    return initial_guess(body, g, ref, stretch=1.0), g


def crude(body, gait, ref):
    """わざと適当に作った歩き。ももとひざをサイン波で振るだけで、足首も腰も動かさない。計算の効き目を見せる時の出発点"""
    p = 2 * np.pi * phases()
    thigh, knee = 6 + 26 * np.cos(p), 24 - 22 * np.sin(p + 0.3)
    x = initial_guess(body, gait, ref)
    x[:3 * KNOTS] = np.concatenate([fit_curve(v) for v in (thigh, knee, thigh - knee + 6)])
    x[3 * KNOTS] = 0.95 * body.length()
    return x


def solve(body, gait, weights, ref, history=None, start=None):
    """→ 解いた x, scipy の結果。gait の None だった所には、決めた値が入る。
    history に空のリストを渡すと、途中の (x, ずれの表の傾き) が1回ごとに入る。start は出発点を作る関数（無ければ、お手本を写した所から）"""
    x0 = initial_guess(body, gait, ref)
    if start is not None:
        x0 = start(body, gait, ref)
    B = [basis(phases(), d) for d in (0, 1)]
    scale = np.r_[np.full(3 * KNOTS, 5.0), np.full(4, 0.01)]    # 角度の5度と、長さの1cmを、同じくらいの動きとして扱う

    def jacobian(x, *args):
        """x を1つずつ少し動かして、ずれがどれだけ変わるかを調べた表"""
        r0, step = residuals(x, *args), 1e-6 * scale
        J = np.array([(residuals(x + d, *args) - r0) / h for d, h in zip(np.diag(step), step)]).T
        if history is not None:
            history.append((x.copy(), J))
        return J
    r = least_squares(residuals, x0, jacobian, x_scale=scale, ftol=1e-5, max_nfev=100, args=(body, gait, weights, ref, B))
    return r.x, r


# ---------------------------------------------------------------- 6. 結果を使う
def pose(x, p, body, gait):
    """時期 p の姿勢。片脚ぶんの角度と、床に置いた世界での関節の位置（p は 1 を超えてよい）"""
    p = np.asarray(p, float)
    u, q = unpack(x), p % 1.0
    a = {k: basis(q) @ u[k] for k in ("thigh", "knee", "foot")}
    a["toe"] = toe_bend(q, a["foot"], gait.duty)
    hz, hy = gait.stride * p, hip_height(q, u)
    az, ay = leg(body, a["thigh"], a["knee"], hy)
    az = az + hz
    kz, ky = hz + body.thigh * np.sin(np.radians(a["thigh"])), hy - body.thigh * np.cos(np.radians(a["thigh"]))
    heel, ball, tip = (k + [az, ay] for k in sole(body, q, a["foot"], gait.duty))
    return a, dict(hip=np.array([hz, hy]), knee=np.array([kz, ky]), ankle=np.array([az, ay]), heel=heel, ball=ball, toe=tip)


def check(x, body, gait, n=2000):
    """解く時に使った式とは別に、出来た動きそのものから測る。
    slide 着いている足の支点が、床の上で一番大きく動いた幅 / sink 靴底が床にもぐった深さ / float 着いているはずの足が浮いた高さ（mm）"""
    p = np.arange(n) / n
    a, j = pose(x, p, body, gait)
    on = p <= gait.duty
    slide = 0.0
    for name, part in (("heel", on & (a["foot"] > 0) & (p < .5 * gait.duty)), ("ball", on & (a["foot"] <= 0))):
        if part.any():
            slide = max(slide, float(np.ptp(j[name][0][part])))
    low = np.min([j[k][1] for k in ("heel", "ball", "toe")], 0)
    return dict(slide=slide * 1000, sink=float(max(0, -low.min())) * 1000, float=float(low[on].max()) * 1000,
                knee_min=float(a["knee"].min()), knee_max=float(a["knee"].max()), hip=float(np.ptp(j["hip"][1])) * 1000)


def export(x, body, gait, path, fps=60):
    """1周ぶんを JSON に書く。角度は度、長さは m。右脚は半周ずらした物"""
    n = int(round(gait.period * fps))
    p = np.arange(n) / n
    left, jl = pose(x, p, body, gait)
    right, _ = pose(x, p + 0.5, body, gait)
    r = lambda v: np.round(v, 5).tolist()
    data = dict(fps=n / gait.period, frames=n, body=asdict(body), gait=asdict(gait), hip_height=r(jl["hip"][1]),
                left={k: r(v) for k, v in left.items()}, right={k: r(v) for k, v in right.items()})
    with open(path, "w", encoding="utf8") as f:
        json.dump(data, f)


def draw(x0, gait0, x1, gait1, body, ref, folder):
    """写しただけの歩きと、解いた歩きを並べた GIF と、角度のグラフ"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    H = body.length()
    frames = 50
    fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    parts = []
    for ax, x, gait, title in ((axes[0], x0, gait0, "before: copied angles"), (axes[1], x1, gait1, "after: least squares")):
        ax.set(xlim=(-.6 * H, 2 * gait0.stride + .6 * H), ylim=(-.12 * H, 1.2 * H), title=title, aspect="equal")
        ax.axhline(0, color="#888", lw=1)
        ax.set_yticks([])
        lines = [ax.plot([], [], "-o", color=c, lw=3, ms=4)[0] for c in ("#9bb7d4", "#c8203c")]
        marks = [ax.plot([], [], ".", color=c, ms=3)[0] for c in ("#9bb7d4", "#c8203c")]
        parts.append((x, gait, lines, marks))

    def update(i):
        t = 2 * i / frames
        for x, gait, lines, marks in parts:
            for off, ln, mk in zip((.5, 0), lines, marks):
                j = pose(x, t + off, body, gait)[1]
                shift = np.array([gait.stride * off, 0])
                ln.set_data(*np.array([j[k] - shift for k in ("hip", "knee", "ankle", "heel", "ball", "toe")]).T)
                past = np.linspace(0, t, max(2, int(t * 80))) + off
                a, q = pose(x, past, body, gait)
                on = past % 1 <= gait.duty
                foot = np.where(a["foot"] > 0, q["heel"], q["ball"])[:, on]
                mk.set_data(foot[0] - shift[0], foot[1])
        return []
    FuncAnimation(fig, update, frames=frames).save(f"{folder}/walk.gif", writer=PillowWriter(fps=int(frames / 2 / gait1.period)))
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
    p = phases()
    for ax, k in zip(axes, ("thigh", "knee", "foot")):
        ax.axvspan(0, gait1.duty, color="#eef2f7")
        ax.plot(p, ref[k], "--", color="#888", label="reference")
        ax.plot(p, basis(p) @ unpack(x1)[k], color="#c8203c", label="solved")
        ax.set(title=f"{k} [deg]", xlabel="phase (shaded: foot on floor)", xlim=(0, 1))
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(f"{folder}/angles.png", dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=say("足がすべらない歩きを最小二乗法で作る", "make a slip-free walk by least squares"))
    ap.add_argument("--rig", help=say("体の寸法の JSON（Body の項目と同じ名前。単位は m）", "JSON of body sizes (same names as the fields of Body, in meters)"))
    ap.add_argument("--ref", help=say("お手本の角度の JSON（bvh_reference.py で作れる）", "JSON of reference angles (made by bvh_reference.py)"))
    ap.add_argument("--out", default="out")
    ap.add_argument("--no-draw", action="store_true", help=say("絵を描かない", "do not draw anything"))
    for k in asdict(Body()):
        ap.add_argument(f"--{k}", type=float)
    for k in asdict(Gait()):
        ap.add_argument(f"--{k}", type=float)
    a = ap.parse_args()

    size = {}
    if a.rig:
        with open(a.rig, encoding="utf8") as f:
            size = {k: v for k, v in json.load(f).items() if k in asdict(Body())}
    pick = lambda cls: {k: getattr(a, k) for k in asdict(cls()) if getattr(a, k) is not None}
    body, gait, ref = Body(**{**size, **pick(Body)}), Gait(**pick(Gait)), load_reference(a.ref)
    gait.period = gait.period or reference_period(a.ref)

    x1, r = solve(body, gait, Weights(), ref)
    x0, gait0 = copied(body, gait, ref)
    os.makedirs(a.out, exist_ok=True)
    print(say(f"解いた数字 {len(x1)} 個 / ずれ {len(r.fun)} 個 / 1周 {gait.period:.2f} 秒で {gait.stride:.2f} m 進む / 反復 {r.nfev} 回",
              f"{len(x1)} unknowns / {len(r.fun)} residuals / {gait.stride:.2f} m per {gait.period:.2f} s cycle / {r.nfev} iterations"))
    for name, x, g in ((say("写しただけ", "copied"), x0, gait0), (say("解いた後", "solved"), x1, gait)):
        c = check(x, body, g)
        print(say(f"{name}: すべり {c['slide']:.1f} mm / もぐり {c['sink']:.1f} mm / 浮き {c['float']:.1f} mm / ひざ {c['knee_min']:.0f}〜{c['knee_max']:.0f} 度 / 腰の上下 {c['hip']:.0f} mm",
                  f"{name}: slip {c['slide']:.1f} mm / sink {c['sink']:.1f} mm / gap {c['float']:.1f} mm / knee {c['knee_min']:.0f} to {c['knee_max']:.0f} deg / hip bob {c['hip']:.0f} mm"))
    export(x1, body, gait, f"{a.out}/walk.json")
    if not a.no_draw:
        draw(x0, gait0, x1, gait, body, ref, a.out)


if __name__ == "__main__":
    main()
