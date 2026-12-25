"""モデルを渡すと、その体に合わせて歩かせる（ここが入口）。使い方は HELP"""
import importlib.util
import os
import subprocess
import sys

from common import say

HELP = say("""walk.py  モデルを渡すと、その体に合わせて歩かせる

    python walk.py model.pmx            # MMD のモデル → model_walk.vmd
    python walk.py model.vrm            # .glb / .vrm   → model_walk.glb
    python walk.py model.pmx --video    # 計算の様子の動画 model_walk.mp4 も作る

足りない部品（numpy など）があれば、入れてよいか聞いてから入れる。--yes を付けると聞かない。
ほかの指定は、そのまま walk_on_mmd.py / walk_on_glb.py へ渡る（--ref, --cycles, --period, --stride など）。
""", """walk.py  Give it a model, and it makes a walk that fits that body

    python walk.py model.pmx            # MMD model    -> model_walk.vmd
    python walk.py model.vrm            # .glb / .vrm  -> model_walk.glb
    python walk.py model.pmx --video    # also makes a video of the calculation, model_walk.mp4

If packages such as numpy are missing, it asks before installing them. Add --yes to skip the question.
Other options go straight to walk_on_mmd.py / walk_on_glb.py (--ref, --cycles, --period, --stride and so on).
""")

NEED = {"numpy": "numpy", "scipy": "scipy", "matplotlib": "matplotlib", "PIL": "pillow", "imageio_ffmpeg": "imageio-ffmpeg"}
VIDEO_ONLY = {"--credit": 1, "--title": 1, "--lang": 1, "--jobs": 1}
SHARED = {"--ref": 1, "--period": 1, "--stride": 1}


def prepare(video, yes):
    """足りない部品を調べて、入れる"""
    import shutil
    skip = set() if video else {"matplotlib", "PIL", "imageio_ffmpeg"}
    if shutil.which("ffmpeg"):
        skip.add("imageio_ffmpeg")
    lack = [pip for name, pip in NEED.items() if name not in skip and importlib.util.find_spec(name) is None]
    if not lack:
        return
    print(say("足りない部品:", "Missing packages:"), ", ".join(lack), flush=True)
    if not yes:
        try:
            yes = input(say("今から入れますか？ [Y/n] ", "Install them now? [Y/n] ")).strip().lower() in ("", "y", "yes")
        except EOFError:
            yes = False
    command = [sys.executable, "-m", "pip", "install", *lack]
    if not yes:
        raise SystemExit(say("次の命令で入れてください:", "Install them with:") + "  python -m pip install " + " ".join(lack))
    if subprocess.call(command):
        raise SystemExit(say("部品を入れられませんでした", "Could not install the packages"))
    importlib.invalidate_caches()


def main():
    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help"):
        raise SystemExit(HELP)
    if sys.version_info < (3, 9):
        raise SystemExit(say("Python 3.9 以上が要ります", "Python 3.9 or newer is required"))
    video, yes = "--video" in args, "--yes" in args
    model, rest = args[0], [k for k in args[1:] if k not in ("--video", "--yes")]
    if not os.path.isfile(model):
        raise SystemExit(say("ファイルがありません: ", "File not found: ") + model)
    kind = os.path.splitext(model)[1].lower()
    if kind not in (".pmx", ".pmd", ".glb", ".vrm"):
        raise SystemExit(say("使えるのは .pmx .pmd .glb .vrm です", "Supported files: .pmx .pmd .glb .vrm"))
    prepare(video, yes)
    here = os.path.dirname(os.path.abspath(__file__))
    walk, film, i = [], [], 0
    while i < len(rest):                    # 動画だけの指定と、歩きの指定を分ける
        n = VIDEO_ONLY.get(rest[i])
        part = rest[i:i + 1 + (n or 0)]
        if n is None and i + 1 < len(rest) and not rest[i + 1].startswith("--"):
            part = rest[i:i + 2]
        if rest[i] in VIDEO_ONLY or rest[i] in SHARED:
            film += part
        if rest[i] not in VIDEO_ONLY:
            walk += part
        i += len(part)
    run = lambda file, more: subprocess.call([sys.executable, os.path.join(here, file), model, *more])
    code = run("walk_on_mmd.py" if kind in (".pmx", ".pmd") else "walk_on_glb.py", walk)
    if not code and video:
        code = run("walk_video.py", film)
    raise SystemExit(code)


if __name__ == "__main__":
    main()
