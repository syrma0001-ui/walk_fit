"""walk.py  モデルを渡すと、その体に合わせて歩かせる（ここが入口）

    python walk.py model.pmx            # MMD のモデル → model_walk.vmd
    python walk.py model.vrm            # .glb / .vrm   → model_walk.glb
    python walk.py model.pmx --video    # 計算の様子の動画 model_walk.mp4 も作る

足りない部品（numpy など）があれば、入れてよいか聞いてから入れる。--yes を付けると聞かない。
ほかの指定は、そのまま walk_on_mmd.py / walk_on_glb.py へ渡る（--ref, --cycles, --period, --stride など）。
"""
import importlib.util
import os
import subprocess
import sys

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
    print("足りない部品 / missing packages:", ", ".join(lack), flush=True)
    if not yes:
        try:
            yes = input("今から入れますか / install now? [Y/n] ").strip().lower() in ("", "y", "yes")
        except EOFError:
            yes = False
    command = [sys.executable, "-m", "pip", "install", *lack]
    if not yes:
        raise SystemExit("次の命令で入れてください / run:  python -m pip install " + " ".join(lack))
    if subprocess.call(command):
        raise SystemExit("部品を入れられませんでした / install failed")
    importlib.invalidate_caches()


def main():
    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help"):
        raise SystemExit(__doc__)
    if sys.version_info < (3, 9):
        raise SystemExit("Python 3.9 以上が要ります / Python 3.9 or newer is required")
    video, yes = "--video" in args, "--yes" in args
    model, rest = args[0], [k for k in args[1:] if k not in ("--video", "--yes")]
    if not os.path.isfile(model):
        raise SystemExit(f"ファイルがありません / file not found: {model}")
    kind = os.path.splitext(model)[1].lower()
    if kind not in (".pmx", ".pmd", ".glb", ".vrm"):
        raise SystemExit("使えるのは .pmx .pmd .glb .vrm です / supported: .pmx .pmd .glb .vrm")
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
