"""どのプログラムも、numpy より先に読む物。計算に使うスレッドの数と、画面に出す言葉を決める

言葉は、日本語のPCなら日本語、ほかは英語。環境変数 WALK_FIT_LANG に ja か en を入れると、それを使う。
"""
import argparse
import os
import sys

# 行列が小さいので、スレッドを増やしても速くならない。PCが混んでいる時は、取り合いになって何十倍も遅くなる
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "2")


def japanese():
    chosen = os.environ.get("WALK_FIT_LANG")
    if chosen:
        return chosen.lower().startswith("ja")
    if sys.platform == "win32":
        import ctypes
        return ctypes.windll.kernel32.GetUserDefaultUILanguage() & 0x3FF == 0x11
    return next((v for v in map(os.environ.get, ("LC_ALL", "LC_MESSAGES", "LANG")) if v), "").startswith("ja")


JA = japanese()
for _stream in (sys.stdout, sys.stderr):        # 骨の名前などの字が出せない画面でも、止まらないようにする
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(errors="replace")


def say(ja, en):
    return ja if JA else en


def positive_int(value):
    """argparse の型：周数やフレームレートには正の整数が必要。"""
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError(say("正の整数を指定してください", "must be a positive integer"))
    return number
