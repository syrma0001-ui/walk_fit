"""画面に出す言葉を選ぶ。日本語のPCなら日本語、ほかは英語（環境変数 WALK_FIT_LANG に ja か en を入れると、それを使う）"""
import os
import sys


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
