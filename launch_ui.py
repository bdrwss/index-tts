"""双击启动 IndexTTS 本地配音界面。

只监听 127.0.0.1，不向局域网或公网开放。
"""

from __future__ import annotations

import os
import runpy
import socket
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)

# 模型已完整下载，启动时不尝试访问外网。
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["USE_MODELSCOPE"] = "false"
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
os.environ["HF_HUB_CACHE"] = str(ROOT / "checkpoints" / "hf_cache")


def is_port_available(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def is_indextts_page(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=2) as response:
            body = response.read(20000).decode("utf-8", errors="ignore")
            return response.status == 200 and "IndexTTS" in body
    except Exception:
        return False


def choose_port() -> tuple[int, bool]:
    """返回 (端口, 是否已有 IndexTTS 在运行)。"""
    for port in range(7860, 7871):
        url = f"http://127.0.0.1:{port}"
        if is_indextts_page(url):
            return port, True
        if is_port_available(port):
            return port, False
    raise RuntimeError("7860～7870 端口都被占用，请关闭多余程序后重试。")


def open_when_ready(url: str) -> None:
    # 模型加载需要时间；网页可访问后再打开浏览器。
    for _ in range(360):
        if is_indextts_page(url):
            print(f"\n配音界面已就绪：{url}")
            webbrowser.open(url)
            return
        time.sleep(1)
    print("\n浏览器没有自动打开。请等待模型加载完成后，手动访问：" + url)


def main() -> int:
    python_exe = ROOT / ".venv" / "Scripts" / "python.exe"
    if not python_exe.is_file():
        raise RuntimeError(f"找不到独立 Python 环境：{python_exe}")

    required = [
        ROOT / "checkpoints" / "config.yaml",
        ROOT / "checkpoints" / "gpt.pth",
        ROOT / "checkpoints" / "s2mel.pth",
        ROOT / "checkpoints" / "codec.pth",
        ROOT / "checkpoints" / "hf_cache" / "w2v-bert-2.0" / "model.safetensors",
        ROOT / "checkpoints" / "hf_cache" / "bigvgan" / "bigvgan_generator.pt",
    ]
    missing = [str(path.relative_to(ROOT)) for path in required if not path.is_file()]
    if missing:
        raise RuntimeError("模型文件不完整，缺少：\n- " + "\n- ".join(missing))

    auto_open = "--no-browser" not in sys.argv[1:]
    port, already_running = choose_port()
    url = f"http://127.0.0.1:{port}"
    if already_running:
        print(f"配音界面已经在运行：{url}")
        if auto_open:
            webbrowser.open(url)
        return 0

    print("=" * 64)
    print("IndexTTS 本地配音")
    print(f"界面地址：{url}")
    print("正在加载模型，首次通常需要几十秒，请稍候……")
    print("这个黑色窗口要保留；关闭窗口即可停止配音服务。")
    print("=" * 64, flush=True)

    if auto_open:
        threading.Thread(target=open_when_ready, args=(url,), daemon=True).start()

    # 在当前进程中运行官方 WebUI，关闭控制台时也会停止服务。
    sys.argv = [
        str(ROOT / "webui.py"),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--model_dir",
        str(ROOT / "checkpoints"),
        "--version",
        "2.5",
    ]
    runpy.run_path(str(ROOT / "webui.py"), run_name="__main__")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\n配音服务已停止。")
        raise SystemExit(0)
    except Exception as exc:
        print("\n启动失败：", exc, file=sys.stderr)
        if sys.stdin is not None and sys.stdin.isatty():
            input("按回车键关闭窗口……")
        raise SystemExit(1)
