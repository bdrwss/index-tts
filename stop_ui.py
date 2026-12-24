"""只停止当前 voice-studio 项目的 IndexTTS 配音服务。

不会根据端口结束其他软件，也不会删除配音文件。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def find_targets(pid: int | None = None):
    import psutil

    root = ROOT.resolve()
    targets = []
    for process in psutil.process_iter(["pid", "name", "exe", "cmdline", "cwd"]):
        try:
            info = process.info
            if pid is not None and info["pid"] != pid:
                continue

            name = (info.get("name") or "").lower()
            if name not in {"python.exe", "pythonw.exe"}:
                continue

            cmdline = info.get("cmdline") or []
            command = " ".join(str(part) for part in cmdline)
            if "launch_ui.py" not in command and "webui.py" not in command:
                continue

            exe = info.get("exe")
            cwd = info.get("cwd")
            exe_in_project = False
            if exe:
                try:
                    Path(exe).resolve().relative_to(root)
                    exe_in_project = True
                except ValueError:
                    pass
            command_in_project = str(root) in command
            cwd_in_project = False
            if cwd:
                try:
                    cwd_in_project = Path(cwd).resolve() == root
                except OSError:
                    pass

            if exe_in_project or command_in_project or cwd_in_project:
                targets.append(process)
        except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
            continue
    return targets


def stop_processes(targets) -> tuple[int, int]:
    import psutil

    if not targets:
        return 0, 0

    for process in targets:
        try:
            print(f"正在停止 PID {process.pid} ...", flush=True)
            process.terminate()
        except psutil.NoSuchProcess:
            pass
        except psutil.AccessDenied:
            print(f"PID {process.pid} 无权限结束，请在任务管理器中结束该 Python 进程。")

    gone, alive = psutil.wait_procs(targets, timeout=8)
    for process in alive:
        try:
            print(f"PID {process.pid} 未正常退出，尝试强制结束 ...", flush=True)
            process.kill()
        except psutil.NoSuchProcess:
            pass
        except psutil.AccessDenied:
            print(f"PID {process.pid} 仍无权限结束。")
    if alive:
        psutil.wait_procs(alive, timeout=3)

    stopped = 0
    remaining = 0
    for process in targets:
        if process.is_running():
            remaining += 1
        else:
            stopped += 1
    return stopped, remaining


def pause_if_console() -> None:
    if sys.stdin is not None and sys.stdin.isatty():
        try:
            input("\n按回车键关闭此窗口……")
        except EOFError:
            pass


def main() -> int:
    parser = argparse.ArgumentParser(description="停止本项目的本地配音服务")
    parser.add_argument("--dry-run", action="store_true", help="只列出进程，不结束")
    parser.add_argument("--pid", type=int, help="只处理指定 PID（仍必须匹配本项目）")
    args = parser.parse_args()

    print("=" * 56)
    print("IndexTTS 本地配音 - 停止服务")
    print(f"项目目录：{ROOT}")
    print("=" * 56)

    targets = find_targets(args.pid)
    if not targets:
        print("没有找到正在运行的配音服务，可能已经停止。")
        print("配音输出文件不会被删除。")
        pause_if_console()
        return 0

    print(f"找到 {len(targets)} 个相关进程：")
    for process in targets:
        try:
            print(f"- PID {process.pid}")
        except Exception:
            pass

    if args.dry_run:
        print("--dry-run：仅检查，没有结束进程。")
        return 0

    stopped, remaining = stop_processes(targets)
    if remaining:
        print(f"\n已停止 {stopped} 个进程，仍有 {remaining} 个进程未结束。")
        print("可再次双击本脚本；若仍失败，请用任务管理器结束对应 Python 进程。")
        pause_if_console()
        return 1

    print(f"\n已停止 {stopped} 个配音进程，模型显存已释放。")
    print("现在可以关闭浏览器里的配音标签页；已生成的音频不会被删除。")
    pause_if_console()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"\n停止失败：{exc!r}", file=sys.stderr)
        pause_if_console()
        raise SystemExit(1)
