"""本地配音入口：逐句生成、支持断点续做、合并 WAV 并导出 MP3。

示例：
    .venv\\Scripts\\python.exe dub.py --text-file input.txt --voice voices\\me.wav --name demo
    .venv\\Scripts\\python.exe dub.py --text-file input.txt --redo 2,5 --name demo

说明：序号从 1 开始；不加 --redo 时，已经生成的句子会直接复用。
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
import wave
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("USE_MODELSCOPE", "false")


def split_sentences(line: str) -> list[str]:
    """按中文/英文句末标点拆句，保留引号和原文标点。"""
    line = line.strip()
    if not line:
        return []

    sentences: list[str] = []
    start = 0
    i = 0
    ending = set("。！？!?；;…")
    closing = set("”’」』）)]}》〉")

    while i < len(line):
        if line[i] in ending:
            i += 1
            while i < len(line) and line[i] in ending:
                i += 1
            while i < len(line) and line[i] in closing:
                i += 1
            piece = line[start:i].strip()
            if piece:
                sentences.append(piece)
            start = i
            continue
        i += 1

    tail = line[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences


def load_jobs(text: str) -> list[dict]:
    """每个非空行视为一个段落；段内再按句末标点拆分。"""
    jobs: list[dict] = []
    paragraph = 0
    for raw_line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = raw_line.strip()
        if not line:
            continue
        paragraph += 1
        sentences = split_sentences(line)
        for index, sentence in enumerate(sentences):
            jobs.append(
                {
                    "index": len(jobs) + 1,
                    "paragraph": paragraph,
                    "paragraph_last": index == len(sentences) - 1,
                    "text": sentence,
                }
            )
    return jobs


def read_wav(path: Path) -> tuple[wave._wave_params, bytes]:
    with wave.open(str(path), "rb") as wf:
        params = wf.getparams()
        frames = wf.readframes(wf.getnframes())
    return params, frames


def write_wav(path: Path, params: wave._wave_params, frames: bytes) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(params.nchannels)
        wf.setsampwidth(params.sampwidth)
        wf.setframerate(params.framerate)
        wf.writeframes(frames)


def silence_bytes(seconds: float, params: wave._wave_params) -> bytes:
    frame_count = max(0, int(round(params.framerate * seconds)))
    return b"\x00" * (frame_count * params.nchannels * params.sampwidth)


def export_mp3(wav_path: Path, mp3_path: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        print("未找到 ffmpeg，已保留 WAV；如需 MP3，请安装 ffmpeg。")
        return
    subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(wav_path),
            "-codec:a",
            "libmp3lame",
            "-b:a",
            "192k",
            str(mp3_path),
        ],
        check=True,
    )


def parse_redo(value: str | None) -> set[int]:
    if not value:
        return set()
    result: set[int] = set()
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_text, end_text = part.split("-", 1)
            start, end = int(start_text), int(end_text)
            result.update(range(min(start, end), max(start, end) + 1))
        else:
            result.add(int(part))
    return result


def emotion_vector(tts, name: str | None):
    if not name or name == "none":
        return None
    # 顺序：高兴、愤怒、悲伤、恐惧、反感、低落、惊讶、自然。
    index = {"happy": 0, "angry": 1, "sad": 2, "afraid": 3, "surprised": 6, "calm": 7}[name]
    vector = [0.0] * 8
    vector[index] = 1.0
    return tts.normalize_emo_vec(vector, apply_bias=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="IndexTTS 本地逐句配音")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", help="直接输入要配音的文本")
    source.add_argument("--text-file", help="UTF-8 编码的文案文件")
    parser.add_argument("--voice", help="参考音频路径；默认查找 voices/reference.wav")
    parser.add_argument("--name", help="任务名，例如 episode01；默认使用时间戳")
    parser.add_argument("--output-root", default="outputs", help="输出根目录")
    parser.add_argument("--redo", help="重新生成指定句子序号，例如 2,5 或 2-4；序号从 1 开始")
    parser.add_argument("--force", action="store_true", help="重新生成全部句子")
    parser.add_argument("--seed", type=int, default=20261212, help="随机种子；换一个种子可获得不同读法")
    parser.add_argument("--rate", type=float, default=1.0, help="语速：1.0 正常，1.1 稍快，0.9 稍慢")
    parser.add_argument("--gap", type=float, default=0.28, help="同段落句间停顿秒数")
    parser.add_argument("--paragraph-gap", type=float, default=0.65, help="段落之间的停顿秒数")
    parser.add_argument(
        "--emotion",
        choices=["none", "happy", "angry", "sad", "afraid", "surprised", "calm"],
        default="none",
        help="可选情绪强度；不是所有句子都适合额外情绪，默认不加",
    )
    args = parser.parse_args()

    if not 0.5 <= args.rate <= 2.0:
        parser.error("--rate 建议在 0.5 到 2.0 之间")

    if args.text_file:
        text_path = Path(args.text_file).expanduser()
        if not text_path.is_absolute():
            text_path = Path.cwd() / text_path
        text = text_path.read_text(encoding="utf-8-sig")
    else:
        text = args.text

    jobs = load_jobs(text or "")
    if not jobs:
        parser.error("文案为空")

    if args.voice:
        voice = Path(args.voice).expanduser()
        if not voice.is_absolute():
            voice = Path.cwd() / voice
    else:
        voice = ROOT / "voices" / "reference.wav"
    if not voice.is_file():
        parser.error(f"参考音频不存在：{voice}")

    name = args.name or datetime.now().strftime("dub-%Y%m%d-%H%M%S")
    if not re.fullmatch(r"[A-Za-z0-9_\-\u4e00-\u9fff]+", name):
        parser.error("任务名只能包含中文、字母、数字、下划线和短横线")

    output_root = Path(args.output_root).expanduser()
    if not output_root.is_absolute():
        output_root = Path.cwd() / output_root
    final_wav = output_root / f"{name}.wav"
    final_mp3 = output_root / f"{name}.mp3"
    job_dir = output_root / f"{name}_segments"
    job_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = job_dir / "manifest.json"

    redo = parse_redo(args.redo)
    unknown = sorted(i for i in redo if i < 1 or i > len(jobs))
    if unknown:
        parser.error(f"--redo 中有不存在的句子序号：{unknown}；本篇共 {len(jobs)} 句")

    previous: dict = {}
    if manifest_path.is_file():
        try:
            previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            print("旧任务记录无法读取，将重新生成全部句子。")

    voice_signature = f"{voice.stat().st_size}:{voice.stat().st_mtime_ns}"
    current_settings = {
        "voice": str(voice),
        "voice_signature": voice_signature,
        "seed": args.seed,
        "rate": args.rate,
        "emotion": args.emotion,
    }
    same_settings = bool(previous) and all(
        key in previous and previous.get(key) == value
        for key, value in current_settings.items()
    )
    if previous and not same_settings:
        print("参考音频或生成设置已变化，本次将重新生成全部句子。")
    old_texts = {
        item.get("index"): item.get("text")
        for item in previous.get("segments", [])
        if isinstance(item, dict)
    } if same_settings else {}

    pending: list[dict] = []
    for job in jobs:
        index = job["index"]
        segment_path = job_dir / f"{index:04d}.wav"
        should_generate = (
            args.force
            or not same_settings
            or index in redo
            or not segment_path.is_file()
            or old_texts.get(index) != job["text"]
        )
        if should_generate:
            pending.append(job)

    print(f"文案共 {len(jobs)} 句，参考音频：{voice}")
    print(f"本次需要生成 {len(pending)} 句，复用 {len(jobs) - len(pending)} 句。")
    total_start = time.perf_counter()
    torch = None
    tts = None
    emo_vector = None
    duration_factor = 1.0 / args.rate

    if pending:
        print("正在加载本地模型，第一次加载通常需要几十秒……", flush=True)
        import torch as torch_module
        from indextts.infer_v2_5 import IndexTTS2

        torch = torch_module
        torch.manual_seed(args.seed)
        random.seed(args.seed)
        tts = IndexTTS2(
            cfg_path=str(ROOT / "checkpoints" / "config.yaml"),
            model_dir=str(ROOT / "checkpoints"),
            use_bf16=True,
            use_cuda_kernel=False,
            use_deepspeed=False,
            use_qwen_emo=False,
        )
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        emo_vector = emotion_vector(tts, args.emotion)

    for job in jobs:
        index = job["index"]
        segment_path = job_dir / f"{index:04d}.wav"
        if job not in pending:
            print(f"[{index}/{len(jobs)}] 复用已有音频：{segment_path.name}", flush=True)
            continue

        seed = args.seed + index - 1
        torch.manual_seed(seed)
        random.seed(seed)
        print(f"[{index}/{len(jobs)}] 生成：{job['text']}", flush=True)
        started = time.perf_counter()
        result = tts.infer(
            spk_audio_prompt=str(voice),
            text=job["text"],
            output_path=str(segment_path),
            lang="ZH",
            emo_vector=emo_vector,
            interval_silence=120,
            verbose=False,
            max_text_tokens_per_segment=100,
            duration_factor=duration_factor,
        )
        if result is None or not segment_path.is_file() or segment_path.stat().st_size < 1000:
            raise RuntimeError(f"第 {index} 句没有生成有效音频；修正后可重新运行同一命令续做。")
        print(f"[{index}/{len(jobs)}] 完成，用时 {time.perf_counter() - started:.1f} 秒", flush=True)

    print("正在合并句子……", flush=True)
    merged_params: wave._wave_params | None = None
    frames_parts: list[bytes] = []
    for position, job in enumerate(jobs):
        segment_path = job_dir / f"{job['index']:04d}.wav"
        params, frames = read_wav(segment_path)
        if merged_params is None:
            merged_params = params
        elif (params.nchannels, params.sampwidth, params.framerate) != (
            merged_params.nchannels,
            merged_params.sampwidth,
            merged_params.framerate,
        ):
            raise RuntimeError(f"第 {job['index']} 句的 WAV 格式不一致，无法直接合并。")

        frames_parts.append(frames)
        if position < len(jobs) - 1:
            gap = args.paragraph_gap if job["paragraph_last"] else args.gap
            frames_parts.append(silence_bytes(gap, params))

    assert merged_params is not None
    final_wav.parent.mkdir(parents=True, exist_ok=True)
    write_wav(final_wav, merged_params, b"".join(frames_parts))

    manifest = {
        "name": name,
        **current_settings,
        "text": text,
        "sample_rate": merged_params.framerate,
        "segments": jobs,
        "wav": str(final_wav),
        "mp3": str(final_mp3),
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    export_mp3(final_wav, final_mp3)

    _, final_frames = read_wav(final_wav)
    duration = len(final_frames) / (
        merged_params.framerate * merged_params.nchannels * merged_params.sampwidth
    )
    if torch is not None and torch.cuda.is_available():
        peak_vram = torch.cuda.max_memory_allocated() / 1024**3
        print(f"显存峰值：{peak_vram:.2f} GB")
    print(f"合并完成：{duration:.1f} 秒，总用时 {time.perf_counter() - total_start:.1f} 秒")
    print(f"WAV：{final_wav}")
    if final_mp3.is_file():
        print(f"MP3：{final_mp3}")
    print(f"分句文件：{job_dir}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except subprocess.CalledProcessError as exc:
        print(f"ffmpeg 导出失败：{exc}", file=sys.stderr)
        raise SystemExit(1)
    except Exception as exc:
        print(f"配音失败：{exc!r}", file=sys.stderr)
        raise SystemExit(1)
