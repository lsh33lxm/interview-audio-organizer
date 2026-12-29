from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from model_files import DEFAULT_DIR, SHA256

RATE = 16000
CACHE_VERSION = 2
DEFAULT_MODEL = "large-v3"
TECH = "Agent、Skill、Harness、RAG、Claude Code、Codex、OpenCode、GitHub、AI Coding"
DLL_HANDLES = []


def setup_cuda() -> None:
    if os.name != "nt":
        return
    roots = [Path(p) for p in sys.path if p and Path(p).name == "site-packages"]
    dirs = [Path(os.environ["WHISPER_CUDA_LIB"])] if os.getenv("WHISPER_CUDA_LIB") else []
    for p in roots:
        dirs.extend([p / "torch/lib", p / "nvidia/cublas/bin", p / "nvidia/cudnn/bin"])
    found = [p.resolve() for p in dirs if p.is_dir()]
    for p in found:
        DLL_HANDLES.append(os.add_dll_directory(str(p)))
    os.environ["PATH"] = os.pathsep.join([*map(str, found), os.environ.get("PATH", "")])


def local_model(name: str) -> Path:
    folder = Path(name).expanduser()
    if name == DEFAULT_MODEL and all((DEFAULT_DIR / f).is_file() for f in SHA256):
        return DEFAULT_DIR
    if not folder.is_dir():
        from huggingface_hub.constants import HF_HUB_CACHE
        root = Path(HF_HUB_CACHE) / f"models--Systran--faster-whisper-{name}" / "snapshots"
        candidates = sorted(root.glob("*/model.bin"), key=lambda p: p.stat().st_mtime, reverse=True)
        folder = next((p.parent for p in candidates if all((p.parent / f).is_file()
                       for f in ("tokenizer.json", "config.json"))), folder)
    if not all((folder / f).is_file() for f in ("model.bin", "tokenizer.json", "config.json")):
        raise FileNotFoundError(f"本地未找到完整模型 {name}，可用 --model 指定本地目录。")
    return folder.resolve()


def decode_with_ffmpeg(input_file: str, sampling_rate: int = RATE) -> np.ndarray:
    if not shutil.which("ffmpeg"):
        from faster_whisper.audio import decode_audio
        try:
            return decode_audio(input_file, sampling_rate=sampling_rate)
        except TypeError as exc:
            if "metadata_errors" not in str(exc):
                raise
            raise SystemExit("PyAV 版本不兼容，请在当前 Python 环境运行 python -m pip install -r requirements.txt。") from None
        except (OSError, ValueError) as exc:
            raise SystemExit(f"音频解码失败，请检查文件和音轨：{input_file} ({type(exc).__name__})") from None
    command = ["ffmpeg", "-nostdin", "-v", "error", "-i", input_file,
               "-f", "s16le", "-ac", "1", "-ar", str(sampling_rate), "pipe:1"]
    try:
        raw = subprocess.run(command, check=True, stdout=subprocess.PIPE).stdout
    except subprocess.CalledProcessError:
        raise SystemExit(f"FFmpeg 解码失败，请检查文件和音轨：{input_file}") from None
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def timestamp(seconds: float) -> str:
    hours, remainder = divmod(max(0, round(seconds * 1000)), 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def batches(x):
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    vad = VadOptions(threshold=0.35, min_speech_duration_ms=100, min_silence_duration_ms=350,
                     speech_pad_ms=300, max_speech_duration_s=26)
    parts = []
    for part in get_speech_timestamps(x, vad):
        a, b = part["start"], part["end"]
        if parts and b - parts[-1][0] <= 28 * RATE and a - parts[-1][1] < 1.7 * RATE:
            parts[-1][1] = b
        else:
            parts.append([a, b])
    return parts


def recognize(model, x, language, prompt, review=False):
    segments, _ = model.transcribe(
        x, language=language, beam_size=5, condition_on_previous_text=False,
        temperature=0.0 if review else (0.0, 0.2, 0.4),
        initial_prompt=None if review else prompt or None,
        word_timestamps=True, hallucination_silence_threshold=2.5,
        **({"repetition_penalty": 1.08, "no_repeat_ngram_size": 8} if review else {}),
    )
    return [{"start": s.start, "end": s.end, "text": s.text.strip(),
             "score": round(s.avg_logprob, 3),
             "words": [[w.start, w.end, w.word] for w in s.words or []]}
            for s in segments if s.text.strip() and s.end > s.start]


def prompt_echo(text, terms):
    remaining = text.casefold()
    count = 0
    for term in sorted(terms, key=len, reverse=True):
        if term.casefold() in remaining:
            remaining = remaining.replace(term.casefold(), "")
            count += 1
    return count >= 3 and len(re.sub(r"[\W_]", "", remaining)) <= 2


def suspicious(rows, terms):
    text = "".join(r["text"] for r in rows)
    if not text:
        return "未识别到文字"
    if re.search(r"请不吝点赞|明镜与点点|感谢观看|谢谢大家收看|字幕由", text):
        return "疑似片尾套话"
    if re.search(r"(.{1,8}?)\1{5,}", re.sub(r"[\W_]", "", text)):
        return "连续重复"
    if len(terms) >= 3 and any(prompt_echo(r["text"], terms) for r in rows):
        return "可能复述提示词"
    if any(r["score"] < -0.95 or len(r["text"]) > max(14, (r["end"] - r["start"]) * 15)
           for r in rows):
        return "低置信或语速异常"
    return ""


def split_segment(row):
    """Split only at observed word boundaries, preserving the complete text."""
    a, b, text, words = (row[k] for k in ("start", "end", "text", "words"))
    if (b - a <= 7 and len(text) <= 43) or "".join(w[2] for w in words).strip() != text:
        return [[a, b, text]]
    parts, buf = [], ""
    for i, (_, end, word) in enumerate(words):
        buf += word
        if i + 1 == len(words) or b - end < 1 or end - a < 1.2 or len(buf) < 7:
            continue
        if words[i + 1][2][:1] in "，。？、！,.?!":
            continue
        if (buf[-1] in "。！？!?" or (buf[-1] in "，、," and len(buf) >= 15)
                or len(buf) >= 35 or end - a >= 6.8) and buf.strip():
            parts.append([a, end, buf.strip()])
            buf, a = "", end
    if buf.strip():
        parts.append([a, b, buf.strip()])
    return parts or [[row["start"], b, text]]


def write_json(path, data):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
    tmp.replace(path)


def render(doc, output, stem):
    for ext in ("txt", "srt"):
        dest = output / f"{stem}_逐字稿.{ext}"
        if dest.exists():
            raise FileExistsError(f"已有文件 {dest}，请换用新输出目录")
    lines = [f"来源　{doc['source']}（{doc['duration']:.2f} 秒）", doc["method"], ""]
    srt, prev = [], 0
    for n, (a, b, text) in enumerate(doc["rows"], 1):
        if not (prev <= a < b <= round(doc["duration"], 3) and text.strip()
                and timestamp(a) != timestamp(b) and "\n" not in text and "\r" not in text):
            raise ValueError(f"第 {n} 条字幕内容或时间无效")
        prev = b
        lines.append(f"[{timestamp(a)} - {timestamp(b)}] {text}")
        srt.extend([str(n), f"{timestamp(a)} --> {timestamp(b)}", text, ""])
    if not srt:
        raise ValueError("未识别到有效语音，检查录音、声道和分段。")
    output.mkdir(parents=True, exist_ok=True)
    for ext, body in (("txt", lines), ("srt", srt)):
        dest = output / f"{stem}_逐字稿.{ext}"
        dest.write_text("\n".join(body) + "\n", encoding="utf8")
        if dest.read_text(encoding="utf8").splitlines() != body:
            raise IOError(f"写入校验失败 {dest}")
        print(dest, flush=True)


def process(audio, output, model, args, identity, prompt, terms):
    start = perf_counter()
    x = decode_with_ffmpeg(str(audio))
    duration = len(x) / RATE
    parts = batches(x)
    if not parts:
        raise ValueError(f"{audio.name} 未检测到语音")
    key = hashlib.sha256(x.data)
    key.update(json.dumps([CACHE_VERSION, identity, args.language, prompt]).encode())
    cache = output / ".asr-cache" / key.hexdigest()[:24]
    cache.mkdir(parents=True, exist_ok=True)
    print(f"{audio.name} {duration:.1f}s / {len(parts)} 组 / {cache}", flush=True)
    rows, reviews, elapsed = [], [], []
    for n, (a, b) in enumerate(parts, 1):
        path = cache / f"{a}-{b}.json"
        if path.exists():
            data = json.loads(path.read_text(encoding="utf8"))
            timing = "缓存"
        else:
            t = perf_counter()
            first = recognize(model, x[a:b], args.language, prompt)
            reason = suspicious(first, terms)
            second = recognize(model, x[a:b], args.language, "", True) if reason else []
            data = dict(first=first, reason=reason, second=second, seconds=round(perf_counter() - t, 3))
            write_json(path, data)
            elapsed.append(data["seconds"])
            timing = f"{elapsed[-1]:.2f}s"
        print(f"[{n}/{len(parts)}] {a/RATE:.1f}–{b/RATE:.1f}s {timing} {data['reason']}", flush=True)
        chosen = data["first"]
        if data["reason"]:
            second = data["second"]
            if not suspicious(second, terms) and data["reason"] in ("未识别到文字", "连续重复", "疑似片尾套话"):
                chosen = second
            reviews.append({"start": a / RATE, "end": b / RATE, "reason": data["reason"],
                            "first": "".join(r["text"] for r in data["first"]),
                            "second": "".join(r["text"] for r in second),
                            "selected": 2 if chosen is second else 1})
        for raw in chosen:
            for s, e, text in split_segment(raw):
                left = max(round(s + a / RATE, 3), rows[-1][1] if rows else 0)
                right = round(min(b / RATE, e + a / RATE), 3)
                if left < right:
                    rows.append([left, right, text])
    method = (f"Whisper {Path(args.model).name} · {model.model.device} {model.model.compute_type} · {args.language}"
              f" · 术语提示{'开' if prompt else '关'} · {len(reviews)} 组待核")
    work = output / ".asr-work" / audio.stem
    work.mkdir(parents=True, exist_ok=True)
    doc = dict(source=audio.name, duration=duration, method=method, rows=rows)
    write_json(work / "review.json", reviews)
    write_json(work / "transcript.json", doc)
    render(doc, output, audio.stem)
    print(f"本轮 {perf_counter()-start:.2f}s，缓存 {len(parts)-len(elapsed)}/{len(parts)}，"
          f"新识别 {len(elapsed)} 组，待核 {len(reviews)} 组，工作文件 {work}", flush=True)
    if elapsed:
        print(f"新组平均 {sum(elapsed)/len(elapsed):.2f}s，中位数 {np.median(elapsed):.2f}s", flush=True)


def run(args, device, completed):
    import ctranslate2
    folder = local_model(args.model)
    if device == "cuda" and (not ctranslate2.get_cuda_device_count()
                             or "float16" not in ctranslate2.get_supported_compute_types("cuda")):
        raise RuntimeError("CUDA FP16 unavailable")
    t = perf_counter()
    print(f"正在加载 {folder.name}（{device}），首次加载可能需要几分钟……", flush=True)
    model = WhisperModel(str(folder), device=device, compute_type="float16" if device == "cuda" else "int8",
                         local_files_only=True)
    print(f"模型 {folder.name} / {model.model.device} {model.model.compute_type} / 加载 {perf_counter()-t:.2f}s",
          flush=True)
    if args.clip:
        a, b = args.clip
        x = decode_with_ffmpeg(str(args.audio[0]))
        if not 0 <= a < b <= len(x) / RATE + 0.001:
            raise ValueError("复核范围超出音频")
        for r in recognize(model, x[round(a*RATE):round(b*RATE)], args.language, "", True):
            print(timestamp(a + r["start"]), timestamp(a + r["end"]), r["text"])
        return
    terms = list(dict.fromkeys(t.strip() for t in re.split(r"[,，、]", args.terms) if t.strip()))
    prefix = "这是一场中文技术面试。" if args.tech and args.language == "zh" else ""
    prompt = prefix + "、".join(terms) + "。" if terms else ""
    identity = [str(folder), (folder / "model.bin").stat().st_mtime_ns, device, model.model.compute_type]
    for i, audio in enumerate(args.audio, 1):
        if audio in completed:
            continue
        print(f"[{i}/{len(args.audio)}] {audio.name}", flush=True)
        process(audio, args.output_dir or audio.parent, model, args, identity, prompt, terms)
        completed.add(audio)


def gpu_error(exc):
    return bool(re.search(r"cuda|cudnn|cublas|float16|nvidia", str(exc), re.I))


def main():
    parser = argparse.ArgumentParser(description="离线面试转写，默认 large-v3，优先 CUDA FP16。")
    parser.add_argument("audio", type=Path, nargs="*")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--language", default="zh")
    parser.add_argument("--terms", default="", help="用逗号分隔的术语，仅用于首轮识别")
    parser.add_argument("--tech", action="store_true", help="添加中文 Agent 技术面试术语")
    parser.add_argument("--clip", type=float, nargs=2, metavar=("START", "END"), help="按秒无提示复核，只显示文字")
    parser.add_argument("--render", type=Path, help="从校订后的 transcript.json 输出 TXT 和 SRT")
    args = parser.parse_args()
    if args.render:
        if args.audio or args.clip or not args.output_dir:
            parser.error("--render 需单独使用并指定 --output-dir")
        doc = json.loads(args.render.read_text(encoding="utf8"))
        render(doc, args.output_dir, Path(doc["source"]).stem)
        return
    if not args.audio or (args.clip and len(args.audio) != 1):
        parser.error("请提供录音，--clip 仅支持单个文件")
    paths = set()
    for audio in args.audio:
        if not audio.is_file():
            raise FileNotFoundError(audio)
        if args.clip:
            continue
        out = args.output_dir or audio.parent
        target = (out / audio.stem).resolve()
        if target in paths:
            parser.error("同名录音请分别指定不同输出目录")
        paths.add(target)
        if any((out / f"{audio.stem}_逐字稿.{ext}").exists() for ext in ("srt", "txt")):
            parser.error(f"{audio.name} 已有逐字稿，请用 --output-dir 指定新目录，避免覆盖")
    if args.tech:
        args.terms = TECH + "、" + args.terms
    completed = set()
    if args.device == "cpu":
        run(args, args.device, completed)
        return
    try:
        run(args, "cuda", completed)
        return
    except (RuntimeError, OSError, ValueError) as exc:
        if not gpu_error(exc):
            raise
        if args.device == "cuda":
            parser.error(f"GPU 不可用：{exc}。检查显卡驱动、cuBLAS 和 cuDNN，或使用 --device cpu。")
        print(f"GPU 不可用，改为同模型 CPU INT8（{exc}）", flush=True)
    run(args, "cpu", completed)


if __name__ == "__main__":
    setup_cuda()
    os.environ["HF_HUB_OFFLINE"] = "1"

from faster_whisper import WhisperModel

if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        raise SystemExit(str(exc)) from None
