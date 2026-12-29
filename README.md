# 面试录音转文字，怎样把 53 分钟的对话整理成一份问答稿？

[![从声音波形到面试官与候选人的问答](docs/cover.svg)](https://lsh33lxm.github.io/interview-audio-organizer/)

**Interview Audio Organizer** 是一个给 Codex、Claude Code 等具备本地文件和终端权限的 Agent 使用的面试转写 Skill。它用 faster-whisper 在本机识别中文录音，再由 Agent 整理追问、回答和反问。支持 NVIDIA GPU 和 CPU，无需购买语音识别 API。

[阅读实测文章与复制指令](https://lsh33lxm.github.io/interview-audio-organizer/) · [查看 Skill](SKILL.md) · [下载模型](#models) · [English overview](#english)

## 复制这一句给 Agent

先把录音放在 Agent 可访问的本机工作区，指明文件路径或选中文件。把下面这句话发给能执行本地命令的 Agent。初次运行需要联网准备环境和约 3.09 GB 模型，安装工具和读写文件受所在客户端权限限制。

```text
请读取 https://github.com/lsh33lxm/interview-audio-organizer 的 SKILL.md，在本机按说明准备依赖和 Whisper large-v3（缺少时下载并校验），用 GPU 优先转写我提供的面试录音，复核疑点，分清面试官、我的回答和反问，交付问答稿、问题清单、精炼总结、TXT 和 SRT，未经我同意不要上传音频或逐字稿。
```

已安装后，直接说「用 $interview-audio-organizer 整理这场面试，按之前的问答格式输出」。也可以只要求逐字稿。若使用云端 Agent，读取内容可能随上下文传给服务商。**敏感录音请提供本机路径，勿上传附件。要求文字也离线时，请使用本地 Agent，或只运行转写脚本。**

## 我为什么要把提问和反问拆开

我回看面试录音时，最常找的是两个地方。面试官在哪一句追问了细节？我问团队日常工作时，对方具体怎么回答？一份每几秒换一行的字幕很适合回听，想弄清一段对话的来龙去脉时，常常要翻好几屏。

下例为虚构示范，仓库不含真实录音、面试文本或个人履历。

> **面试官提问**　为什么把重复请求写入同一条记录？两次请求同时到达呢？
>
> **我的回答**　客户端重试时可能重复创建任务，所以我为每次提交生成唯一标识。并发写入的情况我当时还没测过。
>
> **我的提问**　你们上线前怎么测这一类问题？
>
> **面试官的回答**　我们会让两个请求同时到达，检查最终只生成了一条任务记录。

这段里最重要的四个字是「还没测过」。整理时把面试官的方案写进候选人的回答，就会改变事实。为此，Skill 要求保留追问、限定条件和暂时答不上来的地方，把事后建议放进单独的复盘。

| 想做什么 | 打开哪份文件 | 生成方 |
|---|---|---|
| 按主题复盘整场对话 | 面试问答.md | Agent |
| 隐藏答案自己练习 | 总问题清单.md | Agent |
| 找证据、风险和复述版本 | 精炼总结.md | Agent |
| 回听原话和不确定的专名 | 逐字稿.txt | 本地 Python |
| 在播放器里对齐原音 | 逐字稿.srt | 本地 Python |

## Whisper large-v3 在 RTX 4060 上比 CPU 快多少？

我用同一台 Windows 11 专业版笔记本、同一份完整多语种 large-v3、同三段中文面试录音做了一次预热后计时。处理器为 **AMD Ryzen 9 7940HX（16 核 32 线程）**，显卡为 **NVIDIA GeForce RTX 4060 Laptop GPU（8 GB）**。两端都使用 beam size 5、中文技术词提示和词级时间戳。

| 音频 | GPU · CUDA FP16 | CPU · INT8（int8_float32） |
|---|---:|---:|
| 20.91 秒 | 2.23 秒 | 15.19 秒 |
| 24.26 秒 | 2.49 秒 | 23.15 秒 |
| 25.24 秒 | 2.02 秒 | 18.43 秒 |
| **70.41 秒合计** | **6.74 秒** | **56.78 秒** |
| 模型加载，单独计时 | 14.03 秒 | 17.39 秒 |

按未舍入数值，56.776 ÷ 6.743 ≈ **8.4 倍**。三段直接送入识别器，计时不含加载、预热、音频解码和后续整理。两端计算精度不同，各跑一轮，文字输出有差异。这个比值仅描述本机这两套配置的速度，不能推算识别准确率。

**整场实测**　53 分 32 秒录音，GPU 处理 136 组，首次无缓存用时 **10 分 11 秒**，约每分钟录音 11.4 秒。计时包含解码、分段、8 组自动复查和初稿导出，另计加载 10.48 秒。平均每组 4.43 秒，中位数 1.89 秒。未计后续人工判断或 Agent 写作，也没有这场录音的 CPU 对照。短样本的速度不能直接套在整场上。

## 哪些地方最容易听错？

这次整场测试中，五个不到两秒的片段被识别成一长串技术词。去掉提示词再转，结果只剩短应答或空白。也有真实对话会连说好几个工具名，因此脚本把可疑片段的两版文字都留下，交给 Agent 核对。

1. FFmpeg 解码为 16 kHz 单声道。用语音活动检测切分，合并到约 28 秒以内，每组独立识别、缓存。
2. 检测异常重复、疑似广告、词表回声和低置信片段。查看输出目录中的 `.asr-work/<录音名>/review.json`，必要时截取相邻语境再转。
3. 按真实词边界切字幕，逐场检查开头、结尾、长空白、技术名词和数字。角色由上下文推断，未使用声纹分离。多人抢话、专名和指标需回听确认。

<a id="setup"></a>
## 如何安装和运行

需要 Git、Python 3.10+、系统 FFmpeg（`ffmpeg -version` 可用）。实测环境为 Python 3.13.12、faster-whisper 1.2.1、CTranslate2 4.9.5。以下示例使用 PowerShell，先在录音所在目录执行。也可把仓库克隆到支持的 Agent 的 skills 目录中长期复用。

```powershell
git clone https://github.com/lsh33lxm/interview-audio-organizer.git
Set-Location interview-audio-organizer
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
ffmpeg -version
```

macOS / Linux 可用 `python3 -m venv .venv`，将后续命令的 `& $py` 换成 `.venv/bin/python`。本项目实测平台为 Windows。NVIDIA 加速需要可用驱动、CUDA 12 的 cuBLAS 和 cuDNN 9，参见 [faster-whisper 安装说明](https://github.com/SYSTRAN/faster-whisper#gpu)。Windows 可用 `WHISPER_CUDA_LIB` 指向可信的 DLL 目录。Apple Silicon 不使用 CUDA，默认走 CPU。

<a id="models"></a>
## 语音识别模型下载 · 国内 / 国际

使用 [Systran/faster-whisper-large-v3](https://huggingface.co/Systran/faster-whisper-large-v3/tree/edaa852ec7e145841d8ffdb056a99866b5f0a478) 的 CTranslate2 版。已有完整 Hugging Face 缓存可直接运行。以下两条任选其一，下载到用户缓存目录，支持按服务器能力续传，验证五个 SHA-256 后才启用。仓库只含链接、校验值和下载工具。

```powershell
# 国内可选 · HF Mirror 第三方镜像
& $py scripts/model_files.py --download cn
# 国际 · Hugging Face
& $py scripts/model_files.py --download hf
```

也可手动下载同一行内全部五个文件到同一个目录。镜像可能暂时不可用，先用 `& $py scripts/model_files.py --dir "../模型"` 校验，再把 `--model "../模型"` 传给转写脚本。

- **国内镜像**　[config.json](https://hf-mirror.com/Systran/faster-whisper-large-v3/resolve/edaa852ec7e145841d8ffdb056a99866b5f0a478/config.json) · [preprocessor_config.json](https://hf-mirror.com/Systran/faster-whisper-large-v3/resolve/edaa852ec7e145841d8ffdb056a99866b5f0a478/preprocessor_config.json) · [tokenizer.json](https://hf-mirror.com/Systran/faster-whisper-large-v3/resolve/edaa852ec7e145841d8ffdb056a99866b5f0a478/tokenizer.json) · [vocabulary.json](https://hf-mirror.com/Systran/faster-whisper-large-v3/resolve/edaa852ec7e145841d8ffdb056a99866b5f0a478/vocabulary.json) · [model.bin](https://hf-mirror.com/Systran/faster-whisper-large-v3/resolve/edaa852ec7e145841d8ffdb056a99866b5f0a478/model.bin)
- **国际源**　[config.json](https://huggingface.co/Systran/faster-whisper-large-v3/resolve/edaa852ec7e145841d8ffdb056a99866b5f0a478/config.json) · [preprocessor_config.json](https://huggingface.co/Systran/faster-whisper-large-v3/resolve/edaa852ec7e145841d8ffdb056a99866b5f0a478/preprocessor_config.json) · [tokenizer.json](https://huggingface.co/Systran/faster-whisper-large-v3/resolve/edaa852ec7e145841d8ffdb056a99866b5f0a478/tokenizer.json) · [vocabulary.json](https://huggingface.co/Systran/faster-whisper-large-v3/resolve/edaa852ec7e145841d8ffdb056a99866b5f0a478/vocabulary.json) · [model.bin](https://huggingface.co/Systran/faster-whisper-large-v3/resolve/edaa852ec7e145841d8ffdb056a99866b5f0a478/model.bin)

权重 model.bin 的 SHA-256 为 `69f74147e3334731bc3a76048724833325d2ec74642fb52620eda87352e3d4f1`。完整清单见 [model_files.py](scripts/model_files.py)。模型和依赖分别遵循上游条款。

## 本机转写命令

```powershell
& $py -X utf8 scripts/transcribe_local.py "../面试.wav" --output-dir "../复盘"
```

- 多场可连续传多个文件路径，复用一次模型加载。默认优先 CUDA FP16，GPU 不可用时尝试 CPU INT8，查看日志确认。指定 `--device cuda` 或 `--device cpu` 可锁定设备。
- 中文 Agent 开发面试可加 `--tech`，其他领域用 `--terms "术语一,术语二"`。支持 FFmpeg 能解码的 WAV、MP3、M4A 等格式。
- 只复核第 90 到 115 秒可用 `& $py -X utf8 scripts/transcribe_local.py "../面试.wav" --clip 90 115`。命令仅在终端显示复查文本。
- 录音、输出、`.asr-work`、`.asr-cache` 都可能含隐私。仅在本机保存，通读 [SKILL.md](SKILL.md) 了解校订和交付步骤。

<a id="english"></a>
## English overview

Interview Audio Organizer is a local Mandarin interview transcription skill for coding agents. It uses faster-whisper large-v3 with NVIDIA CUDA FP16 or CPU INT8, exports timestamped TXT and SRT, and guides an agent to create a speaker-aware Q&A, question list and recap. Speaker roles are inferred from context. A cloud agent may process the transcript remotely. Use a local agent for a fully offline workflow. See [the article](https://lsh33lxm.github.io/interview-audio-organizer/) and [agent instructions](SKILL.md).
