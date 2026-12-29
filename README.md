# 面试录音转文字，自动整理成问答稿

[一键复制指令](https://lsh33lxm.github.io/interview-audio-organizer/#use) · [查看问答示例](https://lsh33lxm.github.io/interview-audio-organizer/#result) · [Skill 说明](SKILL.md)

把下面这句话粘贴到能执行本机命令的 Codex 或 Claude Code，**在末尾加上录音路径**，发送即可。

```text
请按 https://github.com/lsh33lxm/interview-audio-organizer 的 SKILL.md 在本机准备环境和模型，优先用 GPU 转写面试，分清提问、回答和反问，输出问答稿、问题清单、精炼总结、TXT 和 SRT。录音路径：
```

首次使用由 Agent 准备环境，自动下载并校验 Whisper large-v3（约 3.09 GB）。已有完整模型可直接复用。国内下载慢时，补一句「用 HF Mirror 第三方镜像下载模型」。

**你会得到**一份区分面试官提问、我的回答和反问的 Markdown 问答稿，另附问题清单、精炼总结、逐字稿 TXT 和字幕 SRT。

录音在本机转写。云端 Agent 整理时可能把文字发给服务商，敏感内容请用本地 Agent。角色按语义判断，专名或多人抢话建议回听确认。

## 转写要多久？

一场 **53 分 32 秒** 的面试，GPU 转写用时 **10 分 11 秒**，含分段、自动复查和初稿导出，不含模型加载和 Agent 整理。

| 同一组 70.41 秒录音 | 预热后识别耗时 |
|---|---:|
| NVIDIA RTX 4060 Laptop 8 GB · FP16 | 6.74 秒 |
| AMD Ryzen 9 7940HX · INT8 | 56.78 秒 |

两端计算精度不同，短样本仅供参考。[查看测试方法](https://lsh33lxm.github.io/interview-audio-organizer/#speed)

<a id="setup"></a>
## 手动安装（可选）

<details>
<summary>展开环境准备步骤</summary>

需要 Git 和 Python（推荐 3.12）。没有系统 FFmpeg 时自动用随依赖安装的 PyAV 解码。在录音目录打开 PowerShell。

```powershell
git clone https://github.com/lsh33lxm/interview-audio-organizer.git
Set-Location interview-audio-organizer
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py -m pip check
```

macOS / Linux 用 `python3 -m venv .venv`，将 `& $py` 换成 `.venv/bin/python`。NVIDIA 加速需要驱动、CUDA 12 的 cuBLAS 和 cuDNN 9，见 [GPU 安装说明](https://github.com/SYSTRAN/faster-whisper#gpu)。Windows 可用 `WHISPER_CUDA_LIB` 指向可信的 DLL 目录。没有 CUDA 时可用 CPU。

</details>

<a id="models"></a>
### 模型下载

在上一步的 PowerShell 中**任选一条**。脚本自动下载并校验整个模型。已有完整缓存可跳过。下载中断时最多尝试三次，仍未完成可换另一条命令续传。

国内 · HF Mirror（第三方镜像）

```powershell
& $py scripts/model_files.py --download cn
```

国际 · Hugging Face

```powershell
& $py scripts/model_files.py --download hf
```

### 本地转写

```powershell
& $py -X utf8 scripts/transcribe_local.py "../面试.wav" --output-dir "../复盘"
```

脚本生成 TXT 和 SRT。需要三份 Markdown 时，让 Agent 按 [SKILL.md](SKILL.md) 整理。支持 WAV、MP3、M4A 等格式。

<details>
<summary>用 Docker 隔离运行（可选）</summary>

在仓库根目录运行。Docker Desktop 使用 Linux 容器，以下为 PowerShell 示例。把录音放到仓库旁边的「录音」目录，修改命令中的文件名。

```powershell
# 有 NVIDIA GPU 且 Docker 支持显卡时使用 gpu，没有则改成 cpu
$device = "gpu"
docker build --target $device -t iao-check:$device .
docker run --rm -v iao-whisper-models:/root/.cache/interview-audio-organizer iao-check:$device python scripts/model_files.py --download hf
```

首次下载可把 `hf` 改成 `cn`。此后只需运行下面的转写命令。复用上面的 `$device`，或在新终端中重新指定它。模型冷启动可能需要几分钟，多场录音一起传入可共用一次加载。

```powershell
$gpuArgs = @()
if ($device -eq "gpu") { $gpuArgs = @("--gpus","all") }
docker run --rm --network none @gpuArgs -v iao-whisper-models:/root/.cache/interview-audio-organizer:ro -v "${PWD}/../录音:/input:ro" -v "${PWD}/../复盘:/output" iao-check:$device python scripts/transcribe_local.py "/input/面试.wav" --output-dir /output
```

模型和输入目录只读，结果写到宿主机「复盘」目录。转写阶段禁用容器网络。让宿主机的 Agent 读取输出目录中的文字，按 Skill 完成三份 Markdown。Docker 卷与本机 Python 的模型缓存彼此独立。

</details>

<details>
<summary>批量转写、设备选择和复查</summary>

- 多场录音可连续传入多个路径，共用一次模型加载。
- 默认优先 GPU，指定 `--device cuda` 或 `--device cpu` 可锁定设备。
- Agent 技术面试可加 `--tech`。其他领域可用 `--terms "术语一,术语二"`。
- 加 `--clip 90 115` 单独复查第 90 至 115 秒。使用其他本地模型目录可指定 `--model "../模型"`。
- 输出、`.asr-work` 和 `.asr-cache` 都可能含隐私，请妥善保存。模型来源与校验值见 [下载脚本](scripts/model_files.py)。

</details>

## English overview

Interview Audio Organizer uses faster-whisper large-v3 to transcribe Mandarin interviews locally on GPU or CPU. It exports TXT and SRT. An agent follows [SKILL.md](SKILL.md) to produce a Q&A, question list and recap. Use a local agent to keep transcripts offline.
