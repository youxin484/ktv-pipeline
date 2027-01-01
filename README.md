# KTV Pipeline / 本地逐字高亮字幕工作流

MIT licensed source code. Use locally owned or otherwise authorized media and text. No songs, lyric datasets, personal credentials, private bridge, or model checkpoints are distributed in this release.

## 功能

- MMS_FA CTC 强制对齐，多语种、字级时间轴；局部窗口异常时稳定回退。
- Whisper/stable-ts 音频识别、Demucs 人声提取为可选模型流程；ASS 双轨交替、滚动、双语及日语注音，使用 FFmpeg 渲染。
- 时长限制（默认 900 秒）、质量校验、缓存管理、批处理；可选发布接口默认不上传。
- 新增 `--timings` 已有时间轴入口，无语音模型、联网、上传需求，生成 ASS、LRC、JSON 及可选视频。
- 独立 FIFO 队列示例，不依赖任何个人 QQ 桥接环境。

## 安装

Python 3.12/3.13 x64；FFmpeg/ffprobe（含 libass 与 libx264）放在 PATH，或自行设置 FFMPEG_BIN/FFPROBE_BIN。
Windows NVIDIA 环境可以执行 `powershell -NoProfile -File setup_windows.ps1`。只安装工具与依赖，不自动下载第三方微调 checkpoint；CPU 环境请按 PyTorch 官方方式安装成对的 torch==2.8.0 与 torchaudio==2.8.0，再安装 requirements.txt。
模型下载可消耗数 GB；模型授权与本项目 MIT 源码许可相互独立。参见 PORTABLE_SETUP.md 与 training/README.md。

## 快速开始：已有时间轴（无需模型）

```sh
python ktv_pipeline.py --timings examples/supplied_cues.json --ass-only --outdir output
```

或提供有权使用的本地视频：

```sh
python ktv_pipeline.py --timings examples/supplied_cues.json --video my_video.mp4 --video-encoder x264 --outdir output
```

JSON 包含 duration_s 与 entries，每条 entry 含 text、start、end、chars（每字一个 [start,end] 秒区间）、可选 trans，按时间单调排列且不得越界。此功能**只渲染给定时码**，不是自动识别。

## 实际自动对齐

准备自己的视频及 UTF-8 逐行文本（或已获授权的歌词／LRC）：

```sh
python ktv_pipeline.py --video my_video.mp4 --lyrics my_text.txt --language zh --aligner-ckpt baseline --asr-device cpu --offline-text --ass-only --outdir output
```

这是完整流水线入口，可能需要本地/按需下载的 MMS_FA、Whisper 与 Demucs 权重，及 FFmpeg。首次运行需考虑依赖、模型许可证及下载体积。--offline-text 禁用文本 LLM，不保证所有外部媒体搜索和模型下载都禁用。只处理本地文件时显式提供 --video 和 --lyrics；不要使用他人的媒体或歌词链接。

只对自己授权的单人声原始 WAV 运行真实强制对齐核心：

```sh
python examples/align_local_wav.py my_voice.wav my_text.txt --language zh --outdir output
```

默认 baseline MMS_FA，CPU 单线程，不使用已有时码，不调用 Whisper、网络检索或上传；首次模型缓存缺失时会停止，不自动联网。请先通过官方 TorchAudio 方式自行获取适用权重。该入口适用于已知文本与干声，不承诺无人工复核下复杂混音皆准确。检查字级 JSON、ASS 和 LRC。

## 批处理与集成

`python auto_ktv.py --help` 查看已有选择、时长限制、批处理、授权文件和可选人审发布路径。--upload 仅在你已获得完整发布权且明确选择时使用。示例 local_queue.py 使用单工作者 FIFO、本地视频及文本、全程以参数列表启动，不包含账号群组或密钥。任何凭据应放私有环境变量或 .env（不要提交）。

## 测试与限制

`python -m pytest -q`。演示使用原创普通话合成语音，非音乐；真实 MMS_FA baseline 对 14.218s、25字/3句的语音CPU单线程 18.144s，ASS 100% 结构验收通过。结构验收不保证每字听感完美；输入质量、语言和伴奏影响对齐。该实测不是下载、歌声分离或自动转写性能测试。

## English

Local KTV word-level sweep subtitle workflow. Bring your own authorized media and text. The model-free supplied-timing workflow exports validated ASS, LRC and a JSON timeline; the local WAV example runs real MMS_FA forced alignment against known text. FFmpeg renders optional video. Existing multilingual ASR, CTC, fallback, batch, and opt-in upload features remain available. No media, personal credentials, model weights, or private bot configurations are bundled. Review the separate terms of every dependency, model, and dataset before using or distributing them.
