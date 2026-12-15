# ktv-pipeline — Local Zero-Token KTV Word-Level Sweep Subtitle Pipeline / 全本地零 Token KTV 逐字扫色字幕流水线

[![CI](https://github.com/youxin484/ktv-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/youxin484/ktv-pipeline/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![HuggingFace Model](https://img.shields.io/badge/%F0%9F%A4%97%20HuggingFace-xin33468%2Fsong--mms--aligner-yellow)](https://huggingface.co/xin33468/song-mms-aligner)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)

[English Documentation](#english-documentation) | [中文文档](#中文文档) | [Changelog](CHANGELOG.md)

### Pipeline Architecture / 流水线架构概览

```mermaid
flowchart LR
    IN["Input Source (Song / URL / Audio / Lyrics)"] --> MV["Offline MV Picker & Bili yt-dlp Guard"]
    MV --> DEMUX["Demucs 16kHz Vocal Separation"]
    DEMUX --> FUNNEL["5-Tier 0-Token Lyrics Funnel (manual / LRCLIB / NetEase / CC-Desc / Qwen3-ASR)"]
    FUNNEL --> BREAKER["ASR Gibberish Breaker & Bilingual Split"]
    BREAKER --> ROUTE{"Language Router"}
    ROUTE -->|"ja"| V5["song-mms-v5-ja.pt (JA Specialist)"]
    ROUTE -->|"zh / en / default"| V4["song-mms-v4.pt (Trilingual Base)"]
    V5 --> DSP["7-Stage Guardrails + F0/Harmonic Tail Extension"]
    V4 --> DSP
    DSP --> ASS["Dual-Track ASS + Ruby + Optional Trans Sub-Track"]
    ASS --> OUT["FFmpeg NVENC/x264 MP4 + Safe Cache Pruning"]
```

---

## English Documentation

### Quick Links
- **GitHub Code Repository**: [https://github.com/youxin484/ktv-pipeline](https://github.com/youxin484/ktv-pipeline)
- **HuggingFace Model Weights**: [https://huggingface.co/xin33468/song-mms-aligner](https://huggingface.co/xin33468/song-mms-aligner)
- **Rendered KTV Demos (Bilibili)**: [https://space.bilibili.com/3747573389070018](https://space.bilibili.com/3747573389070018)
- **Author's Bilibili**: [https://space.bilibili.com/26684524](https://space.bilibili.com/26684524)

### Overview & Key Highlights

**ktv-pipeline** is a fully local, zero-token-capable end-to-end Karaoke (KTV) `\kf` word/character-level sweep subtitle pipeline for **Chinese (`zh`), Japanese (`ja`, with automatic furigana ruby), and English (`en`)** music videos. Give it a song name, video URL, or local video file to automatically produce a burned-in 1080p KTV MP4, cover frame, and reusable `.ass` subtitle file.

- **Zero-Token End-to-End (`--offline-text`)**: 0 external LLM API calls. Offline heuristic MV scoring (strict title/artist relevance gate + heavy rejection of `slowed / reverb / echo / nightcore / 8d / bass boosted / sped up / pitched / 1 hour / 10 hours / loop / karaoke` edits + Bilibili `Referer`/desktop UA/cookie HTTP 403/567 protection), local Demucs vocal separation, local dual-head MMS_FA forced alignment, deterministic 7-stage timeline guardrails, and FFmpeg NVENC/x264 rendering.
- **Dual-Head Singing-Voice Aligner + Automatic Language Routing (`v5-ja` / `v4`)**:
  - `language == "ja"` → automatically routes to Japanese specialist **`models/song-mms-v5-ja.pt`** (Clean JA line-end MAE `223.48 → 206.85 ms`, absP95 `1533.2 → 1264.5 ms`; 5 real Japanese MVs mean confidence `0.4993 → 0.5233`, 0 warnings / 0 fallbacks).
  - `zh` / `en` / other / fallback → automatically routes to trilingual base **`models/song-mms-v4.pt`** (locked 3,568-clip Stress equal-weight MAE `120.59 ms`, 8 real cross-lingual MVs 0 warnings / 0 fallbacks).
  - Explicit `--aligner-ckpt <path|baseline>` always overrides auto-routing.
- **F0 / Harmonic Sustained Vocal Tail Extension (Enabled by Default, `--no-tail-extend` to Disable)**:
  - Zero-training DSP post-processing on Demucs 16kHz mono vocals that rescues sustained notes cut early by `boundary_head`. Tracks frame RMS + 80–880 Hz normalized autocorrelation harmonicity + pitch continuity, strictly bounded by `next_start - 0.08s` and `<= 2.5s`, rejecting breath noise and diffuse reverb. Verified on 8 real MVs (415 lines): `0 → 0` warnings while recovering up to `+0.96s` of genuine sustained vibrato tails.
- **Optional `--bilingual` Dual-Track Subtitles (Off by Default)**:
  - When enabled (`--bilingual`), pairs NetEase `tlyric.lyric` by timestamp or extracts parallel translations from LRCLIB / video CC without ever feeding translation text into the acoustic aligner. Renders a clean, non-overlapping static `Trans` sub-track below `KTV_DOWN` (clear of main lyrics & Japanese Ruby) and logs `bilingual_enabled` / `bilingual_lines_count` in `meta.json`.
- **5-Tier Zero-Token Lyrics Funnel & Pure-ASR Gibberish Circuit Breaker**:
  1. **`manual`** (`--lyrics`): user-supplied UTF-8 plain text or LRC file;
  2. **`lrclib`** (Tier 2a): structured/fuzzy LRCLIB lookup with secondary `Artist - Title` extraction from video title/channel;
  3. **`netease`** (Tier 2b): public NetEase Cloud Music search & original-language `lrc.lyric` (plus `tlyric.lyric` when `--bilingual` is set; no login cookies required);
  4. **`video_cc` / `video_desc`** (Tier 3): creator-uploaded soft CC subtitles or description lyrics verified by 2-gram acoustic overlap;
  5. **`qwen3_asr` → `asr`** (Tier 4/5): local `Qwen/Qwen3-ASR-1.7B` on Demucs vocal stems with graceful Whisper fallback and a pure-ASR gibberish circuit breaker (records explicit `abort_reason` in `work/meta.json` before aborting, while preserving normal multilingual mixed singing).
- **Safe Automatic Cache Recycling (`--prune-cache`)**:
  - Configurable LRU/TTL cleanup via `KTV_CACHE_TTL_DAYS` (default `14` days) and `KTV_CACHE_MAX_GB` (default `20` GB), plus standalone `python auto_ktv.py --prune-cache`. Hard-protected against ever touching rendered outputs (`*_KTV.mp4`, `*.ass`, `meta.json`), credentials, or `models/`.
- **Quality & CI**: **`349 passed`** automated unit tests (`pytest -q`) with GitHub Actions CPU CI on `ubuntu-latest` (Python 3.12), MIT License for code ([LICENSE](LICENSE)), `CC BY-NC-SA 4.0` for pretrained weights on HuggingFace.

### Quick Start (English)

```powershell
# 1. Install .venv + PyTorch CUDA 12.8 + locked dependencies and download v4 / v5-ja weights from HuggingFace
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\setup_windows.ps1 -DownloadModels

# Or download pretrained weights directly with Python:
.\.venv\Scripts\python.exe -c "from huggingface_hub import hf_hub_download; [hf_hub_download('xin33468/song-mms-aligner', f, local_dir='models') for f in ('song-mms-v4.pt', 'song-mms-v5-ja.pt')]"

# 2. Run zero-token KTV generation (automatic ja -> v5-ja, zh/en -> v4 routing)
.\.venv\Scripts\python.exe auto_ktv.py "米津玄師 - KICK BACK" --offline-text
.\.venv\Scripts\python.exe auto_ktv.py "周杰伦 - 晴天" --offline-text
.\.venv\Scripts\python.exe auto_ktv.py "Michael Jackson - Thriller" --offline-text --ass-only

# Optional: enable bilingual Trans sub-track, disable F0 tail extension, or prune expired/excess cache
.\.venv\Scripts\python.exe auto_ktv.py "YOASOBI - アイドル" --offline-text --bilingual
.\.venv\Scripts\python.exe auto_ktv.py "米津玄師 - KICK BACK" --offline-text --no-tail-extend
.\.venv\Scripts\python.exe auto_ktv.py --prune-cache

# 3. Verify installation & run full unit test suite (349 tests)
.\.venv\Scripts\python.exe -m pytest -q
```

---

## 中文文档

### 快捷链接
- **GitHub 代码仓库**：[https://github.com/youxin484/ktv-pipeline](https://github.com/youxin484/ktv-pipeline)
- **HuggingFace 模型权重**：[https://huggingface.co/xin33468/song-mms-aligner](https://huggingface.co/xin33468/song-mms-aligner)
- **KTV 成品投稿平台（B站）**：[https://space.bilibili.com/3747573389070018](https://space.bilibili.com/3747573389070018)
- **作者 B站主页**：[https://space.bilibili.com/26684524](https://space.bilibili.com/26684524)

输入**一个歌名**、**视频链接**或**本地视频**，全自动产出：

1. 官方 MV（`yt-dlp` 离线相关性评分选片下载，强降权/拒收混响、变速、Nightcore、8D、1 Hour/Loop 等二创魔改版；B 站链接自动附 `Referer` / 桌面 UA / 本地 Cookie 防 403/567）
2. **逐字双色扫色字幕**（`\kf` 卡拉OK 效果，Demucs 分离人声 + 双头 MMS_FA 强制对齐 + F0 谐波拖音安全延展）
3. 压制好的成品 `output/<歌名>_KTV.mp4` + 封面 `output/<歌名>_cover.jpg`（支持可选 `--bilingual` 独立 `Trans` 双语副轨）
4. 可选：频道防重 + 质量门禁 + 错峰定时自动投稿到 B 站（`biliup`），以及 `--prune-cache` 缓存安全回收

> **默认双行版式**使用 `alternating`，上下轨轮流扫色并强制保障同轨 0 重叠。日语汉字上方自动生成假名注音，可用 `--bilingual` 在下行下方独立渲染无扫字 `Trans` 译文副轨，或用 `--mode roll` 启用倒计时。

> **零 Token / 成本控制铁律**：`--offline-text` 模式全程 **0 次外部大模型 API 调用**；时间轴、毫秒数、`.ass` 全部由本地开源模型 + 确定性 Python 计算。开启在线润色时每首歌也硬性封顶最多 2 次 `deepseek-chat` 调用（`ApiBudget(2)`）。

---

## 一键拉取开源对齐权重（HuggingFace）

微调权重托管在 HuggingFace 仓库 **`xin33468/song-mms-aligner`**（可通过环境变量 `KTV_HF_REPO` 覆盖镜像/自建仓库）：

| 权重文件 | 定位 | 大小 | SHA256 |
|---|---|---:|---|
| `models/song-mms-v4.pt` | 全语种默认底座（`zh` / `en` / 通用回退） | 1,203.59 MB | `7A6A7DFFC04CF7152AB892B7C0071F75967B11A193D61DCC0F916B251A88ABFC` |
| `models/song-mms-v5-ja.pt` | 日语专精权重（`language == "ja"` 自动路由） | 1,203.59 MB | `84169465D06CCED27BAF6D9933A079B5D9A91747A209671C57B3DED97D28A8F0` |

### 方式 A：通过 `setup_windows.ps1` 一键装机并拉取权重

```powershell
# 自动安装 .venv + PyTorch CUDA 12.8 + 依赖，并在缺失时自动从 HuggingFace 下载 v4 / v5-ja 权重
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\setup_windows.ps1 -DownloadModels

# 如需指定镜像或自定义仓库：
$env:KTV_HF_REPO = "xin33468/song-mms-aligner"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\setup_windows.ps1 -DownloadModels
```

### 方式 B：用 Python 直接下载到 `models/`

```powershell
.\.venv\Scripts\python.exe -c "from huggingface_hub import hf_hub_download; [hf_hub_download('xin33468/song-mms-aligner', f, local_dir='models') for f in ('song-mms-v4.pt', 'song-mms-v5-ja.pt')]"
```

---

## 五顺位零 Token 歌词漏斗（Lyrics Funnel）

为最大化真实原词命中率并避免乱码与双语叠字，流水线按严格优先级依次获取歌词：

1. **`manual`（显式 `--lyrics`）**：用户提供的本地 UTF-8 纯文本或 LRC 文件；
2. **`lrclib`（顺位 2a）**：LRCLIB 结构化/模糊查词（支持从视频标题/频道二次反推歌手与歌名）；
3. **`netease`（顺位 2b）**：网易云音乐公开查词与原词轨 `lrc.lyric`（无需登录 Cookie，严格校验歌名/歌手重合度与时长误差，自动拒收伴奏/`纯音乐，请欣赏` 并清洗 `作词/作曲/编曲` 头部）；
4. **`video_cc` / `video_desc`（顺位 3）**：原视频创作者软 CC 字幕（严禁自动字幕与异语种翻译轨）或简介歌词段（2-gram 声学重合度核验，过滤职员表与 CD 曲目表）；
5. **`qwen3_asr` → `asr`（顺位 4/5）**：前 4 级均未命中时，先释放显存再调用本地 `Qwen/Qwen3-ASR-1.7B`（放在 `models/Qwen3-ASR-1.7B` 或通过 `KTV_QWEN3_ASR_DIR` 指定，按人声能量切分 `<= 25s` 乐句并锁定主唱语种防翻译漂移，完后立刻释放显存）对 Demucs 干声听写；本地未配置权重时优雅回退 Whisper（`asr`），并由火星文熔断器拦住不可用乱码。

> `lrclib`、`netease`、`video_cc`、`video_desc` 均统一经过双语翻译行清洗（同时间戳双语去重 + 交替/整段翻译过滤，同时保留 J-Pop 零星英文副歌）。自动投稿门禁允许真实歌词源（`lrclib` / `netease` / `manual` / `video_cc` / `video_desc`）在 `mms_fa` + `0` 告警时排期外发，默认拦截纯听写稿（`asr` / `qwen3_asr`）。

---

## 默认对齐模型与语种自动路由（`v4` + `v5-ja`）

默认全语种底座继续采用 `models/song-mms-v4.pt`（`training/runs/song-mms-v4b/best.pt`），并为日语新增专精权重 `models/song-mms-v5-ja.pt`（`training/runs/song-mms-v5-ja/best.pt`，Epoch 2）。未显式传入 `--aligner-ckpt` 时：
- 识别或指定为日语（`language == "ja"`）且 `models/song-mms-v5-ja.pt` 存在时，自动优先路由到 `models/song-mms-v5-ja.pt`；
- 中/英文（`zh` / `en`）、其他语种或 `v5-ja` 缺失时，自动回退到 **`v4 → v3.5 → v3 → v2 → 原版 MMS_FA`**；
- 显式传入 `--aligner-ckpt` 时始终尊重用户指定的权重（或 `baseline`）。

### 全语种底座 `models/song-mms-v4.pt`

v4 从 `models/song-mms-v3.pt` 热启动，在三向歌曲零重叠数据集 `data_v4`（包含全部 100/100 首 PJS `pjs-manual-labels/v2` 手校假名拍标注，共 145 条切片）上训练 6 轮，采用干净开发集真实边界 MAE（`dev_boundary_mae_ms`）选模与早停，保留 `v3_dual_head` 结构与默认 Echo Gate `-12 dB` 相对门限。发布权重取自 `training/runs/song-mms-v4b/best.pt`（Epoch 6）。本地保留 `models/song-mms-v3.5.pt`、`models/song-mms-v3.pt`、`models/song-mms-v2.pt` 作为回退备选。

在 GTSinger 和 NUS-48E 锁定的 **3,568 条**独立测试片段上（固定压力种子 `seed=42`），压力集三语四边界等权 MAE 从 **121.49 降至 120.59 ms**（历史最佳，四类总体边界与日语全部四边界全面改进，日语压力句尾 absP95 由 **1422.6 降至 1323.3 ms**，减少 99.3 ms）；干净集 11/12 项边界持平或更优（等权 MAE `105.36 → 106.57 ms`，中位数保持 `20.14 ms`）。下表按已配对边界汇总，单位为 ms，左侧为 v3.5，右侧为 v4。

| 条件 | 语种 | 句首 | 句尾 | 词首 | 词尾 |
|---|---|---:|---:|---:|---:|
| 干净 | 总体 | 46.64 → 46.57 | 57.51 → 60.07 | 91.12 → 90.86 | 98.35 → 98.73 |
| 压力 | 总体 | 49.70 → 49.18 | 89.48 → 88.84 | 102.62 → 101.78 | 118.49 → 118.19 |
| 压力 | 日语 | 110.38 → 108.01 | 235.76 → 232.87 | 298.23 → 296.13 | 344.87 → 343.67 |

在 8 首真实缓存 MV 实测矩阵（覆盖日语慢板、日语快摇滚、高速 Vocaloid、英语放克/流行及中文歌曲）中，v4 与 v3.5 均实现 100% `mms_fa` 对齐、`0` 时间轴告警与 `0` 局部回退；v4 平均置信度由 **0.5116 升至 0.5142**，低置信度句（`<0.25`）由 **81 降至 77**，触发平滑句由 **64 降至 58**。

### 日语专精权重 `models/song-mms-v5-ja.pt`

v5-ja 基于 `data_v5`（在 `data_v4` 基础上新增 Ofuton-P 46 曲 / 406 切片、OnikuKurumi 56 曲 / 512 切片与 NamineRitsu 130 曲 / 3,747 切片）的 `train_ja80`（80% 日语 + 10% 中文 + 10% 英文混语回放，总计 6,723 条）从 `v4` 热启动，并在 991 条纯日语 `dev_ja` 上按 `dev_boundary_mae` 选中 **Epoch 2（`203.79 ms`）**。
- 在锁定 3,568 条测试集上，日语干净句尾 MAE 由 **223.48 降至 206.85 ms**（`-16.63 ms`，absP95 由 **1533.2 降至 1264.5 ms**），日语压力句首由 **108.01 降至 99.15 ms**（`-8.86 ms`），中文基本持平；因英文干净句尾略退化（32.30 → 41.58 ms）故不覆盖全语种默认权重，而是专用于日语自动路由。
- 在 5 首真实缓存日语 MV（《星と僕らと》《一番の宝物》《ライトダンス》《KICK BACK》《テレパシ》）实测中，全部 `0` 告警/`0` 回退，5 首平均置信度由 **0.4993 升至 0.5233**（《テレパシ》由 `0.2930` 升至 `0.3744`，《KICK BACK》由 `0.3040` 升至 `0.3350`），低置信句 `<0.25` 由 **54 降至 47**。

七阶段时间轴依次处理干声证据、分段对齐、防漂移重对齐、塌缩修复、扫色平滑、**F0 谐波长拖音安全延展**、全曲体检和 ASS 渲染。渲染支持随画幅调整画布、按字组定位假名注音与可选 `--bilingual` 独立 `Trans` 译文副轨，同轨尾字最多留黄 150 ms。

当前仍需留意强电音、背景人声采样和日语快速唱段。完整分语种评测、8 首真 MV 矩阵、Echo Gate 扫描与七阶段细节见[训练与评测文档](training/README.md)。

## 日常调用

```powershell
python auto_ktv.py "米津玄師 Lemon"
python auto_ktv.py --batch songs.txt
python auto_ktv.py "YOASOBI アイドル" --video "media/Idol.mp4" --ass-only --offline-text
```

歌单每行一首歌。MCP 客户端可调用 `run_ktv_workflow`，参数示例为 `{"song_query":"YOASOBI アイドル","language":"ja"}`。默认生成压制成品，`--ass-only` 或 `"ass_only":true` 只生成并校验 ASS。

## 1. Windows 安装与迁移

按[迁移指南](PORTABLE_SETUP.md)复制项目、`bin\` 和 `models\`。使用 PowerShell 运行装机脚本，安装锁定依赖并自动验收。

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\setup_windows.ps1
.\.venv\Scripts\python.exe ktv_pipeline.py --self-test
```

离线压制自检会在 `output\self_test\` 生成两个版式的 ASS、MP4 和一张截图。

## 2. 配置

未显式指定 `--aligner-ckpt` 时按语种自动路由：日语（`ja`）优先加载 `models/song-mms-v5-ja.pt`，中/英及其他语种（或 `v5-ja` 缺失时）依次查找 `models/song-mms-v4.pt`、`models/song-mms-v3.5.pt`、`models/song-mms-v3.pt` 和 `models/song-mms-v2.pt`，均缺失时使用原版 MMS_FA。可用 `--aligner-ckpt <路径>` 强制指定权重，或用 `--aligner-ckpt baseline` 选择原版。原始对齐、局部修复窗口和最终字级时间可在 `work/entries_debug.json` 查看，全曲体检告警保存在 `work/meta.json` 的 `timeline_warnings` 字段。

首次对齐会下载约 1.2 GiB 的 MMS_FA 权重。Windows 已验证 PyTorch / TorchAudio 2.8.0+cu128，由 `setup_windows.ps1` 安装。CUDA 显存不足时先回退 CPU，遇到不支持的语种或 MMS_FA 失败时使用 `stable-ts` 并打印原因。歌词和下载缓存须匹配标准化歌名，缺少歌名标识的旧缓存会重新获取。已有本地原片可直接传 `--video`。

装机脚本会安装 pytest。可用 `.\.venv\Scripts\python.exe -m pytest -q` 重跑全量测试（当前 **`349 passed`**，GitHub Actions CPU CI 自动验收）。

| 环境变量 | 必需 | 说明 |
|---|---|---|
| `DEEPSEEK_API_KEY` | 选歌/改词时需要 | <https://platform.deepseek.com/> 申请；`--offline-text` 模式不需要 |
| `KTV_HF_REPO` | 可选 | 对齐权重 HuggingFace 仓库（默认 `xin33468/song-mms-aligner`） |
| `KTV_QWEN3_ASR_DIR` | 可选 | 本地 `Qwen3-ASR-1.7B` 目录（默认 `models/Qwen3-ASR-1.7B`，缺失时自动回退 Whisper） |
| `KTV_BILI_LEDGER_PATH` | 可选 | B 站频道防重缓存/台账路径（默认 `.ktv_cache/bilibili_uploaded.json`） |
| `KTV_CACHE_TTL_DAYS` | 可选 | 下载缓存与中间临时目录过期天数（默认 `14`，设 `0` 关闭 TTL） |
| `KTV_CACHE_MAX_GB` | 可选 | 下载缓存 LRU 容量上限 GB（默认 `20`，设 `0` 关闭上限回收） |
| `BILIUP_BIN` | 可选 | 项目 `bin\` 缺少上传器时，可指定备用路径 |
| `BILIUP_COOKIE` | 可选 | 等价于 `--biliup-cookie` |

```bat
setx DEEPSEEK_API_KEY sk-xxxxxxxx
:: 重新开一个命令行窗口才生效
```

B 站登录（只做一次，扫码）：

```bat
.\bin\biliup.exe -u cookies.json login
```

扫码成功后会写入 `cookies.json`（`biliup` 会打印保存位置）。之后 `--upload` 直接复用 cookie，不用再登录。

---

## 3. 用法

### 最省事：双击 `run.bat`

- 直接双击 → 提示输入歌名或视频路径；**直接回车** → 只跑自检（不联网、不花钱）
- 输入歌名 → 自动搜索官方 MV 并出片，命令行里**追加了 `--upload`**，即出片后直接投稿；不想上传就用下面的命令行自己拼参数
- 把视频文件**拖到 `run.bat` 图标上** → 第一个参数是本地文件，程序自动按 `--video` 处理
- 想带参数：`run.bat "歌名" --offline-text` 之类会被**原样转发**给 Python

`run.bat` 自己找 Python，顺序是：`.venv\Scripts\python.exe` → `%LOCALAPPDATA%\Programs\Python\Python3*` → `%ProgramFiles%\Python3*` → PATH 上的 `python`，找到后先跑一次 `--version` 确认能执行（Windows 自带的 `python.exe` 常是应用商店占位符，跑起来直接报 9009）。

### 命令行

第一个位置参数写歌名 = 搜官方 MV；写一个**已存在的媒体文件路径** = 自动当成 `--video`（拖拽进来的路径同样适用）：

```bat
:: 路径直接放第一个参数，等价于 --video
python ktv_pipeline.py media\song.mp4

:: 歌名（需要 DEEPSEEK_API_KEY，2 次调用）
python ktv_pipeline.py "夜に駆ける"

:: 本地视频（不需要搜索，仍会调用 1 次改歌词）
python ktv_pipeline.py --video media\song.mp4

:: 完全零调用：只用 ASR 原文 + 自动标题，一分钱不花
python ktv_pipeline.py --video media\song.mp4 --offline-text

:: 出片并上传（官方 MV 会填转载来源）
python ktv_pipeline.py "夜に駆ける" --upload

:: 只看上传命令，不真上传
python ktv_pipeline.py --video media\song.mp4 --dry-run-upload
```

常用参数：

| 参数 | 默认 | 作用 |
|---|---|---|
| `--mode` | `alternating` | `KTV_UP` / `KTV_DOWN` 双行交替；`roll` 双轨交替并带倒计时；`next` 固定上行当前句、下行预览；`bilingual` 上行原词+下行译文，无译文时回退双行交替 |
| `--font` | `SimHei` | ASS 字体名。写 `Microsoft YaHei` 时 libass/fontconfig 会换成别的字体，注音位置靠 `font_scale` 标定兜底 |
| `--font-size` | `68` | 原文字号（1080p 画布） |
| `--furigana` | `auto` | 日语汉字注音：`auto` 检测到 ja 就加（本地 pykakasi，不耗 API）/ `off` / `on` 强制 |
| `--lead` | `1.2` | 每行提前显示的秒数（前奏预显） |
| `--crf` | `18` | 画质，越小越清晰越大 |
| `--video-encoder` | `auto` | `auto` 检测到 NVENC 就硬件编码，否则 `libx264` |
| `--asr-model` | `medium` | 显存紧张用 `small`（12G 显存跑 medium 没问题） |
| `--separate-vocals` | `auto_ktv.py` 默认开启 | 先分人声再识别。MMS_FA 对齐始终使用分离的人声 |
| `--no-tail-extend` | 默认开启拖音延展 | 关闭长拖音句尾 F0/谐波持续性安全延展（默认开启，`meta.json` 记录延展统计） |
| `--bilingual` | `False` | 开启双语字幕副轨：提取网易云 `tlyric` / LRCLIB / 视频 CC 并行译文，在主词下方独立渲染无扫字 `Trans` 副轨（译文不入声学对齐） |
| `--prune-cache` | `False`（`auto_ktv.py`） | 独立触发下载缓存与中间临时目录安全回收（受 `KTV_CACHE_TTL_DAYS` / `KTV_CACHE_MAX_GB` 控制，严禁触碰成品与模型权重） |
| `--language` | 自动 | 强制语言，如 `ja` / `en` / `ko` |
| `--proxy` / `--cookies-from-browser` | 空 | 下载 MV 需要代理 / 需要登录态时用 |

产物位置（`auto_ktv.py` 会按每首歌建立独立子目录 `output/<安全歌名>/`；直接跑 `ktv_pipeline.py` 则直接落在 `--outdir` 下）：

```
output/<安全歌名>/        （直接跑 ktv_pipeline.py 时无这层子目录）
  <歌名>_KTV.mp4          成品（字幕已烧进画面）
  <歌名>_cover.jpg        封面帧
  work/
    audio.wav             ASR 用的 16k 单声道
    lyrics_raw.txt        ASR 原始断行（发给模型的输入）
    lyrics_fixed.txt      模型修正后的歌词（或 ASR 原文）
    entries_debug.json    最终显示、开唱、收尾和字级时间
    meta.json             标题 / 标签 / 简介 / 来源
    ktv.ass               逐字 ASS 字幕（可直接拿去别的工程用）
```

> 想改字幕样式或时间轴，直接改 `work/ktv.ass` 后用 ffmpeg 重新压制即可，不需要再跑模型。

---

## 4. 它怎么花钱（以及为什么几乎不花）

| 阶段 | 谁来做 | 花钱吗 |
|---|---|---|
| 搜 MV、筛候选（时长 60–600s） | `yt-dlp --flat-playlist` | 不花 |
| 选官方原版（最多 5 个候选） | **调用 1**：`deepseek-chat`，`max_tokens=8`，只回一个整数 | 约 200–400 prompt token |
| ASR、备用强制对齐 | stable-ts / Whisper（本地） | 不花 |
| 分段强制对齐、逐字时间 | Demucs、TorchAudio MMS_FA、pykakasi、pypinyin（本地） | 不花 |
| 改错字 + 翻译 + 标题标签 | **调用 2**：`deepseek-chat`，行号|歌词 紧凑格式 | 约 500–1500 prompt token |
| ASS 生成、压制、封面、上传 | ffmpeg / biliup | 不花 |

- 每次调用后都会打印一行：
  `[信息] [API] call2_lyrics 耗时 3.2s | prompt_tokens=... completion_tokens=... prompt_cache_hit_tokens=... prompt_cache_miss_tokens=...`
  —— **缓存命中的部分不计费**，看到 `prompt_cache_hit_tokens` 很大就说明前缀缓存生效了。
- System Prompt 是**常量字符串**，不做任何插值，保证每次请求前缀完全一致。
- 相同请求会落盘缓存（`--cache-dir`，默认 `.ktv_cache`），重跑同一首歌不再消耗配额。
- `--offline-text` = **0 次调用**。
- 默认时长上限为 600 秒。候选全被过滤时停止，下载、缓存命中和本地视频均在抽音频前用 ffprobe 复核。需要长片时可在命令行显式指定 `--max-duration 0` 取消上限。
- 搜索、下载、单次 Demucs 分离分别限时 60、300、480 秒。下载目标盘可用空间低于 10 GiB 时拒绝新下载，仍可使用已缓存的视频。
- `auto_ktv.py` 的下载缓存由 `--cache-downloads` 指定，默认 `.ktv_cache/downloads`，可单独联接到其他磁盘。支持按 `KTV_CACHE_TTL_DAYS`（默认 14 天）与 `KTV_CACHE_MAX_GB`（默认 20 GiB）自动执行 TTL + LRU 回收，并可随时执行 `python auto_ktv.py --prune-cache` 手动清理；内置硬保护名单严禁删除成品（`*_KTV.mp4`、`*.ass`、`meta.json`）、凭据或 `models/` 权重。正在使用的文件会保留至释放后再清理。
- 硬上限：`ApiBudget(2)`，第 3 次调用会直接报错「预算上限 2 次」。

---

## 5. 排错

| 现象 | 原因与处理 |
|---|---|
| `[错误] 未找到 ffmpeg` | 装 ffmpeg 并确保 `ffmpeg -version` 能跑；或把 ffmpeg 目录加进 PATH |
| `[错误] 未找到 biliup` | 用的是 **biliup-rs** 的 `biliup.exe`（Rust 单文件，不是 pip 的同名包）。将 `biliup.exe` 放入项目 `bin\`，或用 `BILIUP_BIN` 指定备用位置 |
| `[错误] 缺少 DEEPSEEK_API_KEY` | 三种给法任选：`setx DEEPSEEK_API_KEY sk-...`（重开窗口）、项目根 `.env`、项目根 `key.txt`；不想调用模型就加 `--offline-text` |
| 模型返回格式不对 / 漏行太多 | 报错里会写清楚哪一行、哪个行号；直接重跑即可。漏 **少量**行会自动回退 ASR 原文并给警告，不会中断 |
| 字幕不出现在画面上 | 路径里带英文单引号 `'` 时 ffmpeg 无法表达，程序会自动切到「相对路径」方案重试；仍有问题就把工程目录挪到不含 `'` 的路径 |
| 没有 NVIDIA 显卡 | `--video-encoder x264`，速度慢一些但结果一样 |
| 显存不足（ASR OOM） | 程序会自动降级到 `small` + CPU；也可手动 `--asr-model small` |
| 上传返回模棱两可 | 程序**不会重复投稿**，会打印提示让你去 B 站创作中心确认 |
| `run.bat` 双击后一闪而过、没有输出 | Windows 自带的 `python.exe` 是应用商店占位符（退出码 9009）。`run.bat` 已优先用 `.venv` 和 python.org 安装目录，并用 `--version` 验证；仍失败就去「设置 → 应用 → 高级应用设置 → 应用执行别名」关掉 `python.exe` / `python3.exe` |
| 某一行字幕宽到出画 | 已内置确定性切分：单条 ASR 片段超过 22 个字符时按字符（中文）/词边界（拉丁）**均衡切成两行**，不经过模型，不会超画布 |

---

## 6. 作为 MCP 工具挂到 AI 客户端

`mcp_server.py` 通过 stdio 提供 `run_ktv_workflow`，兼容旧名称 `make_ktv_and_upload`。

Claude Desktop / 其他支持 MCP 的客户端配置片段：

```json
{
  "mcpServers": {
    "ktv-pipeline": {
      "command": "<项目目录>/.venv/Scripts/python.exe",
      "args": ["<项目目录>/mcp_server.py"],
      "env": { "DEEPSEEK_API_KEY": "sk-xxxxxxxx" }
    }
  }
}
```

常用参数为 `song_query`、`video`、`language`、`ass_only`、`offline_text`、`max_height`。需要投稿时可提供 `upload`、`source`、`copyright`、`dtime`。其中 `max_height: 0` 表示下载分辨率不限，`dtime: 0` 表示立即投稿。

协议要点：**换行分隔的 JSON-RPC**（每行一条消息），日志全部走 stderr，stdout 只放协议数据 —— 所以不会污染客户端解析。

---

## 7. 上传统计

- 分区固定 `--tid 130`（音乐区）
- 定时发布参数为 `--dtime`（小时），正数低于投稿端最低延时时自动校正，`--dtime 0` 为立即发布
- 官方 MV → `--copyright 2 --source <视频链接>`（转载）
- 本地视频 → `--copyright 1`（自制）
- **默认不上传**，只有显式 `--upload` 或 `--auto-upload-bili` 才会上传；`--dry-run-upload` 只打印命令

---

## 8. 开源协议与致谢（License & Acknowledgments）

- **代码协议**：本仓库源代码遵循 [MIT License](LICENSE)。
- **模型权重协议**：托管于 HuggingFace（`xin33468/song-mms-aligner`）的微调对齐权重 `song-mms-v4.pt` 与 `song-mms-v5-ja.pt` 遵循 **`CC BY-NC-SA 4.0`**，仅限非商业研究与个人学习使用。
- **上游致谢**：Meta `MMS_FA`（TorchAudio）、Demucs、Whisper / `stable-ts`、Qwen3-ASR、GTSinger、NUS-48E、PJS + `pjs-manual-labels`、Ofuton-P、Oniku Kurumi、Namine Ritsu。
