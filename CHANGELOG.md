# Changelog / 更新日志

[English](#english) | [中文](#中文)

---

## English

### [v5.1.0] — Production Guardrails, F0 Tail Extension, Bilingual Track & CI

#### Highlights
- **F0 / Harmonic Sustained Vocal Tail Extension** (`extend_sustained_vocal_tails`, enabled by default, `--no-tail-extend` to disable):
  - Zero-training DSP post-processing on Demucs 16kHz mono vocals to rescue sustained singing tails cut early by `boundary_head`.
  - Tracks frame RMS + 80–880 Hz normalized autocorrelation harmonicity + pitch continuity, capped at `min(old_end + 2.5s, next_start - 0.08s)` and requiring `>= 0.45s` gap to the next line.
  - Verified on 8 real cached MVs (415 lines): `0 → 0` timeline warnings across all 8 songs, rescuing up to `+0.96s` of genuine vibrato sustain while rejecting breath noise and diffuse reverb. Records `vocal_tail_extend` metrics in `work/meta.json`.
- **Optional `--bilingual` Dual-Track Subtitles** (off by default):
  - Pairs NetEase `tlyric.lyric` by timestamp (stripping translator credits) or extracts parallel translations from LRCLIB / video CC / video descriptions.
  - Translation strings are stripped before `align_lyrics()` and restored afterward, guaranteeing zero translation text ever enters `song-mms-v5-ja` / `song-mms-v4`.
  - Renders a dedicated, non-overlapping static `Trans` style below `KTV_DOWN` (clear of main lyrics & Japanese Ruby, zero `\kf` sweep tags) and logs `bilingual_enabled` / `bilingual_lines_count` in `work/meta.json`.
- **Production Crash-Prevention 4-Piece Hardening**:
  - **Anti-Modded Audio Picker**: Strong penalty & all-modded rejection for `slowed / reverb / echo / nightcore / 8d / bass boosted / sped up / pitched / 1 hour / 10 hours / loop / karaoke` when not explicitly requested.
  - **Bilibili `yt-dlp` 403/567 Guard**: Uniform `Referer: https://www.bilibili.com/`, desktop `User-Agent`, and temporary Netscape cookies across probing, downloading, and metadata/CC fetching.
  - **Pure-ASR Gibberish Circuit Breaker**: Writes `ok: false`, `aborted: true`, `abort_stage: "asr_gibberish_breaker"`, and `abort_reason` into `work/meta.json` before aborting early with an actionable hint, while preserving normal ZH+EN / JA+EN mixed singing.
  - **Safe LRU / TTL Cache Recycling**: `KTV_CACHE_TTL_DAYS` (default `14`) + `KTV_CACHE_MAX_GB` (default `20`) + standalone `python auto_ktv.py --prune-cache`, with hard protection for `*_KTV.mp4`, `*.ass`, `meta.json`, credentials, and `models/`.
  - **Read-Only Bilibili Post-Upload Status Audit** (`python bili_dedup.py --status-summary --json`): Classifies synced Creator Center archives into `published / scheduled / reviewing / abnormal` (extracting `state_desc` / `reject_reason`) and writes a credential-free snapshot (`bilibili_status_summary.json`).
- **Open-Source Infrastructure**:
  - Added GitHub Actions CPU CI (`.github/workflows/ci.yml` on `ubuntu-latest`, Python 3.12) running all **`350 passed`** unit tests.
  - Added MIT `LICENSE`, bilingual `README.md` with Mermaid architecture flowchart, and HuggingFace release card (`xin33468/song-mms-aligner`).

---

### [v5.0.0] — Japanese Specialist Routing (`v5-ja`), 5-Tier Lyrics Funnel & Multi-Entry Song ID

#### Highlights
- **Dual-Head Singing-Voice Aligner & Automatic Language Routing**:
  - **`song-mms-v5-ja.pt`** (auto-routed when `language == "ja"`): trained on `data_v5` (+ Ofuton-P, Oniku Kurumi, Namine Ritsu) via `train_ja80` replay; Clean JA line-end MAE `223.48 → 206.85 ms`, absP95 `1533.2 → 1264.5 ms`; 5 real Japanese MVs mean confidence `0.4993 → 0.5233` with `0` warnings / `0` fallbacks.
  - **`song-mms-v4.pt`** (trilingual default base for `zh` / `en` / fallback): trained on zero-song-overlap `data_v4` (including 100/100 PJS `pjs-manual-labels/v2`); locked 3,568-clip Stress equal-weight MAE `120.59 ms` (JA Stress line-end absP95 `1422.6 → 1323.3 ms`).
- **5-Tier Zero-Token Lyrics Funnel**: `manual` → `lrclib` → `netease` (public original-language `lrc.lyric`) → `video_cc / video_desc` → `Qwen3-ASR-1.7B` → Whisper, with unified bilingual translation cleaning and zero same-track ASS overlap enforcement.
- **Multi-Entry Zero-Token Identification** (`identify_song.py`): ShazamIO audio clip recognition, LRCLIB lyric-snippet search, and whitelisted YouTube / Bilibili / NetEase / QQ Music URL resolution.
- **Bilibili Channel Deduplication & Safe Auto-Upload** (`bili_dedup.py`): cross-format title normalization, quality gate, daily upload cap, and staggered scheduling.

#### Pretrained Weights & Quick Download

Hosted on HuggingFace: [`xin33468/song-mms-aligner`](https://huggingface.co/xin33468/song-mms-aligner) (`CC BY-NC-SA 4.0`, non-commercial research & personal use).

| File | Role | Size | SHA256 |
|---|---|---:|---|
| `models/song-mms-v4.pt` | Trilingual base (`zh` / `en` / fallback) | 1,203.59 MB | `7A6A7DFFC04CF7152AB892B7C0071F75967B11A193D61DCC0F916B251A88ABFC` |
| `models/song-mms-v5-ja.pt` | Japanese specialist (`language == "ja"`) | 1,203.59 MB | `84169465D06CCED27BAF6D9933A079B5D9A91747A209671C57B3DED97D28A8F0` |

```bash
python -c "from huggingface_hub import hf_hub_download; [hf_hub_download('xin33468/song-mms-aligner', f, local_dir='models') for f in ('song-mms-v4.pt', 'song-mms-v5-ja.pt')]"
```

---

## 中文

### [v5.1.0] — 线上防翻车加固、长拖音 F0 延展、可选双语副轨与 CI

#### 核心更新
- **长拖音句尾 F0 / 谐波持续性安全延展**（`extend_sustained_vocal_tails`，默认开启，可用 `--no-tail-extend` 关闭）：
  - 基于 Demucs 16kHz 单声道干声的零训练成本 DSP 后处理，专门救回被 `boundary_head` 提前截断的真实长拖音。
  - 联合校验帧 RMS + 80–880 Hz 归一化自相关谐波置信度 + 基频连续性，严格满足 `next_start - old_end >= 0.45s`、延展上限 `min(old_end + 2.5s, next_start - 0.08s)`，自动拒绝气音噪声与衰减混响。
  - 8 首真实缓存 MV（415 句）实测对比：全部保持 `0 → 0` 告警，真实颤音长拖尾最高救回 `+0.96s`；`work/meta.json` 新增 `vocal_tail_extend` 统计字段。
- **可选 `--bilingual` 双语字幕副轨模式**（默认关闭，不影响原有单语输出）：
  - 开启后支持网易云 `tlyric.lyric` 时间戳配对（自动清洗翻译署名）以及 LRCLIB / 视频 CC / 简介并行译文提取。
  - 译文在送入 `align_lyrics()` 前剥离、对齐后再回填，严格确保翻译文本绝不进入 `song-mms-v5-ja / v4` 声学对齐器。
  - 在 ASS 中新增独立的静态 `Trans` 副轨样式（位于 `KTV_DOWN` 下方，避开主词与日语假名注音，无 `\kf` 扫字，强制同轨零重叠），并在 `work/meta.json` 记录 `bilingual_enabled` 与 `bilingual_lines_count`。
- **线上防翻车 4 件套**：
  - **防错抓二创/混响/变速音源**：未显式搜索时强降权并支持全魔改批拒收（覆盖 `slowed / reverb / echo / nightcore / 8d / bass boosted / sped up / pitched / 1 hour / 10 hours / loop / karaoke`）。
  - **B 站链接 `yt-dlp` HTTP 403/567 防护**：探测、下载与元数据/软字幕抓取全链路统一附带 `Referer: https://www.bilibili.com/`、桌面 UA 与临时 Netscape Cookie。
  - **纯 ASR 兜底乱码熔断落盘**：仅作用于 `asr` / `qwen3_asr`，触发时先将 `aborted: true`、`abort_stage`、`abort_reason` 写入 `work/meta.json` 再提前中止，且不误伤正常中英/日英混唱。
  - **缓存安全自动回收（LRU / TTL）**：支持 `KTV_CACHE_TTL_DAYS`（默认 14 天）、`KTV_CACHE_MAX_GB`（默认 20 GB）及独立命令 `python auto_ktv.py --prune-cache`，内置硬保护名单严禁删除成品与模型权重。
  - **B 站投稿后状态只读回查**（`python bili_dedup.py --status-summary --json`）：复用创作中心台账与 TTL 缓存，按已发布 / 定时 / 审核中 / 异常（提取 `state_desc` / `reject_reason`）分类统计并落盘脱敏快照 `bilibili_status_summary.json`。
- **开源工程化**：
  - 新增 GitHub Actions CPU CI（`.github/workflows/ci.yml`，`ubuntu-latest` / Python 3.12），全量 **`350 passed`** 单元测试自动验收。
  - 补齐 MIT `LICENSE`、中英双语 `README.md`（含原生 Mermaid 架构流程图）及 HuggingFace 模型卡（`xin33468/song-mms-aligner`）。

---

### [v5.0.0] — 日语专精路由（`v5-ja`）、五顺位歌词漏斗与多入口识曲

#### 核心更新
- **双头歌声强制对齐与语种自动路由**：
  - **`song-mms-v5-ja.pt`**（`language == "ja"` 自动路由）：基于扩充后的 `data_v5`（新增 Ofuton-P、Oniku Kurumi、Namine Ritsu）以 `train_ja80` 混语回放微调；日语干净句尾 MAE `223.48 → 206.85 ms`（absP95 `1533.2 → 1264.5 ms`），5 首真实日语 MV 平均置信度 `0.4993 → 0.5233`，0 告警 / 0 回退。
  - **`song-mms-v4.pt`**（`zh` / `en` / 通用回退底座）：基于三向歌曲零重叠 `data_v4`（含 100/100 首 PJS `pjs-manual-labels/v2`）；3,568 条压力测试集等权 MAE `120.59 ms`（日语压力句尾 absP95 `1422.6 → 1323.3 ms`）。
- **五顺位零 Token 歌词漏斗**：`manual` → `lrclib` → `netease`（网易云公开原词轨）→ `video_cc / video_desc` → `Qwen3-ASR-1.7B` → Whisper，统一双语清洗与同轨零重叠保护。
- **多入口零 Token 识曲**（`identify_song.py`）：支持 ShazamIO 听歌识曲、LRCLIB 歌词片段找歌及白名单链接解析（YouTube / B站 / 网易云 / QQ音乐）。
- **B 站频道级防重与安全自动投稿**（`bili_dedup.py`）：兼容新旧标题格式判重、质量门禁、每日投稿上限与错峰定时排期。

#### 开源权重与一键拉取

托管于 HuggingFace：[`xin33468/song-mms-aligner`](https://huggingface.co/xin33468/song-mms-aligner)（`CC BY-NC-SA 4.0`，仅限非商业研究与个人学习使用）。

| 权重文件 | 定位 | 大小 | SHA256 |
|---|---|---:|---|
| `models/song-mms-v4.pt` | 全语种底座（`zh` / `en` / 回退） | 1,203.59 MB | `7A6A7DFFC04CF7152AB892B7C0071F75967B11A193D61DCC0F916B251A88ABFC` |
| `models/song-mms-v5-ja.pt` | 日语专精（`language == "ja"`） | 1,203.59 MB | `84169465D06CCED27BAF6D9933A079B5D9A91747A209671C57B3DED97D28A8F0` |

```powershell
.\.venv\Scripts\python.exe -c "from huggingface_hub import hf_hub_download; [hf_hub_download('xin33468/song-mms-aligner', f, local_dir='models') for f in ('song-mms-v4.pt', 'song-mms-v5-ja.pt')]"
```
