# Windows 生产版迁移

目标电脑需有 Windows x64、CPython 3.12 或 3.13 x64，以及支持 CUDA 12.8 的 NVIDIA 驱动。首次安装依赖需要联网。模型缓存为空时，第一次处理歌曲会按需下载 MMS_FA、Whisper 和 Demucs 的基础权重。

## 方式一 · 直接拷整个项目

复制项目到新电脑任意目录，保留源代码、模型和工具。跳过 `.venv\`、`.env` 和个人 Cookie，按下面步骤在目标机重建。只迁移出片能力时，可以跳过 `output\`、`training\raw_datasets\`、`training\runs\` 和本地缓存。

## 方式二 · Git + 拷模型和工具

在目标机克隆包含本版源码的 Git 分支，再从原机复制 `models\` 和 `bin\` 到仓库根目录。Git 忽略这些权重和可执行文件，因此克隆后需要单独复制。

| 路径 | 内容 |
|---|---|
| `models\song-mms-v5-ja.pt` | 日语专精权重（`ja` 自动路由优先使用），来自 `training\runs\song-mms-v5-ja\best.pt` |
| `models\song-mms-v4.pt` | 全语种默认底座（`zh`/`en` 及无 `v5-ja` 时回退），来自 `training\runs\song-mms-v4b\best.pt` |
| `models\song-mms-v3.5.pt` | 第一备选，建议保留 |
| `models\song-mms-v3.pt` | 第二备选，建议保留 |
| `models\song-mms-v2.pt` | 第三备选，可选 |
| `bin\ffmpeg.exe`、`bin\ffprobe.exe` | 同一完整版构建，FFmpeg 需带 `libx264` 和 `ass` |
| `bin\biliup.exe` | biliup-rs 上传工具 |
| `bin\deno.exe` | YouTube 解签运行时。也可用 Node.js 22+ |

安装自检按 `v4 → v3.5 → v3 → v2` 检查底座权重；实际推理未传 `--aligner-ckpt` 时，`ja` 自动优先加载 `v5-ja`（缺失回退 `v4`），其余语种按 `v4 → v3.5 → v3 → v2` 查找，均缺失时使用原版 MMS_FA。可用 `--aligner-ckpt models\song-mms-v4.pt` 等参数固定权重。

[发布评测](training/README.md)中，v3.5 → v4 的三语等权 MAE 在压力集由 121.49 降至 120.59 ms（日语压力句尾 absP95 降低 99.3 ms），8 首真实缓存 MV 实测全部 0 告警、平均置信度由 0.5116 提升至 0.5142。

原机打包的 Deno 为 2.9.9 x64。通过 `bin\` 启动时，工具解析优先使用项目内版本，其次是配置中显式指定的路径，最后使用系统 PATH。参见 [Deno Release](https://github.com/denoland/deno/releases/tag/v2.9.9) 和 [yt-dlp EJS 指南](https://github.com/yt-dlp/yt-dlp/wiki/EJS)。

## 装机与三项账户配置

在项目根目录执行。脚本创建 `.venv`、安装 CUDA 版 PyTorch 和锁定依赖、检查工具和默认模型、补建 `.env`，再运行 `pytest -q`。可重复执行，原有 `.env` 会保留。报告写入 `setup_windows.log`。

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\setup_windows.ps1
```

1. 在 `.env` 填写 `DEEPSEEK_API_KEY`。本地视频和 `--offline-text` 可跳过模型文本调用。
2. 执行 `.\bin\biliup.exe -u cookies.json login`，在菜单中选择扫码登录。需要 B 站投稿时才做这一步。
3. 需要用登录态下载 YouTube 时，将自己的 Cookie 导出为 Netscape 格式的 `www.youtube.com_cookies.txt`，放到项目根目录。

随后可进行离线压制自检，或直接处理本地视频。

```powershell
.\.venv\Scripts\python.exe ktv_pipeline.py --self-test
.\.venv\Scripts\python.exe auto_ktv.py "歌名" --video ".\media\sample.mp4" --ass-only --offline-text
```

如需迁移已下载的基础权重，可在 `.env` 中按模板指定 `TORCH_HOME`、`XDG_CACHE_HOME` 和 `HF_HOME`，然后把对应的模型缓存复制到新目录。仅复制模型缓存文件，账号令牌和登录态在目标电脑重新配置。需要使用默认黑体排版时，可在 Windows 的可选功能里安装简体中文补充字体。
