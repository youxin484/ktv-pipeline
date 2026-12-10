# KTV 逐字扫色字幕流水线（本地 + 零第三方 API 依赖）

输入**一个歌名**或**一个本地视频**，全自动产出：

1. 官方 MV（yt-dlp 搜索下载，或无则用你的本地视频）
2. **逐字双色扫色字幕**（`\kf` 卡拉OK 效果，本地 ASR + 强制对齐算时间轴）
3. 压制好的成品 `output/<歌名>_KTV.mp4` + 封面 `output/<歌名>_cover.jpg`
4. 可选：自动投稿到 B 站（`biliup`）

> **默认双行版式**使用 `roll`，上下轨轮流扫色。日语汉字上方显示假名注音，长间奏清屏，开唱前 3.5 秒显示三根倒计时竖线。

> **成本控制铁律**：字幕时间轴、毫秒数、`.ass` 全部由本地工具 + 确定性 Python 计算，大模型只做「改错字 / 出译文 / 起标题标签」，**每首歌最多 2 次 `deepseek-chat` 调用**，绝不使用 `deepseek-reasoner`，System Prompt 固定不变以命中前缀缓存。

---

## 日常调用

```powershell
python auto_ktv.py "米津玄師 Lemon"
python auto_ktv.py --batch songs.txt
python auto_ktv.py "YOASOBI アイドル" --video "D:/MV/Idol.mp4" --ass-only --offline-text
```

歌单每行一首歌。MCP 客户端可调用 `run_ktv_workflow`，参数示例为 `{"song_query":"YOASOBI アイドル","language":"ja"}`。默认生成压制成品，`--ass-only` 或 `"ass_only":true` 只生成并校验 ASS。

## 1. 安装（Windows，约 5 分钟）

```bat
:: 1) 依赖
pip install -r requirements.txt

:: 2) ffmpeg（必须带 libass）
winget install yt-dlp.FFmpeg

:: 3) 上传用（不上传可跳过）——要的是 biliup-rs 的 biliup.exe，不是 pip 的 biliup 包
::    项目 bin\ 目录已自带 bin\biliup.exe，run.bat 会自动设 BILIUP_BIN
bin\biliup.exe login
```

API key 三种给法，优先级从高到低（歌名搜索、改歌词、上传文案都要用）：

```bat
setx DEEPSEEK_API_KEY sk-xxxx      :: ① 环境变量，永久生效（重开窗口）
:: ② 项目根目录 .env   一行：DEEPSEEK_API_KEY=sk-xxxx
:: ③ 项目根目录 key.txt 一行：DEEPSEEK_API_KEY=sk-xxxx
```
`--offline-text` 不需要 key。上传前还需 `bin\biliup.exe login` 扫码一次。

自检（不需要网络、不花钱，10 秒出结果）：

```bat
python ktv_pipeline.py --self-test
```

自检通过会打印 `自检通过`，并在 `output\self_test\` 生成两个模式的 `.ass` + 烧好字幕的 `.mp4` + 一帧截图。

---

## 2. 配置

日语、中文、英文及日英或中英混排共用 Demucs 人声和 TorchAudio `MMS_FA`。长歌先用本地 ASR 匹配相邻歌词，只在人声低能量空档切窗，密集连唱时保留较长的搜索窗。编码器读取窗边各 3 秒的上下文。发现字级卡顿时按可信词锚重新解码对应句，原始 CTC 和局部修复窗口保存在 `entries_debug.json`。

日语使用 `pykakasi`，混排中的独立大写字母按日语字母名对齐，例如 `B → bii`。中文使用 `pypinyin` 无声调拼音，英文字符直接进入词表。句尾短字按人声衰减延长。ASS 写出前校验演唱区间、同轨显示区间、扫色标签及句内超过 1.5 秒的静默。

首次对齐会下载约 1.2 GiB 的 MMS_FA 权重。Windows 已验证 PyTorch / TorchAudio 2.8.0，安装命令见 `requirements.txt`。CUDA 显存不足时先回退 CPU，遇到不支持的语种或 MMS_FA 失败时使用 `stable-ts` 并打印原因。歌词和下载缓存须匹配标准化歌名，缺少歌名标识的旧缓存会重新获取。已有本地原片可直接传 `--video`。

快速运行离线测试使用 `python -m pip install pytest` 和 `python -m pytest -q`。

| 环境变量 | 必需 | 说明 |
|---|---|---|
| `DEEPSEEK_API_KEY` | 选歌/改词时需要 | <https://platform.deepseek.com/> 申请；`--offline-text` 模式不需要 |
| `BILIUP_BIN` | 可选 | `biliup` 不在 PATH 时，指定可执行文件完整路径 |
| `BILIUP_COOKIE` | 可选 | 等价于 `--biliup-cookie` |

```bat
setx DEEPSEEK_API_KEY sk-xxxxxxxx
:: 重新开一个命令行窗口才生效
```

B 站登录（只做一次，扫码）：

```bat
biliup login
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
python ktv_pipeline.py D:\MV\song.mp4

:: 歌名（需要 DEEPSEEK_API_KEY，2 次调用）
python ktv_pipeline.py "夜に駆ける"

:: 本地视频（不需要搜索，仍会调用 1 次改歌词）
python ktv_pipeline.py --video D:\MV\song.mp4

:: 完全零调用：只用 ASR 原文 + 自动标题，一分钱不花
python ktv_pipeline.py --video D:\MV\song.mp4 --offline-text

:: 出片并上传（官方 MV 会填转载来源）
python ktv_pipeline.py "夜に駆ける" --upload

:: 只看上传命令，不真上传
python ktv_pipeline.py --video D:\MV\song.mp4 --dry-run-upload
```

常用参数：

| 参数 | 默认 | 作用 |
|---|---|---|
| `--mode` | `roll` | 双轨轮流扫色；`next` 固定上行当前句、下行预览；`bilingual` 上行原词+下行译文；`alternating` 奇偶交错单轨 |
| `--font` | `SimHei` | ASS 字体名。写 `Microsoft YaHei` 时 libass/fontconfig 会换成别的字体，注音位置靠 `font_scale` 标定兜底 |
| `--font-size` | `68` | 原文字号（1080p 画布） |
| `--furigana` | `auto` | 日语汉字注音：`auto` 检测到 ja 就加（本地 pykakasi，不耗 API）/ `off` / `on` 强制 |
| `--lead` | `1.2` | 每行提前显示的秒数（前奏预显） |
| `--crf` | `18` | 画质，越小越清晰越大 |
| `--video-encoder` | `auto` | `auto` 检测到 NVENC 就硬件编码，否则 `libx264` |
| `--asr-model` | `medium` | 显存紧张用 `small`（12G 显存跑 medium 没问题） |
| `--separate-vocals` | `auto_ktv.py` 默认开启 | 先分人声再识别。MMS_FA 对齐始终使用分离的人声 |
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
- 硬上限：`ApiBudget(2)`，第 3 次调用会直接报错「预算上限 2 次」。

---

## 5. 排错

| 现象 | 原因与处理 |
|---|---|
| `[错误] 未找到 ffmpeg` | 装 ffmpeg 并确保 `ffmpeg -version` 能跑；或把 ffmpeg 目录加进 PATH |
| `[错误] 未找到 biliup` | 用的是 **biliup-rs** 的 `biliup.exe`（Rust 单文件，不是 pip 的同名包）。项目 `bin\biliup.exe` 已自带，`run.bat` 会自动设 `BILIUP_BIN`；手动跑就用 `--biliup-cookie` 前的环境变量或把 exe 放进 PATH |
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
      "command": "C:/Users/<你>/AppData/Local/Programs/Python/Python312/python.exe",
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
- **默认不上传**，只有显式 `--upload` 才会上传；`--dry-run-upload` 只打印命令
