# MMS_FA 歌声对齐微调

[返回项目首页](../README.md)

## 模型卡

生产默认权重 `models/song-mms-v3.5.pt` 来自 `training/runs/song-mms-v35/last.pt`。v3.5 从 v3 继续训练，保留 `v3_dual_head` 结构。原 v3 的 `best.pt` 保留为 `models/song-mms-v3.pt`。推理依次尝试 v3.5、v3、v2，均缺失时使用原版 MMS_FA。

任务是给定歌词的中、日、英三语歌唱强制对齐。输入为 **16 kHz 单声道波形**，共享 MMS_FA 编码器的帧步长约 **20 ms**。沿用 v2 的 28 类 CTC 输出（无 star、blank ID 0），中文、日语、英语歌词分别经拼音、假名读音或英文字符映射到 MMS_FA 拉丁标签。

双头共用同一套编码特征。CTC 头为给定歌词定位字符序列，额外的一层 `Linear(1024, 3)` 在同一帧上输出三个 logit。

| 通道 | 训练目标 | 推理用途 |
|---|---|---|
| `vocal_active` | 人工标注词段覆盖的帧为阳性 | 检查发声连续性，辅助延长真实尾音 |
| `word_onset` | 词首附近的高斯软标签，σ 为 1 帧 | 在 CTC 起点附近寻找可靠起唱位置 |
| `word_offset` | 词尾附近的高斯软标签，σ 为 1 帧 | 收束结束位置，减少拖进静音的尾段 |

v3 由 v2 热启动，联合优化 CTC 和三个 BCE 分量。发声、词首、词尾损失权重分别为 `0.5 / 1 / 1`，BCE 的正样本权重为 `2 / 8 / 8`。填充帧和缺少完整词边界的样本跳过边界损失。解码保留 CTC 得到的歌词顺序，再用边界概率和干声能量细化词边界。这使最后一个 CTC 标签结束后仍能覆盖稳定的发声，并抑制向弱混响或静音延伸。

## v3 → v3.5 发布评测

数据来自 `training/runs/song-mms-v35/eval_report_last.md`。对照为 `models/song-mms-v3.pt`，候选为本次发布的 `last.pt`。下面的 v3 数值取同一次复测，历史 v2 → v3 报告单独列在后文。

在 GTSinger 和 NUS-48E 的 **3,568 条**独立片段上，三语、四类边界等权 MAE 从 **106.63 降至 105.36 ms**。对同批片段加入混响和 3–8 dB 干扰后，按报告中 12 项 MAE 复算的等权均值约为 **124.30 → 121.49 ms**。压力评测固定随机种子 42，两版权重使用相同退化，直达声的时间原点保持不变。

下表按已配对边界汇总，单位为 ms，左侧为 v3，右侧为 v3.5。总体行按边界数量汇总，和三语等权均值的分母不同。

| 条件 | 语种 | 句首 | 句尾 | 词首 | 词尾 |
|---|---|---:|---:|---:|---:|
| 干净 | 中文 | 17.35 → 17.50 | 26.81 → 25.81 | 30.40 → 30.27 | 39.48 → 39.71 |
| 干净 | 日语 | 120.34 → 123.56 | 211.00 → 207.95 | 294.26 → 292.48 | 333.84 → 328.05 |
| 干净 | 英语 | 49.48 → 47.74 | 35.53 → 32.60 | 67.84 → 66.98 | 53.18 → 51.66 |
| 干净 | 总体 | 46.77 → 46.64 | 59.62 → 57.51 | 91.78 → 91.12 | 99.79 → 98.35 |
| 压力 | 中文 | 27.59 → 22.64 | 67.80 → 60.06 | 45.84 → 36.92 | 59.43 → 52.64 |
| 压力 | 日语 | 111.35 → 110.38 | 192.01 → 235.76 | 305.95 → 298.23 | 354.66 → 344.87 |
| 压力 | 英语 | 67.03 → 54.94 | 72.46 → 63.75 | 96.46 → 90.87 | 91.00 → 86.79 |
| 压力 | 总体 | 56.92 → 49.70 | 89.43 → 89.48 | 110.34 → 102.62 | 125.10 → 118.49 |

两组评测、两版权重均配对 3,568/3,568 句和 45,083/45,118 词。压力条件下，总体词首、词尾误差分别减少 7.72 和 6.61 ms，句尾误差增加 0.05 ms。日语句尾误差增加 43.75 ms，100 ms 内命中率从 73.5% 降至 70.4%。

## v3 训练语料与切分

| 语种 | 语料来源 | 训练片段 / 歌曲 | 验证片段 / 歌曲 |
|---|---|---:|---:|
| 中文 | GTSinger | 5,680 / 94 | 1,552 / 24 |
| 日语 | GTSinger | 1,560 / 25 | 567 / 7 |
| 英语 | GTSinger + NUS-48E | 5,216 / 82 | 1,449 / 20 |
| 合计 | 16 kHz 单声道歌唱片段 | **12,456 / 200** | **3,568 / 50** |

GTSinger 取人工词段的边界，以首尾歌词词段的起止作为句段边界。NUS-48E 以 CMUdict 将歌词与人工音素时间配对，使用成功配对部分作为词、句参考。训练清单与验证清单均包含句段和词段真值，时长分别为 26.75 和 7.78 小时。合计歌曲数按唯一歌曲 ID 统计。

按规范化歌曲标识分组，同一首歌的不同演唱者、唱法和切片进入同一侧。复核两份清单的 `song_id` 交集为 **0**。导出时按 PCM 波形指纹去掉 **541 条**完全相同的重复片段。本地测试 MV 缓存全数排除在训练数据源之外，仅提供曲名用于同曲排查。这里的独立验证指歌曲不与训练集共享，评估报告使用了这份验证集，训练也用它选择检查点。

实际训练冻结了 CNN、特征投影和前 18 个 Transformer 块，开启 FP16、语言均衡采样、轻量增益及加噪增强。微批次 1 条、梯度累积 4 次、AdamW 学习率 `1.5e-5`，权重衰减 `0.01`。第 5 轮触发早停。最终权重取验证 CTC 损失最低的第 2 轮，验证 CTC 损失为 **0.87095**，边界损失为 **1.16795**，拉丁标签 CER 为 **22.40%**。

## 历史评测 · v2 与 v3 独立真值评测

下表来自本地 `training/runs/song-mms-v3/eval_report.md`。评估逐片段运行两版权重，v3 启用双头解码。时间相对于片段 WAV 起点。MAE、中位数和命中率以成功配对的边界为分母，覆盖列同时保留未配对项。总体行逐边界汇总所有语种样本。

按中文、日语、英语与句首、句尾、词首、词尾共 **12 个 MAE 等权**计算，v2 为 **290.39 ms**，v3 为 **106.32 ms**，下降 **63.4%**。另一次 Echo Gate 回归评测在同一清单上得到 **106.84 ms**，记录于本地 `eval_report_echo_fix_final.md`。这些数值衡量真值片段上的对齐边界。完整 MV 的切窗、歌词锚点和 ASS 渲染属于另一层验收。

| 语种 | 模型 | 边界 | 已配对 / 总数 | MAE（ms） | 中位数（ms） | <50 ms | <100 ms |
|---|---|---|---:|---:|---:|---:|---:|
| 中文 | v2 | 句首 | 1552/1552 | 39.86 | 20.06 | 75.4% | 92.4% |
| 中文 | v2 | 句尾 | 1552/1552 | 662.71 | 320.45 | 4.8% | 11.7% |
| 中文 | v2 | 词首 | 23340/23340 | 50.74 | 42.20 | 58.8% | 91.4% |
| 中文 | v2 | 词尾 | 23340/23340 | 204.61 | 122.95 | 20.3% | 42.4% |
| 中文 | v3 | 句首 | 1552/1552 | 17.35 | 10.02 | 95.0% | 95.5% |
| 中文 | v3 | 句尾 | 1552/1552 | 25.66 | 10.02 | 92.6% | 96.4% |
| 中文 | v3 | 词首 | 23340/23340 | 30.40 | 14.21 | 82.9% | 92.9% |
| 中文 | v3 | 词尾 | 23340/23340 | 39.40 | 14.13 | 84.2% | 91.7% |
| 日语 | v2 | 句首 | 567/567 | 146.22 | 40.04 | 60.7% | 77.8% |
| 日语 | v2 | 句尾 | 567/567 | 893.77 | 591.42 | 8.1% | 10.4% |
| 日语 | v2 | 词首 | 8626/8661 | 302.80 | 64.47 | 41.6% | 62.0% |
| 日语 | v2 | 词尾 | 8626/8661 | 530.51 | 287.27 | 6.3% | 16.3% |
| 日语 | v3 | 句首 | 567/567 | 120.34 | 10.02 | 80.2% | 83.1% |
| 日语 | v3 | 句尾 | 567/567 | 208.71 | 20.27 | 70.0% | 79.7% |
| 日语 | v3 | 词首 | 8626/8661 | 294.26 | 50.94 | 49.6% | 62.7% |
| 日语 | v3 | 词尾 | 8626/8661 | 333.65 | 49.90 | 50.0% | 58.8% |
| 英语 | v2 | 句首 | 1449/1449 | 84.58 | 60.18 | 40.9% | 72.5% |
| 英语 | v2 | 句尾 | 1449/1449 | 342.37 | 120.48 | 24.0% | 43.3% |
| 英语 | v2 | 词首 | 13117/13117 | 85.83 | 54.25 | 46.3% | 78.6% |
| 英语 | v2 | 词尾 | 13117/13117 | 140.72 | 63.08 | 42.0% | 65.8% |
| 英语 | v3 | 句首 | 1449/1449 | 49.48 | 10.03 | 79.8% | 82.8% |
| 英语 | v3 | 句尾 | 1449/1449 | 35.07 | 17.25 | 79.7% | 93.2% |
| 英语 | v3 | 词首 | 13117/13117 | 67.84 | 24.52 | 68.9% | 83.0% |
| 英语 | v3 | 词尾 | 13117/13117 | 53.62 | 22.28 | 74.7% | 90.0% |
| 总体 | v2 | 句首 | 3568/3568 | 74.93 | 40.07 | 59.1% | 82.0% |
| 总体 | v2 | 句尾 | 3568/3568 | 569.33 | 250.00 | 13.1% | 24.3% |
| 总体 | v2 | 词首 | 45083/45118 | 109.17 | 47.54 | 51.9% | 82.1% |
| 总体 | v2 | 词尾 | 45083/45118 | 248.38 | 119.62 | 24.0% | 44.2% |
| 总体 | v3 | 句首 | 3568/3568 | 46.77 | 10.02 | 86.5% | 88.4% |
| 总体 | v3 | 句尾 | 3568/3568 | 58.57 | 10.03 | 83.8% | 92.4% |
| 总体 | v3 | 词首 | 45083/45118 | 91.78 | 18.69 | 72.5% | 84.3% |
| 总体 | v3 | 词尾 | 45083/45118 | 99.84 | 18.43 | 74.9% | 84.9% |

## 七阶段时间轴与渲染

[ja_ctc.py](../ja_ctc.py) 负责分段 CTC、双头边界细化和局部重对齐。[ktv_timing.py](../ktv_timing.py) 提供 RMS、有声区间和发音量计算。[ktv_pipeline.py](../ktv_pipeline.py) 编排干声、平滑、体检与 ASS 生成。前六阶段处理或验证演唱时间，最后一阶段只派生显示时间。

| 阶段 | 输入与职责 |
|---|---|
| 1. 干声与声学证据 | Demucs 分离人声，建立 20 ms RMS 能量轨，供间奏识别、起唱检测和后续有声区间判断共用。 |
| 2. 分窗与主对齐 | 校准同步 LRC 与本地 ASR 词锚，约束 MMS_FA 的搜索窗。CTC 给出初始字级时间，双头再细化词首和词尾。Echo Gate 默认采用 −12 dB 相对门限抑制弱回声，持续的强干声尾音可延长至相邻边界以内。 |
| 3. 局部重对齐 | 用 LRC 防漂移护栏识别异常段。重复副歌在校准后的搜索窗内重对齐，候选同时受前后句、时长和非法时间断层约束。局部重解码也处理词锚偏移、死静音撕裂、晚起唱和句序倒流。 |
| 4. 空隙分配 | 两句或多句连续塌缩时，按发音量在可用有声间隙内联合分配，避开间奏和相邻句。Phase 3/4 硬性保护 INV-3 的最低时长 `max(0.28, 0.085 × U)` 秒，`U` 为发音单位总权重。 |
| 5. 扫色平滑 | 按中文音节、日语假名拍（mora）、英文音节及弱读词权重分配低置信度区间。样本充足时，用本歌可信句的中位秒数/发音单位 × `1.35` × `U` 动态封顶，且至少保留 INV-3 下限。超限尾段能量中位数达到本歌曲参考 RMS P90 中位数的一半时，豁免封顶以保留真拖腔。 |
| 6. 全曲体检 | 检查演唱和逐字时间的顺序、越界、相邻句重叠和超过 1.5 秒的句内等待。残余 INV-3 塌缩与潜在静音扫色卡顿记入 `meta.json` 的 `timeline_warnings`，用于定位和复验。 |
| 7. ASS 渲染 | 为显示区间单独加最多 150 ms 的尾字留黄，同时为同轨下一事件留至少 20 ms 或在片尾截断。`PlayResY` 基准为 1080，`PlayResX = round(1080 × 视频宽 / 视频高)`。`KTV_RUBY` 按汉字词或字组分别测量宽度、定位和缩放，并随该行显示区间结束。 |

## 已知局限

常规真人演唱中，句首和句尾的中位误差较低。强电音、背景采样及和声仍可能生成类似主唱的声学证据，影响发声门控和重对齐。日语验证片段少于中英文，快唱、促音和持续音的细分边界仍有提升空间。v3.5 干净集的日语词首和词尾 MAE 分别为 **292.48 / 328.05 ms**，明显高于其他两语种，且均高于日语词边界约 50 ms 的误差中位数，反映出较重的误差长尾。

## 运行与冒烟测试

依赖沿用项目的 PyTorch、torchaudio、NumPy、pykakasi、pypinyin 和 FFmpeg。训练使用 MMS_FA 的 16 kHz 波形输入、无 star 的 28 类输出和 blank ID 0。完整冒烟测试优先使用 Torch Hub 中已缓存的原版权重。如果缓存缺失，自动使用同一架构族和词表的缩小模型做离线流程验证。也可以显式传入 `--smoke-tiny --device cpu`。

## 数据导出与训练命令

用训练清单和 v2 权重复现本次 v3 训练配置，输出到新的运行目录。

```powershell
python training/train_mms_ctc.py --train training/data_v2/train.jsonl --val training/data_v2/val.jsonl `
  --init-ckpt models/song-mms-v2.pt --enable-boundary-head --out-dir training/runs/song-mms-v3-repro `
  --device cuda --epochs 5 --freeze-layers 18 --batch-size 1 --grad-accum 4 --fp16 `
  --lr 1.5e-5 --weight-decay 0.01 --warmup-steps 100 --seed 42 --data-aug --balance-lang --early-stop-patience 3
```

也可从其他人工标注语料开始。

```powershell
python training/export_dataset.py --from-opencpop "training/raw_datasets/Opencpop" --out-dir training/data
python training/train_mms_ctc.py --train training/data/train.jsonl --val training/data/val.jsonl --out-dir training/runs/song-mms --fp16 --grad-accum 4 --data-aug
```

导出参数 `--from-output output`、`--from-opencpop DIR`、`--from-lab-dir DIR` 可以组合使用。Opencpop 读取转写文件的汉字字段，用与推理相同的拼音转换生成标签。导出 WAV 为 16 kHz 单声道 PCM16。清单的 `audio_path` 相对于清单文件，`tokens` 是 MMS_FA 拉丁字符序列，省略空格与 blank。导出按 `song_id` 分组切分，至少需要两首歌曲。训练也会检查两份清单之间是否有重复歌曲。

对于 HTK `.lab`，默认每段标签为整句，三列依次为 100ns 起点、终点和歌词。词级标签使用 `--lab-unit word`。Praat TextGrid 支持长版与短版文本格式，默认识别句层和词层。可用 `--tier` 指定歌词层，并用 `--lab-lang ja` 或 `--lab-lang en` 固定语言。仅含音素的标注需要先配套转换为词或歌词。默认假设每个同名音频和标注是一首歌。如果语料已拆成多个音频，请用 `--lab-song-map songs.json` 指定原始歌曲 ID。JSON 键为去扩展名的相对标注路径，值为同一原曲共用的 ID。

NUS-48E 可用 `--from-nus48e DIR --nus-dict DIR/cmudict.dict` 导入。保留镜像的 `corpus/<singer>/sing/` 和 `whisper_align/<singer>/sing/` 目录。导入器用 CMUdict 将文本与人工音素时间单调配对，句段和词边界均读取人工音素时间。补充文件中的 MMS 对齐时间不参与真值计算。相同歌曲编号的不同演唱者始终进入同一分组。与 `--from-output output --max-output-fraction 0.20` 组合时，缓存切片只加入训练，验证集完全来自开源语料。

三语训练可用 `--from-gtsinger DIR --from-nus48e DIR --exclude-blind-output output`。GTSinger 从歌唱片段的 JSON 或词级 TextGrid 读取人工边界，按规范化曲名合并不同演唱者与唱法，并确保三个语种都有独立歌曲进入验证集。NUS 已知曲名使用相同归组规则。这个模式禁止混入本地缓存，盲测目录只提供待排除的歌曲名。

缓存歌词只用于训练样本筛选，自动时间轴不会写成评估真值。提供人工时间标注时，导出额外字段 `truth`。其 `line` 和可选 `words` 内的每个条目包含 `text`、`start_s`、`end_s`，时间基于剪出的 WAV。评估时可以在词条目附上零起始的 `char_start` 和开区间 `char_end`，用来定位重复词或标注文本和歌词拼写不同的词。

训练逐条读入 WAV，避免填充影响 MMS_FA 的波形归一化。默认冻结 CNN、特征投影和前 16 层 Transformer。每轮记录验证 CTC 损失及拉丁标签 CER，按最低验证 CTC 损失选 `best.pt`。`last.pt` 是最后一轮权重。这两个文件可以直接用于推理，未保存优化器状态。单条训练长度限制为 0.4–15 秒。

`--balance-lang` 用每条样本所属语种样本数的倒数平方根做加权，并限制每条样本每轮最多出现五次。`--early-stop-patience 3` 会在验证损失连续三轮未下降时停止。`--batch-size` 大于 1 时，按时长分桶后组批，每条波形仍独立归一化；`--batch-seconds` 限制填充后的微批次总长度。

## 评估和推理

```powershell
python training/eval_benchmark.py --ckpt models/song-mms-v3.5.pt --reference-ckpt models/song-mms-v3.pt --manifest training/data_v2/val.jsonl --train-manifest training/data_v35/train.jsonl --robustness-stress --stress-seed 42 --report training/runs/song-mms-v35/eval_report_recheck.md
python training/eval_benchmark.py --ckpt models/song-mms-v3.5.pt --reference-ckpt models/song-mms-v3.pt --output-dir output
python auto_ktv.py "歌名" --aligner-ckpt models/song-mms-v3.5.pt
```

用带 `truth` 的清单量化句、词边界误差。缓存歌曲评估会复用 Demucs 人声，用相同的本地 ASR 锚点对比两版权重，并将报告写到 `training/eval_report.md`。首次执行缓存歌曲评估可能需要下载尚未缓存的 ASR 权重。避免用训练歌曲做最终对比。可通过 `--report` 指定报告路径。

## v3.5 数据与训练

[日语边界诊断](../docs/song-mms-v35-diagnosis.md)记录了 567 条日语基准片段的复算、离群误差贡献和仅 CTC 对照。

PJS 导出只读取 `pjs*_song.wav`，将 HTK 音素时间合并成假名拍，并在 `truth.morae` 写入精确的片段相对时间和字符索引。若原始标签末拍超出 WAV，仅保留有完整覆盖的假名拍。可在 PJS 根目录或其父目录放入 `pjs-manual-labels`，也可用 `--pjs-manual-labels DIR` 指定。提供手校版时优先同歌 v2 标签，其次手校 v1，找不到该歌的手校文件时使用原始标签。参见 [PJS 语料说明](https://sites.google.com/site/shinnosuketakamichi/research-topics/pjs_corpus) 和 [手校标签说明](https://github.com/UtaUtaUtau/pjs-manual-labels)。

从仓库根目录执行。将第一个参数路径替换为本机 PJS 解压位置。

```powershell
.\.venv\Scripts\python.exe training/export_dataset.py --from-pjs "<PJS_corpus_ver1.1 目录>" `
  --base-train-manifest training/data_v2/train.jsonl --benchmark-manifest training/data_v2/val.jsonl `
  --out-dir training/data_v35 --val-ratio 0.20 --base-dev-ratio 0.10 --seed 42 --workers 4
```

`data_v35/train.jsonl` 和 `data_v35/val.jsonl` 是开发集。PJS 及旧训练清单各自按歌曲切分再合并。原 3,568 条验证基准保留为最终对比，导出检查歌曲 ID 和完全相同的 PCM 波形。`pjs_train.jsonl` 和 `pjs_val.jsonl` 记录独立的 PJS 划分。

```powershell
.\.venv\Scripts\python.exe training/train_mms_ctc.py --train training/data_v35/train.jsonl --val training/data_v35/val.jsonl `
  --init-ckpt models/song-mms-v3.pt --enable-boundary-head --out-dir training/runs/song-mms-v35 `
  --device cuda --epochs 5 --freeze-layers 18 --batch-size 1 --grad-accum 4 --fp16 `
  --lr 1e-5 --seed 42 --balanced-lang-sampling --augment --mora-boundary-weight 0.25
```

`--balanced-lang-sampling` 尽量等分每个 epoch 的语种配额，并限制每条样本每轮最多五次。`--augment` 只用于训练输入，包括带直达声的稀疏混响、轻度滤波或饱和、窄带/打击乐样/有色噪声、增益及次级声路微延迟。输入样本数、直达声时间原点和标签保持一致。PJS 假名拍边界以较低权重作为辅助任务，与原有双头检查点兼容。

```powershell
.\.venv\Scripts\python.exe training/eval_benchmark.py --ckpt training/runs/song-mms-v35/last.pt `
  --reference-ckpt models/song-mms-v3.pt --manifest training/data_v2/val.jsonl `
  --train-manifest training/data_v35/train.jsonl --robustness-stress --stress-seed 42 `
  --device cuda --report training/runs/song-mms-v35/eval_report_last.md
```

压力项给两版权重施加相同的固定种子混响和 3–8 dB 干扰，另表显示结果。干净集维持原评分口径。
