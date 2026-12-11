# MMS_FA 歌声对齐微调

依赖沿用项目的 PyTorch、torchaudio、NumPy、pykakasi、pypinyin 和 FFmpeg。训练使用 MMS_FA 的 16 kHz 波形输入、无 star 的 28 类输出和 blank ID 0。完整冒烟测试优先使用 Torch Hub 中已缓存的原版权重。如果缓存缺失，自动使用同一架构族和词表的缩小模型做离线流程验证。也可以显式传入 `--smoke-tiny --device cpu`。

## 数据和训练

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
python training/eval_benchmark.py --ckpt training/runs/song-mms/best.pt --manifest training/data/val.jsonl
python training/eval_benchmark.py --ckpt training/runs/song-mms/best.pt --output-dir output
python auto_ktv.py "歌名" --aligner-ckpt training/runs/song-mms/best.pt
```

用带 `truth` 的清单量化句、词边界误差。缓存歌曲评估会复用 Demucs 人声，用相同的本地 ASR 锚点对比两版权重，并将报告写到 `training/eval_report.md`。首次执行缓存歌曲评估可能需要下载尚未缓存的 ASR 权重。避免用训练歌曲做最终对比。可通过 `--report` 指定报告路径。
