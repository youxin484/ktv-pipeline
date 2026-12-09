# KTV 双行字幕抢跑诊断与改造方案

**优先把演唱时间和字幕显示时间拆开，再用人声证据确定每句的扫色起止。** 双行可以同时显示，但下一句的预读、上一句的留屏，都不应拉伸或平移任何一句的 `\kf` 时间。LRC 和 ASR 文本匹配负责定位候选句，假名拍数负责分配缺少证据的字间时长。

本次终端读取被环境策略拦截，桌面读取工具也未能启动，未能打开 [ktv_pipeline.py](<F:/deepseek工作流/ktv-pipeline/ktv_pipeline.py>)。以下根据你给出的链路做函数级诊断和设计。具体分支、参数、调用顺序与根因仍需对照源码确认。本次未修改文件，也未运行项目或复现样片。

## 1. 为什么抢跑会换句子复发

| 环节 | 假设在哪里失效 |
|---|---|
| `transcribe_audio` → `align_lines` | **文本对得上，时间未必对得上。** stable-ts 的词起点可能偏早，ASR 段首也可能合并前一句尾音或跨过间奏。模型纠错如果增删、合并或拆分文本，修订后的字符也不能按原位置直接继承词时间。重复副歌里，同一句歌词可能有多个高分匹配，选错一次就会把整句锚到另一次演唱。stable-ts 文档也明确讨论了词起点偏早和静音修正的局限。 [stable-ts 时间调整文档](https://github.com/jianfch/stable-ts/blob/main/README.md#silence-suppression) |
| `entries_from_segments` / `entries_from_lrc` | **ASR 段、歌词行和演唱乐句通常不是一一对应。** 一段 ASR 可能包含两行，一行也可能跨多个 ASR 段。LRC 行时间适合找附近的乐句。如果把下一行的时间直接当成本行唱完的时间，句间休止就会被计入扫色预算。如果覆盖率阈值还控制整首歌切换时间来源，小幅文本变化就可能让大量行改走另一套时钟。 |
| `calibrate_lrc_offset` | **两个正确锚点也只能约束两端。** 例如两端都是 `10.0 s` 和 `30.0 s`，线性插值会把标在 `20.0 s` 的中间句放到 `20.0 s`。如果这版音频实际在 `21.2 s` 开唱，中间句依然早 `1.2 s`。换气、拖拍、间奏和版本剪辑会让两锚点之间的误差变化。误配锚点则会把误差传给相邻插值段。若对首末锚点以外继续沿用局部斜率，误差还能随外推距离放大。 |
| `apply_ja_kana_timing` / `mora_weight_entries` | **假名拍数给出相对权重，无法指出这一拍何时唱。** 一个元音可能拖过多个音符，后面的几拍却在很短时间内唱完。如果均匀按拍分配，首字即使对齐，长音后的字仍可能提前。同行尾给得过短会把后半句整体压快。行尾给得过长也可能让部分字拖后，具体方向取决于边界和停顿的位置。 |
| `postprocess_entries` / `build_ass` | **跨轨显示重叠和演唱区间重叠是两件事。** 若后处理为了双行布局而削短上一句，再按缩短的时长重算 `\kf`，上一句后半段就会提早。若为了预读提前 `Dialogue.Start`，同时仍从事件起点直接累计 `\kf`，下一句也会跟着提前。真实对唱需要保留各自的演唱区间。ASS 的 `\kf` 以厘秒计时，缺少显式 `\kt` 时，后续音节起点由前面的时长累加。 [Aegisub ASS karaoke 标签规范](https://aegisub.org/docs/latest/ass_tags/#karaoke-effect) |

“每次换不同句子”值得单独查。**先固定同一份 ASR JSON、纠错歌词和 LRC 响应，连续跑纯时间分配。** 如果结果一致，再逐项解冻上游，查看首次变化出现在覆盖率分支、重复句匹配还是原始词时间。如果固定输入仍不一致，就先排查排序、同分决策和后处理顺序。这个实验能区分结构性时间误差和跨次波动，无需先猜 stable-ts 或纠错模型是哪一方引起的。

## 2. 更稳的算法：以人声活动区间为骨架

**输入**需要最终用于渲染的音频、同一时间基准的人声轨（如有）、按顺序排列的校正歌词和假名分组、带起止时间的 ASR 词或段，以及可选 LRC。优先在人声轨提取特征，并核对它和成片音轨的起点及长度。只有混音时，应降低单靠能量或音高判边界的置信度。

1. **先找人声候选区间。** 约每 `10 ms` 提取对数能量、频带能量变化与 F0 置信度，将 VAD 概率映射到同一时间轴。用滞回阈值和最小持续时间消除抖动。允许有能量变化且紧邻元音的无声辅音成为起点。用有声支持的持续 F0 辅助保留弱长音。长停顿、伴奏和孤立呼吸单独处理。只看 F0 会漏掉无声辅音，只看能量会把伴奏瞬态当做人声。 [ISMIR 演唱起音研究](https://archives.ismir.net/ismir2008/paper/000127.pdf)
2. **按整首歌顺序将歌词分给候选区间。** 用单调动态规划联合考虑局部 ASR 文本、LRC 时间先验、候选边界证据和宽松的句长约束。允许一行跨多个短人声段，也允许一段连续人声在内部候选边界分给相邻两行。允许跳过伴唱、ASR 漏词和未匹配的歌词。重复句用前后文和全局顺序消歧。最优和次优路径过于接近时，标记低置信。
3. **在每句内部放置扫色边界。** 保留已匹配且有声学支持的词级锚点。两个锚点之间，用假名拍数给出初始分配，再在小窗口内寻找合适的起音或能量变化点。沿有效人声区间分配进度，长休止期间冻结扫色。对跨多个音符的长元音，允许一个字持续扫色。对证据不足的句子保留静态预读并记录原因，单独统计这类降级。
4. **最后才安排双行显示。** 同一个条目保留 `display_start/end`、`sing_start/end` 和逐字绝对边界。先量化绝对边界到厘秒，再相减得到 `\kf` 时长，避免逐字独立舍入累积。预读延时和句中停顿可用目标渲染器实测支持的 `\kt` 表达。另一个兼容办法是用同位置的静态事件预读，在实际开唱时接入扫色事件。 [Aegisub ASS karaoke 标签规范](https://aegisub.org/docs/latest/ass_tags/#karaoke-effect)

```text
features = extract_vocal_features(audio, vocal_stem)
regions, boundaries = detect_vocal_activity(features)
priors = match_text_in_order(lyrics, asr_words, lrc)

assignments = monotone_dp(
    lyrics, regions, boundaries, priors,
    allow_skips=True, allow_split_and_merge=True,
)

for line, assignment in assignments:
    if assignment.is_ambiguous:
        emit_static_preview(line, reason=assignment.reason)
        continue

    sing_start, sing_end = refine_edges(assignment, features)
    word_anchors = supported_word_anchors(line, assignment, asr_words)
    glyph_boundaries = distribute_mora(
        line, sing_start, sing_end, word_anchors,
        vocal_regions=assignment.regions, pause_progress_in_gaps=True,
    )
    emit_line(line, sing_start, sing_end, glyph_boundaries)

schedule_two_row_display()
serialize_ass_from_absolute_boundaries()
```

能量、F0 和 VAD 足以给**句起、句尾和停顿**加约束。若验收发现句起已经稳定，但长音后的字仍频繁提前，下一步才需要引入日语音素级强制对齐。把每个音高变化当成一个字的起点，会在滑音、颤音和一字多音时重新引入跳字。

## 3. 最小改动和量化验收

最小可交付版本可以集中在 `ktv_pipeline.py`，先保留现有转写、歌词纠错和 LRC 回退入口。优先做前三项，随后再把完整的单调分配接入。

| 优先级 | 函数 | 建议改动 |
|---|---|---|
| 1 | `postprocess_entries`、`build_ass` | 分开显示窗口与扫色边界。跨轨消重只处理显示，ASS 从绝对扫色边界生成 `\kf`。用一条有预读、上一条仍在拖尾的样例逐帧核对。 |
| 2 | `align_lines`、`calibrate_lrc_offset` | 记录候选锚点的文本分数、次优差距、来源和拒绝原因。只在同一版本、顺序一致且两端可信的锚点之间做有界插值。超出锚点范围时，用稳健全局偏移产生搜索窗口，再用局部人声确认。没有足够证据时降低置信度，避免沿用末段斜率。 |
| 3 | `transcribe_audio`、`entries_from_segments`、`entries_from_lrc` | 复用或保留原始 ASR 词时轴和置信度，让两个入口共享一次人声活动分析。在候选窗口内找实际起唱和收尾。下一行时间只参与限定搜索，尾锚不足的行记录来源及置信度。 |
| 4 | `apply_ja_kana_timing`、`mora_weight_entries` | 只在已确定的演唱范围内补齐缺失边界。固定有效词锚，按可唱区间分配剩余拍数，显式保留句中停顿。 |

**先冻结一组 A/B 输入，比较同一行在四个阶段的绝对时间**，依次记录原始候选、锚点校正后、后处理后和最终渲染。样本要覆盖 ASR 主路径、LRC 回退、重复副歌、末锚后拖尾、长间奏和交叉预读。人工独立标注句首最早可辨认的歌词发音及末音结束，另抽样标注句中几个字的起点。按歌词行序号和副歌出现次数配对，避免重复句互相抵消错误。

| 指标 | 计算口径与建议试点门槛 |
|---|---|
| 句首抢跑 | `Δ = 渲染首字开始扫色 − 人工标注起唱`，负值为抢跑。报告 P5、P50、P95、绝对误差 P90，以及早于 `150 ms` 的比例。试点可要求该比例相对基线减半，同时绝对误差 P90 改善，避免统一延时掩盖问题。 |
| 句尾和逐字漂移 | 同样统计末字扫完和抽样字起点的有符号误差，分别看长音后、换气后和最后一个锚点之后。单列长休止内误扫比例，以及红线样例是否发生跨轨压缩。 |
| ASR 段中点文本一致率 | 在固定的参考 ASR 段中点读取**正在扫色**的歌词行，经假名、标点规范化后计算文本相似度。分母固定，无活动行计未命中，跨歌词行的 ASR 段单列。参与过锚点拟合的 ASR 只适合做内部诊断。用留出段或独立参考测一致率，人工起唱标注仍是抢跑的主判据。 |
| 覆盖率与可复现性 | 报告有扫色的歌词行比例、低置信降级比例和错配副歌次数。固定中间输入重复跑，要求行映射及序列化后的时间完全一致。用实际成片渲染器核查首字扫色帧，将视频帧率和 ASS 的 `10 ms` 时间粒度计入判定。 |

最先值得核对的是 `postprocess_entries` 是否改动了扫色跨度，以及 `build_ass` 是否把预读起点当作 `\kf` 起点。这两个点用一小段成片和同一行的中间时间就能定位。若两处都对，再沿 `calibrate_lrc_offset` 回查抢跑行使用的两个锚点、重复句匹配和端点外推。
tokens used
25,399
# KTV 双行字幕抢跑诊断与改造方案

**优先把演唱时间和字幕显示时间拆开，再用人声证据确定每句的扫色起止。** 双行可以同时显示，但下一句的预读、上一句的留屏，都不应拉伸或平移任何一句的 `\kf` 时间。LRC 和 ASR 文本匹配负责定位候选句，假名拍数负责分配缺少证据的字间时长。

本次终端读取被环境策略拦截，桌面读取工具也未能启动，未能打开 [ktv_pipeline.py](<F:/deepseek工作流/ktv-pipeline/ktv_pipeline.py>)。以下根据你给出的链路做函数级诊断和设计。具体分支、参数、调用顺序与根因仍需对照源码确认。本次未修改文件，也未运行项目或复现样片。

## 1. 为什么抢跑会换句子复发

| 环节 | 假设在哪里失效 |
|---|---|
| `transcribe_audio` → `align_lines` | **文本对得上，时间未必对得上。** stable-ts 的词起点可能偏早，ASR 段首也可能合并前一句尾音或跨过间奏。模型纠错如果增删、合并或拆分文本，修订后的字符也不能按原位置直接继承词时间。重复副歌里，同一句歌词可能有多个高分匹配，选错一次就会把整句锚到另一次演唱。stable-ts 文档也明确讨论了词起点偏早和静音修正的局限。 [stable-ts 时间调整文档](https://github.com/jianfch/stable-ts/blob/main/README.md#silence-suppression) |
| `entries_from_segments` / `entries_from_lrc` | **ASR 段、歌词行和演唱乐句通常不是一一对应。** 一段 ASR 可能包含两行，一行也可能跨多个 ASR 段。LRC 行时间适合找附近的乐句。如果把下一行的时间直接当成本行唱完的时间，句间休止就会被计入扫色预算。如果覆盖率阈值还控制整首歌切换时间来源，小幅文本变化就可能让大量行改走另一套时钟。 |
| `calibrate_lrc_offset` | **两个正确锚点也只能约束两端。** 例如两端都是 `10.0 s` 和 `30.0 s`，线性插值会把标在 `20.0 s` 的中间句放到 `20.0 s`。如果这版音频实际在 `21.2 s` 开唱，中间句依然早 `1.2 s`。换气、拖拍、间奏和版本剪辑会让两锚点之间的误差变化。误配锚点则会把误差传给相邻插值段。若对首末锚点以外继续沿用局部斜率，误差还能随外推距离放大。 |
| `apply_ja_kana_timing` / `mora_weight_entries` | **假名拍数给出相对权重，无法指出这一拍何时唱。** 一个元音可能拖过多个音符，后面的几拍却在很短时间内唱完。如果均匀按拍分配，首字即使对齐，长音后的字仍可能提前。同行尾给得过短会把后半句整体压快。行尾给得过长也可能让部分字拖后，具体方向取决于边界和停顿的位置。 |
| `postprocess_entries` / `build_ass` | **跨轨显示重叠和演唱区间重叠是两件事。** 若后处理为了双行布局而削短上一句，再按缩短的时长重算 `\kf`，上一句后半段就会提早。若为了预读提前 `Dialogue.Start`，同时仍从事件起点直接累计 `\kf`，下一句也会跟着提前。真实对唱需要保留各自的演唱区间。ASS 的 `\kf` 以厘秒计时，缺少显式 `\kt` 时，后续音节起点由前面的时长累加。 [Aegisub ASS karaoke 标签规范](https://aegisub.org/docs/latest/ass_tags/#karaoke-effect) |

“每次换不同句子”值得单独查。**先固定同一份 ASR JSON、纠错歌词和 LRC 响应，连续跑纯时间分配。** 如果结果一致，再逐项解冻上游，查看首次变化出现在覆盖率分支、重复句匹配还是原始词时间。如果固定输入仍不一致，就先排查排序、同分决策和后处理顺序。这个实验能区分结构性时间误差和跨次波动，无需先猜 stable-ts 或纠错模型是哪一方引起的。

## 2. 更稳的算法：以人声活动区间为骨架

**输入**需要最终用于渲染的音频、同一时间基准的人声轨（如有）、按顺序排列的校正歌词和假名分组、带起止时间的 ASR 词或段，以及可选 LRC。优先在人声轨提取特征，并核对它和成片音轨的起点及长度。只有混音时，应降低单靠能量或音高判边界的置信度。

1. **先找人声候选区间。** 约每 `10 ms` 提取对数能量、频带能量变化与 F0 置信度，将 VAD 概率映射到同一时间轴。用滞回阈值和最小持续时间消除抖动。允许有能量变化且紧邻元音的无声辅音成为起点。用有声支持的持续 F0 辅助保留弱长音。长停顿、伴奏和孤立呼吸单独处理。只看 F0 会漏掉无声辅音，只看能量会把伴奏瞬态当做人声。 [ISMIR 演唱起音研究](https://archives.ismir.net/ismir2008/paper/000127.pdf)
2. **按整首歌顺序将歌词分给候选区间。** 用单调动态规划联合考虑局部 ASR 文本、LRC 时间先验、候选边界证据和宽松的句长约束。允许一行跨多个短人声段，也允许一段连续人声在内部候选边界分给相邻两行。允许跳过伴唱、ASR 漏词和未匹配的歌词。重复句用前后文和全局顺序消歧。最优和次优路径过于接近时，标记低置信。
3. **在每句内部放置扫色边界。** 保留已匹配且有声学支持的词级锚点。两个锚点之间，用假名拍数给出初始分配，再在小窗口内寻找合适的起音或能量变化点。沿有效人声区间分配进度，长休止期间冻结扫色。对跨多个音符的长元音，允许一个字持续扫色。对证据不足的句子保留静态预读并记录原因，单独统计这类降级。
4. **最后才安排双行显示。** 同一个条目保留 `display_start/end`、`sing_start/end` 和逐字绝对边界。先量化绝对边界到厘秒，再相减得到 `\kf` 时长，避免逐字独立舍入累积。预读延时和句中停顿可用目标渲染器实测支持的 `\kt` 表达。另一个兼容办法是用同位置的静态事件预读，在实际开唱时接入扫色事件。 [Aegisub ASS karaoke 标签规范](https://aegisub.org/docs/latest/ass_tags/#karaoke-effect)

```text
features = extract_vocal_features(audio, vocal_stem)
regions, boundaries = detect_vocal_activity(features)
priors = match_text_in_order(lyrics, asr_words, lrc)

assignments = monotone_dp(
    lyrics, regions, boundaries, priors,
    allow_skips=True, allow_split_and_merge=True,
)

for line, assignment in assignments:
    if assignment.is_ambiguous:
        emit_static_preview(line, reason=assignment.reason)
        continue

    sing_start, sing_end = refine_edges(assignment, features)
    word_anchors = supported_word_anchors(line, assignment, asr_words)
    glyph_boundaries = distribute_mora(
        line, sing_start, sing_end, word_anchors,
        vocal_regions=assignment.regions, pause_progress_in_gaps=True,
    )
    emit_line(line, sing_start, sing_end, glyph_boundaries)

schedule_two_row_display()
serialize_ass_from_absolute_boundaries()
```

能量、F0 和 VAD 足以给**句起、句尾和停顿**加约束。若验收发现句起已经稳定，但长音后的字仍频繁提前，下一步才需要引入日语音素级强制对齐。把每个音高变化当成一个字的起点，会在滑音、颤音和一字多音时重新引入跳字。

## 3. 最小改动和量化验收

最小可交付版本可以集中在 `ktv_pipeline.py`，先保留现有转写、歌词纠错和 LRC 回退入口。优先做前三项，随后再把完整的单调分配接入。

| 优先级 | 函数 | 建议改动 |
|---|---|---|
| 1 | `postprocess_entries`、`build_ass` | 分开显示窗口与扫色边界。跨轨消重只处理显示，ASS 从绝对扫色边界生成 `\kf`。用一条有预读、上一条仍在拖尾的样例逐帧核对。 |
| 2 | `align_lines`、`calibrate_lrc_offset` | 记录候选锚点的文本分数、次优差距、来源和拒绝原因。只在同一版本、顺序一致且两端可信的锚点之间做有界插值。超出锚点范围时，用稳健全局偏移产生搜索窗口，再用局部人声确认。没有足够证据时降低置信度，避免沿用末段斜率。 |
| 3 | `transcribe_audio`、`entries_from_segments`、`entries_from_lrc` | 复用或保留原始 ASR 词时轴和置信度，让两个入口共享一次人声活动分析。在候选窗口内找实际起唱和收尾。下一行时间只参与限定搜索，尾锚不足的行记录来源及置信度。 |
| 4 | `apply_ja_kana_timing`、`mora_weight_entries` | 只在已确定的演唱范围内补齐缺失边界。固定有效词锚，按可唱区间分配剩余拍数，显式保留句中停顿。 |

**先冻结一组 A/B 输入，比较同一行在四个阶段的绝对时间**，依次记录原始候选、锚点校正后、后处理后和最终渲染。样本要覆盖 ASR 主路径、LRC 回退、重复副歌、末锚后拖尾、长间奏和交叉预读。人工独立标注句首最早可辨认的歌词发音及末音结束，另抽样标注句中几个字的起点。按歌词行序号和副歌出现次数配对，避免重复句互相抵消错误。

| 指标 | 计算口径与建议试点门槛 |
|---|---|
| 句首抢跑 | `Δ = 渲染首字开始扫色 − 人工标注起唱`，负值为抢跑。报告 P5、P50、P95、绝对误差 P90，以及早于 `150 ms` 的比例。试点可要求该比例相对基线减半，同时绝对误差 P90 改善，避免统一延时掩盖问题。 |
| 句尾和逐字漂移 | 同样统计末字扫完和抽样字起点的有符号误差，分别看长音后、换气后和最后一个锚点之后。单列长休止内误扫比例，以及红线样例是否发生跨轨压缩。 |
| ASR 段中点文本一致率 | 在固定的参考 ASR 段中点读取**正在扫色**的歌词行，经假名、标点规范化后计算文本相似度。分母固定，无活动行计未命中，跨歌词行的 ASR 段单列。参与过锚点拟合的 ASR 只适合做内部诊断。用留出段或独立参考测一致率，人工起唱标注仍是抢跑的主判据。 |
| 覆盖率与可复现性 | 报告有扫色的歌词行比例、低置信降级比例和错配副歌次数。固定中间输入重复跑，要求行映射及序列化后的时间完全一致。用实际成片渲染器核查首字扫色帧，将视频帧率和 ASS 的 `10 ms` 时间粒度计入判定。 |

最先值得核对的是 `postprocess_entries` 是否改动了扫色跨度，以及 `build_ass` 是否把预读起点当作 `\kf` 起点。这两个点用一小段成片和同一行的中间时间就能定位。若两处都对，再沿 `calibrate_lrc_offset` 回查抢跑行使用的两个锚点、重复句匹配和端点外推。
