# 数据手册

## 如何从一个点找到原始证据

在 `tables/summary.csv` 选择 `kind=width`、`level=1024`、`mode=T3`。这里宽度 d 为 1024，总参数量为 37,895,168。每个统计量由种子 101 至 106 的六行记录汇成。找到 `tables/individual.csv` 的 `d1024-T3-101` 后，打开 `runs/d1024-T3-101.json` 可以查看训练、验证和计时。相邻的 `.npz` 保存每次更新和每个评测块的数值。持久化模型见 `runs/weights/d1024-T3-101.tdl`。

若选择 `kind=slot`、`level=1048576`，先从同一行读取 `d`。同一个存储上限的五种格式可以对应五种宽度。宽度 96 的 INT4 同时属于同参数和一个同上限比较，只训练一次。种子、格式、宽度、学习率倍数一起标识独立训练。主目录学习率倍数是 1，另外两组原始记录分别位于 `lr_half/` 与 `lr_quarter/`。

## 汇总表

各 CSV 为带 BOM 的 UTF-8。空白表示无定义或未达到阈值。空间按字节保存，1 MiB = 1,048,576 字节，1 KiB = 1,024 字节。比例和准确率使用 0 至 1 或带符号小数，百分数需乘 100。计数不带百分比。规模为可训练标量的个数，含共享词嵌入一次。字符任务中每个 token 为词表中的一个字符。

| 文件，均在 tables/ | 每一行代表 | 主要字段 |
|---|---|---|
| summary.csv | 对照类型、档位、格式 | d、params、bytes、bits、n、各指标及区间 |
| individual.csv | 一次主实验或扩展训练 | id、seed、模型摘要、速度、质量、选模步骤、温度、重载差异 |
| paired.csv | 同一档的 T3 与一个基准 | 配对差、95% 区间、获胜种子数、速度比、容量比 |
| curves.csv | 一个档位和格式的一次验证点 | step、tokens、steady_s、train_bpc、val_bpc、val_ppl、val_acc |
| efficiency.csv、efficiency_choices.csv | 同档限时训练进度、全程平均及各次可见验证点 | time_cap_s、reached、last_step、chosen_step、val_ppl、trajectory_ppl、active_s |
| trends.csv | 全部档位中的一个基准和指标 | 逐种子斜率的平均与区间、起点、终点、同向步数 |
| primary_trends.csv | 原先 9 档宽度或 6 档存储的趋势 | 与 trends.csv 相同，未加入扩展档 |
| bounded.csv、bounded_choices.csv | 允许在给定上限内按验证集选宽度的摘要和逐次选择 | cap、options、widths 或 chosen、search_tokens 或 trials_tokens |
| targets.csv、target_choices.csv | 在同参数宽度序列中达到各验证 PPL 门槛的最小模型和逐次选择 | target、hits 或 qualified、widths 或 d、bytes、mean_tried 或 tried |
| lr_sensitivity.csv、lr_raw.csv、lr_selected.csv | 三种学习率的汇总、候选、各次验证选择 | rate 或 lr_mul、验证分数、测试分数、相对原值的变化 |
| lr_pairs.csv | 每个学习率倍率或按验证集选择后的三值与各基准配对差 | bpc_diff、bpc_lo、bpc_hi、bpc_wins、ood_bpc_diff、ppl_change |
| process_memory.csv | 一个配置和一个独立进程阶段 | arena、context、dedicated_peak、shared_peak、total_peak、source |
| integer_paths.csv | 固定模型的一个推理算子组合 | tier、mode、variant、matched_hash、ppl、两种吞吐和倍数 |
| resample_1024.csv、resample_4096.csv | 一个基准和一个测试段的配对差 | target_span、reps、mean、low、high、fraction_below_zero |
| resample_change_1024.csv、resample_change_4096.csv | 两端档位的配对差变化 | start、end、change、low、high |
| results.json、audit.json | 主结果集与完整性摘要 | 前者含六张主表及 info，后者为 info 的单独副本 |

### 对照类型与指标

- `kind=width` 的 `level` 为隐藏宽度，横轴用 `params = 36d² + 143d`。`kind=slot` 的 `level` 为槽容量，主结果的 `occupancy = bytes / level`。`bytes` 包含 24 字节头、缩放与保留的浮点参数，未含槽尾补零。`bits = 8 × bytes / params`。`resident` 为解码阶段模型本身在 GPU 上的字节数，不含文件头。FP16 的归一化向量提升到 FP32。
- `train_tps`、`prefill_tps`、`decode_tps` 分别为稳定训练、批量预填充与单路 KV 缓存解码的 CUDA 事件吞吐，单位为字符每秒。对应 `*_wall_tps` 为相同区间的主机同步墙钟吞吐。`decode_us` 为单字符平均微秒。单次推理用七组计时的中位数，跨种子再取中位数。`_min` 和 `_max` 是种子间范围。
- `steady_s` 为第 11 步起的累计训练设备秒数。`train_s` 从构建训练器计起，含初始化、验证、训练内导出、检查温度与等待，结束于释放训练工作区前。额外测试与推理测速记录在原始 `seconds` 内。`thermal_pause_s` 累加各次温控函数内部的暂停，不含用于首次读温度的调用耗时。
- `train_mem`、`prefill_mem`、`decode_mem` 为各阶段一次性分配并实际使用的 GPU 工作区。训练组成见原始 `train.memory.parts`，推理分配见 inference.py。`cuda_delta` 为前后两次 cudaMemGetInfo 报告的全卡可用存量之差，可能受其他进程影响。另见 Windows 独立进程复测。
- `bpc` 为每个目标字符的平均负对数似然，底为 2，越低越好。`ppl = 2^bpc`。`acc` 为最高分字符命中比例。`ood_` 前缀表示另一位作者的段落。主表的 PPL 由各种子平均 BPC 换算。原始 JSON 中 `nll`、`val`、`train` 的底为 e。`best_step` 来自验证集，`final_train_bpc` 为最后一个验证间隔内在线训练损失。`clip` 为梯度范数超过 1 的更新比例。`zero_rate` 只统计低位投影的零代码，浮点路径未计数。
- `hits80`、`hits70`、`hits65` 为验证 PPL 曾达到 8、7、6.5 的种子数。`steps70`、`seconds70` 等只对达到目标的种子取中位数。每 200 步做一次验证，不能推断两次验证之间的达标时刻。首 10 次更新计入步数，未计入稳定设备秒数。
- `target_choices.csv` 从 11 档同参数对照中逐一尝试，`tried` 记为第一个满足验证条件的档位序号。失败时为 11 且 `qualified=0`，模型字段留空。`targets.csv` 的 `mean_tried` 和 `mean_search_tokens` 包含失败，质量、大小、显存、速度只汇总成功样本。该分析使用完整文件大小，不补零。
- `efficiency.csv` 的 `time_cap_s` 为同档最快完成全程的训练活动时间，包含最初 10 步和图构建。`time_diff` 为限时验证 BPC 的配对差，`trajectory_diff` 为所有 12 个验证点等权平均 BPC 的配对差，方向均为三值减本行模型。`last_step` 只计已到达的完整验证点。两种分析的限制见 [扩展说明](EXTENSION.md)。
- `kv_mean_tv` 比较同一段 64 个输入的全序列计算和 KV 缓存逐字计算。每个位置以两组概率的绝对差之和除以 2，再取位置平均。`kv_agree` 为最高分字符一致比例。`reload_gap` 是最优检查点回读后与原始验证损失的绝对差。
- `paired.csv` 的 `*_diff` 为 T3 减去对应基准，`_lo` 和 `_hi` 为按种子配对的双侧 95% t 区间。`ppl_change` 为 T3 与基准的 PPL 比减 1。`*_saving_factor` 为基准用量除以 T3 用量，`*_tps_ratio` 为 T3 的吞吐中位数除以基准中位数，`*_paired_median` 先逐种子算比再取中位数。`*_wins` 为严格更好的种子数，相同不计胜。
- `paired.csv` 中 `*_tps_paired_geomean`、`*_tps_paired_lo`、`*_tps_paired_hi` 给出配对吞吐比的几何均值和 95% 区间。计算时对同种子的吞吐比取 log₂，求 t 区间后再做反变换。`bpc_loo_min` 与 `bpc_loo_max` 为逐一删除一个种子时剩下五次的平均 BPC 差的最小值与最大值。`summary.csv` 中 `ppl_min`、`ppl_max` 给出各次测试 PPL 范围，`bpc_sd` 为种子间样本标准差。
- `trends.csv` 对 BPC 和命中比例使用差值。对速度使用 log₂(T3 吞吐 / 基准吞吐)，对大小与显存使用 log₂(基准用量 / T3 用量)。斜率对应参数量或容量每翻倍一次。`favorable_steps` 统计相邻档位均值向有利方向变化的次数。`change` 是终点减起点。多个档位的区间没有做多重比较校正。
- 移动块重采样对训练种子和同一段文本的连续窗口同时有放回抽样，所有格式共享重采样位置。窗口为连续 16 或 64 个长度 64 的块，末端循环衔接，总计 4,096 次。区间为 2.5% 至 97.5% 分位数。`fraction_below_zero` 是负差的重采样比例，不能直接解释为胜出概率。窗口抽样不等于从更多新作者取样。

## 原始记录与复算

主试验与学习率试验的每次训练各有一对同名文件。JSON 含超参、实际起止 UTC 时间、`train.ids` 下的初值和采样摘要、验证轨迹、最优检查点、测试和迁移评分、环境、模型文件和归档的 SHA-256。`slots` 保存定长文件摘要。学习率补测的 `infer` 为空。NPZ 不含 Python 对象，无需打开 pickle。

    import numpy as np
    with np.load("runs/d1024-T3-101.npz", allow_pickle=False) as f:
        print(f["train"].shape)                          # 2400 × 2，损失与裁剪前梯度范数
        print(f["test_nll"].mean() / np.log(2))          # 测试 BPC
        print(np.exp(f["test_nll"].mean()))              # 单次测试 PPL
        print(f["test_hits"].sum() / (1742 * 64))        # 命中比例

`valid`、`test`、`dickens` 三段各有 1,742 个等长块的平均自然对数损失 `_nll` 与整数命中数 `_hits`。每一段为 111,488 次预测。所有种子和格式共享各段文本。

- `memory/` 中每一个 JSON 对应一次独立进程重放。`samples` 保留上下文初建、工作区分配、图捕获、运行与释放后的同步读数。`dedicated_peak` 是释放前专用显存采样最大值，含上下文和库。共享显存与提交量分别取峰，三项可能出现在不同时间。`source` 标识正式训练过程重放、已选模型或同尺寸初始权重。所有此类读数只用于容量核对。
- `arithmetic/` 中每个模型各有一份补测记录，按算子分组，含评分和四轮测速。`matched_hash` 表明补测的权重与主记录的字节摘要是否一致。所有同一行组中的算子均复用相同的文件。详见 [算子说明](ARITHMETIC.md)。
- `checks/` 含 CPU、GPU、浏览器交叉核对。`cpu_replay.json` 为 10 个网页模型的全测试段对照，`stream_replay.json` 为 21 个部署模型的部分块独立核验，含每块的 CPU 损失和命中数。`reference_40.json` 和 `reference_96.json` 为两套宽度的前向、梯度和 AdamW 首步对照。`SHA256SUMS` 覆盖发布目录内原始文件及生成物，清单本身除外。`python check_files.py` 只读校验，不访问网络。

## 模型与语料

`.tdl` 使用 TDL1 小端序，头部由 4 字节魔数、4 字节结构名、4 字节格式名、32 位宽度、32 位负载长度和 CRC32 组成。CRC32 覆盖前 20 字节及负载。张量按 `spec.layout` 顺序排列。量化矩阵先保存每个输出行的 FP32 缩放，再按行展开编码。INT4 将 −7 至 +7 偏移成 0 至 14，低半字节优先。T3 将 −1、0、+1 映射为 0、1、2，每五项以 1、3、9、27、81 加权合为一字节。每个矩阵单独补齐尾码。`.slot` 末尾只能补零，实际推理读取到负载结束。

- [Tiny Shakespeare 源文件](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt) 对应 `data/tiny.txt`。原始 SHA-256 为 `86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed`。分段与训练词表见 `spec.corpus`。
- [Project Gutenberg 第 98 号《双城记》](https://www.gutenberg.org/ebooks/98) 仅用于迁移评测。包内保留数值结果，复训时可运行 `python prepare_data.py --fetch`。实测原始文本的 SHA-256 为 `d54c2b80d40a40b982cd88852c6180bb944d95acdb028af3d0e01a1750681784`，归一化后的字符索引为 `0d315c9c2f21cb7808efa62ef142574198c4a6261b3431eee40486bb214891eb`。版本变化导致字符索引不一致时脚本停止，避免换一份数据后误作相同条件。
