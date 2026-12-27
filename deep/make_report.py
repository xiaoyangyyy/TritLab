"""Generate the Chinese report from the actual paired results, including measured latencies."""

import json
import statistics as st
from pathlib import Path

root = Path("results")


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


s = read(root / "summary.json")
g = s["groups"]
N = s["speed-native"]["results"]
P = s["speed-torch"]["tasks"]
logic = s["reason"]
gpu = read(root / "checks" / "recheck_gpt.json")
cnn_check = read(root / "checks" / "recheck_cnn.json")
heads = read(root / "checks" / "recheck_heads.json")
gcn_check = read(root / "checks" / "recheck_graph.json")
js = read(root / "checks" / "js.json")
native = s["native"]
total = sum(v["items"] for v in [gpu, cnn_check, heads, gcn_check])
err = sum(v["errors"] for v in [gpu, cnn_check, heads, gcn_check])
W = g["gpt-96-2400"]["rows"]
C = g["cnn-16-2200"]["rows"]
A = g["gcn-32-20"]["rows"]
B = g["cap"]["rows"]
labels = {
    "FP32": "常规 FP32",
    "FP16": "FP16 存储",
    "T3": "三值 T3",
    "W4": "4 位 W4",
    "W8": "8 位 W8",
    "B1": "正负二值 B1",
    "PTQ": "直接转三值",
    "Cal": "转换后校准",
}


def pct(x):
    return f"{x * 100 + 1e-12:.2f}%"


def acc(d, k):
    return pct(d[k]["acc"]["mean"]) if k in d else "未测"


def pp(d, k):
    return f"{d[k]['ppl']['mean']:.3f}"


def interval(row, m=1, d=3):
    return f"{row['mean'] * m:+.{d}f} [{row['lo'] * m:+.{d}f}, {row['hi'] * m:+.{d}f}]"


def us(x):
    return f"{x['median_us']:.2f}"


def table(rows):
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in rows)


accuracy = table(
    [
        [labels[k], pp(W, k), acc(W, k), acc(C, k), acc(A, k)]
        for k in ["FP32", "FP16", "W8", "W4", "T3", "B1", "PTQ"]
    ]
)
sizes = table(
    [
        [
            n,
            f"{r['FP32']['bytes']:,}",
            f"{r['T3']['bytes']:,}",
            f"{r['T3']['shrink']:.2f} 倍",
            pct(r["T3"]["zero_rate"]),
        ]
        for n, r in [("字符 Transformer", W), ("服饰 CNN", C), ("引文 GCN", A)]
    ]
)
budget = table(
    [
        [
            labels[k],
            v["width"],
            f"{v['floats'] + v['quantized']:,}",
            f"{v['bytes']:,}",
            pp(B, k),
            acc(B, k),
        ]
        for k in ["FP32", "FP16", "W8", "W4", "T3", "B1"]
        if (v := B[k])
    ]
)
graph = table(
    [
        [b, *[acc(g["gcn-32-" + str(b)]["rows"], k) for k in ["FP32", "W8", "T3", "B1"]]]
        for b in [2, 5, 10, 20]
    ]
)
des = {
    "MLP": "旧版 MLP",
    "cnn": "1D CNN",
    "gnn": "GNN",
    "attention": "Transformer",
    "rules": "已知三值公式",
    "boolean": "布尔规则加有效位",
}
bridge = table(
    [
        [
            des[k],
            pct(v["seen"]["mean"]),
            pct(v["held"]["mean"]),
            pct(logic["fp32-all27"][k]["held"]["mean"]) if k in logic["fp32-all27"] else "未重复训练",
        ]
        for k, v in logic["fp32-latent"].items()
    ]
)
native_table = table(
    [
        [
            k,
            f"{v['resident_weights']:,}",
            us(v),
            f"{v['p10_us']:.2f} – {v['p90_us']:.2f}",
            f"{v['median_ratio']:.2f} 倍",
        ]
        for k in ["FP32", "FP16", "W8", "W4", "T3", "B1", "T3A8", "T3-expanded"]
        if (v := N[k])
    ]
)
torch_table = table(
    [
        [label, *[us(P[k]["results"][m]) for m in ["FP32", "W8", "T3", "B1"]]]
        for k, label in [
            ("cnn-1", "CNN 单张"),
            ("cnn-32", "CNN 一批 32 张"),
            ("gcn", "GCN 整图"),
            ("gpt", "Transformer 整块 64 字符"),
        ]
    ]
)
a8 = [row for k, row in native.items() if k.endswith("T3A8")]
t3 = [row for k, row in native.items() if k.endswith("-T3")]
if len(a8) != 6 or len(t3) != 6:
    raise ValueError("Full native audit required")
a8p = st.mean(x["ppl"] for x in a8)
dif = sum(v["disagree_with_torch"] for v in t3)
all_native = sum(v["count"] for v in t3)
ed = s["graph"]["trials"]
mean_noedge = pct(st.mean(r["correct"][0] / r["count"] for r in ed if r["mode"] == "T3"))
fast = "快" if N["T3"]["median_us"] < N["FP32"]["median_us"] else "慢"
report = f"""# TritLab Deep　常规深度网络采用三值权重，效果如何

**固定网络结构，三值权重明显减小文件，但三个任务的平均质量都低于 FP32。固定文件预算，较宽的三值 Transformer 胜过较窄的 FP32，在本次实验中与 4 位权重难分高下。** 这是压缩方式和模型容量之间的取舍。没有观察到把数值改成三值就能获得稳定的推理或少样本学习优势。

[打开离线实验台](TritLab-Deep.html) 可切换同宽度、同文件上限，输入英文测试下一个字符，遮挡图片，检查邻居信息和缺失证据。浏览器中的单例使用种子 101。下表始终汇总全部规定种子。

## 一　先把“二进制”和“二值权重”分开

四类计算都在普通二进制计算机上进行。FP32 是日常浮点网络基线。B1 的权重代码只有 −1 和 +1。T3 额外允许 0，表示该连接在这一步没有数值贡献。它不自动获得“未知”这类逻辑含义。W8、W4 是带缩放的低比特整数权重。

这里 T3 指卷积核或线性矩阵的代码乘逐输出通道缩放，主实验的激活、注意力、归一化、图邻接、偏置、训练主参数和优化器仍使用浮点。与 TritLab v0.5 旧版的整数激活 T3 需要区分。网络结构、数值格式、是否使用符号规则是三项独立选择。

## 二　相同结构、相同训练预算

| 权重或导出方式 | 字符困惑度 ↓ | 下字符命中率 ↑ | CNN 准确率 ↑ | GCN 准确率 ↑ |
|---|---:|---:|---:|---:|
{accuracy}

Transformer 在 Tiny Shakespeare 上自监督学习预测下一个字符。困惑度按每个种子测试平均负对数似然取指数，再对种子取均值。CNN 在 Fashion-MNIST 上做 10 类监督学习。GCN 在 Cora 上做 7 类传导式节点分类，每类仅 20 个训练标签，测试节点的特征和结构在训练时可见，测试标签不参与优化。不能横向比较三个任务的绝对得分。

- **模型与训练**　Transformer 有 3 层、4 头、宽度 96、345,504 个参数、上下文 64。每个模型训练 4,915,200 个字符目标，测试 111,488 个预测位置。CNN 有 4 个卷积层，训练 10 轮，测试 10,000 张。GCN 有 2 层、宽度 32，在 2,708 个节点上训练 200 轮。精度表只含从模型文件读回后重测的结果。
- **区间**　以 T3 减 FP32 计算约 95% 配对 t 区间。字符困惑度为 {interval(W["T3"]["delta_ppl"])}。CNN 为 {interval(C["T3"]["delta_acc"], 100, 2)} 个百分点，GCN 为 {interval(A["T3"]["delta_acc"], 100, 2)} 个百分点。均值与差值按未舍入数据计算。
- **为什么还比较 B1 和 W8**　T3 在三项任务上的平均质量都高于 B1。W8 在这三组同宽实验里都接近 FP32。B1 的文件还可以更小，但 B1 不是普通浮点网络的替代称呼。FP16 行指把 FP32 模型半精度存盘后读回，未测试混合精度训练。

### 哪一部分变小了

| 感知或预测模型 | FP32 字节 | T3 字节 | FP32 大小除以 T3 | 可量化矩阵中的零值占比 |
|---|---:|---:|---:|---:|
{sizes}

表内是完整 TDL1 推理参数文件的实际长度，含文件头、缩放系数及必要的统计量。每字节打包五个三值代码。词嵌入与输出头共享、位置表、归一化等保留浮点，因此小型 Transformer 的总压缩率低于只计算权重位数的比值。以上均不包括推理程序、缓存、训练状态、数据集或整套应用占用。

## 三　同一存储上限，结论怎样改变

上限为 **133,000 字节**，约 129.9 KiB。层数、头数、词表、采样顺序、目标数和训练步数固定，各格式在本架构中取可以整除 4 的最大宽度。这个上限接近主实验 T3 的文件大小，属于补充实验。

| 格式 | 宽度 | 参数个数 | 实际字节 | 困惑度 ↓ | 命中率 ↑ |
|---|---:|---:|---:|---:|---:|
{budget}

从 FP32 改用 T3，容量由 32,228 增至 345,504 个参数。三值版相对 FP32 的困惑度差为 {interval(B["T3"]["delta_ppl"])}。W4 相对 T3 的困惑度差为 {interval(B["W4"]["vs_t3_ppl"])}，区间包含零，尚难判断哪一方更好。W4 是看到第一轮结果后补做的强基线。

**这个对照只限制了文件。** 更宽的模型需要更多运算和激活空间。固定宽度、固定文件、固定延迟、固定整机内存和固定能耗分别对应不同问题。没有做全预算扫描，也没有为每个格式独立搜索最佳超参数。

## 四　直接把训练好的模型转为三值

在 CNN 上，常规 FP32 为 {acc(C, "FP32")}。直接转换后是 {acc(C, "PTQ")}。只用 1,024 张训练图逐层重新估计批归一化均值和方差，达到 {acc(C, "Cal")}。训练时就采用三值权重达到 {acc(C, "T3")}。后三个文件都是 {C["T3"]["bytes"]:,} 字节。校准全程不取类别标签，也不修改卷积和线性层的代码或缩放系数。

字符 Transformer 直接转换的困惑度为 {pp(W, "PTQ")}，量化感知训练为 {pp(W, "T3")}。GCN 的直接转换与三值训练表现接近。这个简单阈值转换不代表所有训练后量化方法的上限。

## 五　标签少时会更会学吗

| 每类训练标签 | FP32 | W8 | T3 | B1 |
|---|---:|---:|---:|---:|
{graph}

Cora 用 20 组配对划分。相同种子内，小预算的训练标签是大预算的子集，验证 500 个节点，测试 1,000 个节点。即使每类只给 2 个训练标签，仍另用了 500 个验证标签选步。四档训练预算下没有观察到 T3 比 FP32 更省标签。

固定训练好的每类 20 标签模型，推理时把两层归一化图传播矩阵替换成单位矩阵，T3 从 {acc(A, "T3")} 降至 {mean_noedge}。这是邻居信息干预，不是去掉图后重训的最优基线。

## 六　把 v0.5 的组合题交给深度网络

固定 v0.5 的 FP32 感知前端和同一测试顺序。神经推理模块接收三个归一化隐藏向量及缺失标志，任务是从答案中学习三条证据的组合规律。规则组接收感知端估计的谓词，已经知道公式 `(A AND B) OR C`。每组用 4,200 条训练样本，完整测试有 5,400 题，其中 1,200 题来自预留的 6 种组合。

| 方法 | 已见 21 种 | 未见 6 种 | 改为训练覆盖 27 种后，原 6 种 |
|---|---:|---:|---:|
{bridge}

1. **覆盖面影响很大。** 固定总题量，使用原训练图片池补上 6 种组合后，三种新网络在原 6 种组合中的新图片上都超过 95%。此时只考新图片，这 6 种逻辑组合已经见过。这个诊断在看到最初的低分后增加。
2. **显式规则有先验。** 给神经网络相同的估计谓词和可见标志，并未自动提供组合公式。此时 Transformer 在留出组的准确率为 {pct(logic["fp32-bits"]["attention"]["held"]["mean"])}。规则组预先知道正确结构。布尔加有效位的实现与三值逻辑逐题一致。原来的 v0.5 也验证过在受限候选公式中搜索，不代表能在开放环境中自主发明语义。
3. **新模块的大小有限。** 三个新推理模块分别是 2 层的 1D 卷积、三节点消息传递与双向 Transformer，隐藏宽度 16。对应 2,403、1,891、5,219 个可训练参数。它们是在感知端之后学习组合任务的小型网络，与前面的三个独立任务模型不同。单个留出方案和特定训练设置不能代表所有深度网络的推理上限。

另用 v0.5 的整数激活 T3 感知端做同样对照。对未见组合，隐藏向量输入下的 CNN、GNN、Transformer 分别为 {pct(logic["t3-latent"]["cnn"]["held"]["mean"])}、{pct(logic["t3-latent"]["gnn"]["held"]["mean"])}、{pct(logic["t3-latent"]["attention"]["held"]["mean"])}，两种规则都为 {pct(logic["t3-latent"]["rules"]["held"]["mean"])}。这仍然没有把优势指向数制本身。

## 七　实际速度与内存

在 Ryzen 7 5800H 的单线程上，以种子 101 的宽 96 字符 Transformer 做连续解码。C++17 程序把磁盘上的三值参数一次性换成 2 位内存布局。按已知前缀逐字符计算，每 64 个字符清空一次上下文。每轮处理 8 段，预热后交错计时 31 轮，计入三层注意力、KV 缓存、GELU、层归一化与完整词表投影，输出全部 65 个分数。计时排除文件读取、首次转换、分词和选词。

| 格式 | 参数缓冲字节 | 中位微秒/字符 ↓ | P10 – P90 | 同轮 FP32 时间除以本次时间的中位数 |
|---|---:|---:|---:|---:|
{native_table}

直接读取三值权重、保留浮点激活的 T3，在这台机器上比 FP32 {fast}。**质量和速度要同时看。** T3A8 另把每次投影输入按最大绝对值动态量化到 −127 至 127，使用 AVX2 符号选择和整数累加。它的字符困惑度为 {a8p:.4f}，T3 为 {pp(W, "T3")}。T3-expanded 是同一份三值模型先展开为 FP32。FP16 计算路径将矩阵按半精度加载，浮点向量和词嵌入在内存里展开。所有路径另需 147,456 字节 KV 缓存以及其他工作区。没有测量峰值进程内存。

普通 PyTorch 路径统一先展开到 FP32，不使用低比特专用核。表内为单线程每次前向的中位微秒。整段并行处理和逐字符解码的计时范围不同。计时会受其他进程、频率和温度影响。

| 输入单位 | FP32 | W8 | T3 | B1 |
|---|---:|---:|---:|---:|
{torch_table}

## 八　校验与适用范围

- 共训练 404 个面向图像、图和文本的模型，另训练 300 个组合推理模块。导出及校准的派生模型不重复计入训练次数。重载 618 份推理文件及 300 个推理模块，在本机复算 {total:,} 个预测，首选结果差异 {err} 处。CNN 逐样本交叉熵的最大绝对差为 {cnn_check["max_abs"]:.3g}。这些记录有样本复用，不是独立统计样本。
- 19 项功能测试涉及编解码、梯度、抽样、时间因果性、图重编号等。浏览器引擎用 {len(js)} 份模型核验 {sum(v["logits"] for v in js.values()):,} 个输出分数，最大绝对误差为 {max(v["max_abs_error"] for v in js.values()):.3g}，首选预测全部一致。网页离线测试覆盖 320 至 1,400 像素的六种宽度。
- 可选的 C++ 解码器另行核对。6 份 T3 模型共 {all_native:,} 个位置与 PyTorch 预测相差 {dif} 处。该位置两项分数在紧凑实现里恰好并列，展开实现的差值小于百万分之一。T3A8 与独立展开的整数参考实现逐分数一致。它与浮点激活 T3 是两种计算方法，两者首选字符相差 {sum(z["disagree_with_torch"] for z in a8):,} 处。
- 实验在 Windows、Python 3.11.4、NumPy 2.2.6 和 PyTorch 2.5.1 上完成。训练使用常规二进制 CPU 和 RTX 3070 Laptop GPU。统计单位是图像和文本的 6 个配对种子，或图和组合题的 20 个配对种子。区间没有校正多个比较。不同硬件或实现需要重新测量。
- 三个任务覆盖字符自监督、图像监督、图上的少标签分类。组合题采用合成逻辑目标。没有测试大规模语言模型、真实机器人、长期开放式自主学习、专用三进制芯片或能耗。实验不提供部署功耗或通用智能结论。

复核时先读压缩包内的 README.md 与 PROTOCOL.md。results/scores.csv 和 results/reasoning.csv 含逐种子记录。原始预测、训练曲线、全部模型及核验数据也在包内。

## 数据与方法来源

字符文本使用 Karpathy 维护的 [Tiny Shakespeare](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare)。图像采用 Zalando Research 的 [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist)。论文网络为 [LINQS Cora](https://linqs.org/datasets/)。组合推理复用了 TritLab v0.5 在 E. Alpaydin 与 C. Kaynak 的 [UCI Optdigits](https://doi.org/10.24432/C50P49) 上生成的隐藏表示和划分，原数据遵循 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。

三值卷积阈值参考 [Ternary Weight Networks](https://arxiv.org/abs/1605.04711)。微软 [BitNet b1.58 2B4T](https://huggingface.co/microsoft/bitnet-b1.58-2B-4T-bf16) 说明了在 Transformer 中组合三值权重与 8 位激活的做法。图网络量化可对照 [Degree-Quant](https://arxiv.org/abs/2008.05000)。本实验采用独立的小模型与同一套量化函数，上述论文的指标没有混入本次测量。
"""
Path("TritLab-Deep-Report.md").write_text(report, encoding="utf-8")
