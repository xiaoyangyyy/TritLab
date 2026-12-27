![TritLab，三枚键帽分别刻有负号、零和正号](docs/figures/tritlab.png)

<p align="center"><strong>简体中文</strong> · <a href="README.en.md">English</a> · <a href="https://github.com/xiaoyangyyy/TritLab/releases">下载实验包</a> · <a href="docs/Architecture.md">系统架构</a> · <a href="scale/TritLab-Scale-Report.md">实测报告</a></p>

# 从三进制 CPU 到三值 Transformer

在普通电脑上运行一台平衡三进制虚拟机，单步查看一次进位。给识别手写数字的模型补一条反馈，观察它为什么撤回决定。再把 Transformer 的投影权重限制为 **−1、0、+1**，测量文件、显存、速度和预测质量各自发生了什么变化。

三个实验室都能离线运行。**下载一个 HTML 文件，用 Chrome 或 Edge 打开即可**，无需安装 Python、配置显卡或申请 API 密钥。

| 想试什么 | 下载网页 | 建议的第一步 |
| --- | --- | --- |
| 三进制 CPU 与符号推理 | [TritLab 0.5](https://github.com/xiaoyangyyy/TritLab/releases/download/tritlab-0.5/TritLab-0.5.html) | 打开「符号发现」，给 S024 加一次 B 反馈 |
| Transformer、CNN、GNN | [TritLab Deep](https://github.com/xiaoyangyyy/TritLab/releases/download/tritlab-0.5/TritLab-Deep.html) | 打开 CNN，遮住衣服下半部，比较两种模型的预测 |
| 三值权重与四种精度的对照 | [TritLab Scale](https://github.com/xiaoyangyyy/TritLab/releases/download/tritlab-0.5/TritLab-Scale.html) | 切换「同参数量」和「同存储上限」，观察排名如何改变 |

![三条路径。TASM 执行加法，手写数字经符号匹配形成动作，字符模型用五种权重格式比较部署成本。](docs/figures/paths.svg)

这三条路径中的 **0** 各有含义。CPU 把它当作一个数位，知识库用它表示尚无确定结论，神经网络则用它表示某个权重对点积的贡献为零。把三者分开测试，才能判断变化来自哪一层。

## 一次反馈，为什么让机器暂缓行动？

打开 [TritLab 0.5](https://github.com/xiaoyangyyy/TritLab/releases/download/tritlab-0.5/TritLab-0.5.html)，保留默认测试图 8。感知网络预训练时只见过 0 到 7 的类别标签。后来，系统从无标签图像中发现了一组相似的笔画，给这个新原型分配了编号 **S024**。

![TritLab 真实界面。手写图 8 被编码为 32 维激活，匹配符号 S024，相似度为 0.933，当前规则选择 A。](docs/figures/vm-demo.png)

1. 在「符号发现」中，旧表拒识这张图。扩充后，相似度 **0.933** 超过接纳阈值 **0.803**。
2. 选择「调整这个符号的反馈」。S024 有两次 A、零次 B。加上均匀先验，A 的估计概率为 `(2 + 1) / (2 + 0 + 2) = 75%`，高于执行门槛 `2/3`。
3. 点一次「B 反馈」，概率降到 **60%**。符号仍被识别，行动规则变为待定。点「撤回最近一次教学」可恢复。

在 20 个配对种子的手写任务中，使用相同的 128 次反馈，扩充符号表后，新类别的动作准确率从 **56.48% 提升到 77.46%**。另一个对照中，带有效位的布尔规则和三值规则在 432,000 次情景计算上逐项相同。前面的改善支持更新符号表的做法，无法单独归因于三进制数制。

[神经符号实验报告](vm/docs/RESULTS-05.md) · [知识库与推理](vm/docs/KNOWLEDGE.md) · [符号生成源码](vm/mind/symbols.py)

## 模型越大，三值权重越有优势吗？

**目前最明确的收益是模型文件和解码显存更小。** 在相同参数量下，从 15.66 万扩大到 8,515 万参数时，FP32 与三值模型的文件大小比从 **8.58 倍** 增至 **18.89 倍**。训练仍保留浮点主权重、梯度和 AdamW 状态，训练显存因而接近 FP16。

![8,515 万参数对照。T3 文件 17.20 MiB，训练工作区 1766.09 MiB，解码工作区 19.52 MiB。FP16 对应为 162.42、1766.92、164.79 MiB。](docs/figures/memory.svg)

### 同参数量下，谁更快？

下表使用相同的 85,154,304 个参数。设备为 RTX 3070 Laptop GPU。吞吐单位为字符每秒，取六次训练的中位数。测试困惑度 PPL 越低，表示模型整体上给正确的后续字符分配了更高的概率。

| 权重 | 训练 ↑ | 整段预填充 ↑ | 单路解码 ↑ | 测试 PPL ↓ |
| --- | ---: | ---: | ---: | ---: |
| FP32 | 9,904 | 30,920 | 866 | 7.524 |
| FP16 | **22,934** | **96,043** | 1,503 | 7.691 |
| INT8 | 22,352 | 88,344 | **2,182** | 7.626 |
| INT4 | 22,487 | 87,904 | 1,787 | 7.558 |
| T3 | 22,435 | 79,475 | 1,595 | **7.267** |

这一档 FP16 的训练和预填充最快，INT8 的单路解码最快。T3 的测试 PPL 点估计最低，但它与四个基准的配对差区间都包含零，六次训练还不足以确定它稳定领先。

### 换成同一个文件上限，为什么排名会变？

![相对 FP16 的三值模型困惑度变化。固定参数量时随规模增大逐渐接近零，固定容量时从小档位占优转为大档位落后。竖线为六个种子的配对 95% 区间。](docs/figures/quality.svg)

纵轴是 `(T3 的 PPL ÷ FP16 的 PPL − 1) × 100%`，零线以下对三值有利。左右两图的横轴分别是参数量和存储容量，均使用对数刻度。

- **同为 16 MiB**，T3 能容纳约 7,821 万参数，FP32 约 411 万。两者的测试 PPL 分别为 **7.323 和 6.538**。每个模型只训练 245.76 万个目标字符，扩宽后每个参数可分到的训练量更少。
- **同样要求验证 PPL ≤ 5.5**，T3 和 INT4 都有 6 次达标。T3 所需的最小文件中位数小约 19%，但它需要更宽的网络，训练工作区反而大约 43%。可以在「学习曲线」中拖动门槛，亲自检查这个取舍。

<details>
<summary><strong>展开查看 Scale 界面、测量方法与原始数据</strong></summary>

![Scale 的五种精度实测曲线，可切换存储预算、训练速度、显存和质量。](docs/figures/scale-demo.png)

- 当前快照覆盖 10 档同参数量、7 档同存储上限、5 种格式、6 个种子。一个配置同时符合两类对照，因此实际独立训练 **504 次**。尚未配对完整的更大档位和补测未计入主表。
- 三层因果 Transformer，四个注意力头，上下文 64 个字符。每次训练 2,400 步，每步 16 × 64 个目标字符。每 200 步评估验证集，按最低验证损失选择检查点。PPL 由六个种子的平均每字符损失换算。
- T3 每五个投影权重装进一个字节，每输出行另存缩放。主实验的 INT8、INT4、T3 指权重格式。它们用量化感知训练，采用 FP16 乘法和 FP32 累加。整段推理按层展开，单路解码直接读打包权重并复用 KV 缓存。
- 这些测量来自普通二进制 GPU 上的短文本任务，可用于判断这套实现的部署代价。它们无法预测专用三进制芯片的功耗、通用认知或充分训练的大语言模型表现。

[完整报告](scale/TritLab-Scale-Report.md) · [实验方案](scale/PROTOCOL.md) · [各档结果](scale/tables/summary.csv) · [配对区间](scale/tables/paired.csv) · [逐次记录](scale/tables/individual.csv) · [原始包](https://github.com/xiaoyangyyy/TritLab/releases/download/tritlab-0.5/TritLab-Scale-504.zip)

</details>

## 普通 CNN 和 GNN 也能用三值权重吗？

可以。Deep 把模型结构和训练预算固定下来，单独改变权重格式。直接转换和三值训练在服饰分类上相差 44.87 个百分点，在论文分类上却只差 0.03 个百分点。

| 任务 | FP32 | 直接转三值 | 三值训练 |
| --- | ---: | ---: | ---: |
| Fashion-MNIST 服饰分类 · CNN | 92.04% | 45.32% | 90.19% |
| Cora 论文分类 · 图卷积网络 GCN | 80.23% | 78.72% | 78.69% |

<details>
<summary><strong>展开查看 CNN 遮挡实验和校准结果</strong></summary>

![Deep 的 CNN 实验。左侧比较模型精度和文件大小，右侧可直接遮挡服饰图像，再看分类概率。](docs/figures/deep-demo.png)

在服饰任务中，直接转换、转换后校准和三值训练的模型都占 **16,787 字节**。只用 1,024 张无标签训练图重新估计批归一化统计量，准确率就能从 45.32% 恢复到 80.47%。从训练开始就使用三值权重则达到 90.19%。

[Deep 实测报告](deep/TritLab-Deep-Report.md) · [逐次得分](deep/results/scores.csv) · [618 个模型及复核数据](https://github.com/xiaoyangyyy/TritLab/releases/download/tritlab-0.5/TritLab-Deep.zip)

</details>

## 在本地运行

**只用 Python 3.11 及以上版本**就能执行 TASM、检查寄存器、读取规模对照表。以下命令从仓库根目录运行。

```sh
git clone https://github.com/xiaoyangyyy/TritLab.git
cd TritLab
python vm/run.py run vm/examples/add.tasm --exact --watch 2
python vm/run.py run vm/examples/decision.tasm --set 0=0 --trace
python scale/run.py show --width 1536
python scale/run.py show --kib 16384
python scale/verify_snapshot.py
```

[加法程序](vm/examples/add.tasm)把 8 和 5 读入 R0、R1，结果是 `R2 = 000000+++`，即 `9 + 3 + 1 = 13`。内存和输出会显示 `M[2] = 13`、`OUT [13]`。在[决策程序](vm/examples/decision.tasm)中，把地址 0 的证据设为未知，机器会跳过点积，输出 `[0]`。用 `--step` 可以逐条执行。

**安装 NumPy 后**可以试用模型并运行测试。Deep 的训练与测试另需 PyTorch，GPU 重训另需 CUDA 工具链。

```sh
python -m pip install -r scale/requirements.txt
python scale/run.py predict --mode T3 --prompt "The king " --length 24
python scale/run.py predict --mode INT4 --slot --length 12
python vm/run.py test
python scale/run.py test
python docs/figures/draw.py --check
```

要复核 Deep 的 CNN、图网络和组合推理，可以直接使用仓库内的 20 组测试样本。

```sh
python -m pip install -r deep/requirements.txt
python deep/tests.py
```

## 源码与复核入口

| 目录 | 开发与复现 | 数据来源 |
| --- | --- | --- |
| [vm/](vm/) | [CPU 指令集](vm/docs/CPU.md) · [网络训练](vm/docs/NETWORK.md) · [知识库](vm/docs/KNOWLEDGE.md) | [手写数字](vm/data/NOTICE.md) · [手机传感器](vm/data/HAR-NOTICE.md) |
| [deep/](deep/) | [训练与评测](deep/README.md) · [对照设计](deep/PROTOCOL.md) | [文本、图像与引用图](deep/data/NOTICE.md) |
| [scale/](scale/) | [CUDA 与 CPU 运行方法](scale/README.md) · [整数算子](scale/ARITHMETIC.md) | [语料、文件结构与字段](scale/DATA.md) |

每个目录都有独立的 `check_files.py` 和 SHA-256 清单。[发布页](https://github.com/xiaoyangyyy/TritLab/releases)保留完整实验包与历史版本。图表使用仓库里的 CSV 生成，修改数据后执行 `python docs/figures/draw.py` 即可重绘。
