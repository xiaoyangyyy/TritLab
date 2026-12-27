# TritLab

**平衡三进制虚拟机、神经符号学习与低精度深度网络实验室**

TritLab runs a balanced ternary virtual machine, a three-valued reasoning system and reproducible Transformer, CNN and GNN experiments on ordinary binary hardware. The offline demos include trained models. No server or API key is required.

[下载离线实验与模型](https://github.com/xiaoyangyyy/TritLab/releases) · [Transformer 规模报告](scale/TritLab-Scale-Report.md) · [深度网络报告](deep/TritLab-Deep-Report.md) · [神经符号报告](vm/docs/RESULTS-05.md)

## 从哪里开始

| 实验 | 试一试 | 源码 |
| --- | --- | --- |
| 平衡三进制虚拟机与神经符号学习 | [下载 TritLab 0.5 网页](https://github.com/xiaoyangyyy/TritLab/releases/download/tritlab-0.5/TritLab-0.5.html)，单步执行汇编，修改三值证据，观察符号如何改变决策 | [vm](vm/) |
| Transformer、CNN、GNN | [下载 TritLab Deep 网页](https://github.com/xiaoyangyyy/TritLab/releases/download/tritlab-0.5/TritLab-Deep.html)，预测下一个字符，遮挡图像，改变图中的邻居信息 | [deep](deep/) |
| 参数量与存储空间 | [下载 TritLab Scale 网页](https://github.com/xiaoyangyyy/TritLab/releases/download/tritlab-0.5/TritLab-Scale.html)，切换同参数量与同存储上限，拖动验证目标，查看速度与显存 | [scale](scale/) |

网页保存到本地后用 Chrome 或 Edge 打开。三个目录也都包含能直接离线运行的 HTML 文件。完整模型与大批逐样本记录通过 [Releases](https://github.com/xiaoyangyyy/TritLab/releases) 分发。

## 三值权重有什么优势

同一个“0”在不同实验中代表不同含义。虚拟机中的一个 trit 取 −1、0、+1，知识库中的三种状态是反对、未知、支持，三值权重里的零则意味着该连接的数值贡献为零。三者可以分别检验。

下面是 8,515 万参数的字符级 Transformer 在 RTX 3070 Laptop GPU 上的测量，六个配对种子。吞吐单位为字符每秒，训练显存为程序实际分配的工作区。测试困惑度 PPL 越低越好。

| 权重 | 文件 MiB | 训练 / 秒 | 整段预填充 / 秒 | 单路解码 / 秒 | 训练显存 MiB | 解码显存 MiB | 测试 PPL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 | 324.84 | 9,904 | 30,920 | 866 | 1,579.90 | 327.16 | 7.524 |
| FP16 | 162.42 | 22,934 | 96,043 | 1,503 | 1,766.92 | 164.79 | 7.691 |
| INT8 | 82.00 | 22,352 | 88,344 | 2,182 | 1,766.09 | 84.32 | 7.626 |
| INT4 | 41.50 | 22,487 | 87,904 | 1,787 | 1,766.09 | 43.82 | 7.558 |
| T3 | 17.20 | 22,435 | 79,475 | 1,595 | 1,766.09 | 19.52 | 7.267 |

**相同参数量**下，T3 文件比 FP32 小约 95%。解码工作区也更小。训练时仍保留浮点主权重、梯度与优化器状态，显存接近 FP16。这一档 T3 的平均测试 PPL 最低，四组配对差的 95% 区间都覆盖零，尚无法确立稳定的质量优势。

**相同 16 MiB 上限**下，T3 容纳约 7,821 万参数，FP32 容纳约 411 万。两者测试 PPL 分别为 7.323 和 6.538。固定 245.76 万个训练目标时，把空间全部用来扩宽可能降低预测质量。

此版 Scale 收录 504 次完整配对训练，覆盖 10 档同参数量、7 档同存储上限。它只检验固定预算下的短上下文字符预测。更大规模和额外学习率、整数算子实验未计入这版主表。详见[方案](scale/PROTOCOL.md)、[全部比较](scale/tables/summary.csv)和[配对差](scale/tables/paired.csv)。

## 快速运行

使用 Python 3.11 或更新版本。以下命令从仓库根目录运行，无需显卡或第三方包。

```sh
python vm/run.py run vm/examples/add.tasm
python vm/run.py reason --sweep
python scale/run.py show --width 1536
python scale/run.py show --kib 16384
python scale/verify_snapshot.py
```

在自己的 Python 环境里安装 NumPy 后，可以试用三值模型和定长 INT4 模型，也可运行虚拟机与规模实验的测试。

```sh
python -m pip install -r scale/requirements.txt
python scale/run.py predict --mode T3 --prompt "The king " --length 24
python scale/run.py predict --mode INT4 --slot --length 12
python vm/run.py test
python scale/run.py test
```

Deep 的独立训练与测试还用到 PyTorch，安装和复核步骤见 [Deep 使用说明](deep/README.md)。GPU 重训和推理基准需要匹配的 CUDA 工具链，见 [Scale 使用说明](scale/README.md)。

## 数据与复现

- [虚拟机说明](vm/docs/CPU.md)与[三值知识库](vm/docs/KNOWLEDGE.md)解释如何手写程序、检查寄存器和定位一条规则。
- [手写数字](vm/data/NOTICE.md)、[手机活动](vm/data/HAR-NOTICE.md)、[深度学习数据](deep/data/NOTICE.md)和[字符语料](scale/DATA.md)分别列出来源、预处理与原有许可。
- 各目录的 `check_files.py` 可离线校验随附的 SHA-256 清单。完整实验包解压后独立使用，避免混合不同版本的数据和代码。
