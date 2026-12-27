# TritLab Network 0.3

## 最短演示

命令在包含 run.py 的目录执行。内置模型已经训练完成，读取 TLN3、编译 TASM 及虚拟机推理只用标准库。

```console
python run.py predict --index 42 --engine exact
python run.py predict --index 42 --engine binary
python run.py predict --index 37 --export inspect.tasm
python run.py run inspect.tasm --break 384 --watch 6730
python run.py predict --model models/t3a3.tln --index 120
```

`predict` 先生成各层整数参考输出，再运行整个程序，并逐层核对内存、预测结果和溢出标志。样本编号使用官方测试文件从零开始的行号。模型目录内的 TASM 和 TRM 文件默认使用全零输入，载入具体样本可用上述 `--export` 命令。可以用 `--pixels` 输入 64 个 0～16 的逗号分隔整数。

## 从头训练

```console
python -m pip install -r requirements.txt
python run.py train --kind t3 --epochs 60 --seed 17
python run.py predict --model runs/train/t3.tln --index 42 --engine exact
python run.py train --kind t3a3 --hidden 48 24 --out runs/small
python run.py train --kind fp32 --epochs 60 --out runs/base
python run.py predict --model runs/base/fp32.tln --engine numpy --index 37
python run.py experiment
```

训练使用 NumPy，正式实验使用 2.2.6。无需 PyTorch 和显卡。程序只在当前进程设置数值库线程数。默认使用本地数据。单次训练输出保存在 runs/train，完整配对实验输出保存在 runs/experiment。再次写入同一输出目录会更新同名文件。保留不同试验请修改 `--out`。

可设 1 至 6 个隐藏层，每层 1 至 512 个单元。TASM 数据区超过 9 trit 的寻址范围时自动改用 18 trit。机器容量仍以一百万个字为上限。AVX2 对照内核仅用于固定的 64→64→32→10 网络。浏览器内置识别模型也使用这组尺寸。

| 参数 | 权重 | 隐藏激活 | 偏置 | 当前推理后端 |
|---|---|---|---|---|
| fp32 | FP32 | 浮点 | FP32 | NumPy / 原生 FP32 |
| int8 | −127～127，含缩放 | 浮点 | FP32 | 读取时反量化至 FP32 |
| b1 | −1、+1，含缩放 | 浮点 | FP32 | 读取时反量化至 FP32 |
| tw | −1、0、+1，含缩放 | 浮点 | FP32 | 读取时反量化至 FP32 |
| t3 | −1、0、+1 | −16…16 的整数 | 有符号整数 | TASM / 整数 NumPy / AVX2 |
| t3a3 | −1、0、+1 | −1、0、+1 | 有符号整数 | TASM / 整数 NumPy / AVX2 |

t3a3 限制所有层权重与隐藏激活。输入仍然保留原始 5 比特可编码的灰度，偏置、点积、最终分类分数以及训练中的浮点潜在参数都可以超出三值范围。模型不应称为全程只用单 trit 的机器。

## 前向和学习规则

每层使用一个固定的正整数缩放分母 d，输入维数为 f。fp32 使用 1。int8 使用 round(32√f)，b1 使用 round(√f)，三种三值配置均使用 round(0.72√f)，至少为 1。实际部署权重等于存储权重除以 d。b1 的零阈值向正方向分配，其余离散权重由潜在权重乘 d、最近舍入并裁剪得到。层间为 Hardtanh。最后一层全体 logits 统一乘 3，正数倍缩放不影响最大值下标。

整数前向中令 q 为上一层表示 1 所需的整数，输入 q = 16。t3 的隐藏层上限 c = 16，t3a3 的 c = 1。每层执行以下步骤。

1. 量化偏置为 round(b × q × d)，使用 16 位有符号字段。默认训练的偏置可放入 9 trit 数据字。
2. 计算 A = Σ(xᵢ × wᵢ) + B，wᵢ 为三值。TDOT 覆盖累加器，BIAS 加偏置。
3. 隐藏层计算 clamp(round(A × c / (q × d)), −c, c)，接下来 q = c。舍入在中点时远离零。
4. 输出层直接写回 A。所有类别共享正缩放因子 3 / (q × d)，虚拟机直接选第一个最大值。浮点交叉熵和页面分数使用缩放之后的 logits。

优化器为 Adam，β1 为 0.9，β2 为 0.999。每个小批次用交叉熵反传。起始学习率 0.006，余弦衰减至约 5%。对每个模型、每个种子，训练都从标准差 1/√f 的正态潜在权重和零偏置开始，每轮打乱一次相同顺序。量化分支在训练前 45% 轮数内将浮点值线性混合为离散前向值。舍入项使用直通估计，Hardtanh 使用区间内掩码。b1 和三值分支的潜在权重裁剪到 ±1.5/d。每轮评估都完全量化，最终模型只由验证损失选择。训练中的梯度与 Adam 状态保留浮点数。

整数模型的最终部署和测试均使用整数点积。NumPy 的批量核用 int32，纯 Python 参考核用任意精度整数。浮点模型浏览器预览使用 JavaScript Number，正式指标以 NumPy FP32 计算为准。网页小型训练场是教学用两分类实现，使用 Float32Array 保存参数、JavaScript 数值参与计算，和 Optdigits 实验的模型尺寸、数据及调度不同。

## 编译布局

| 地址（含两端） | 内容 |
|---|---|
| 0～63 | 灰度输入 |
| 64～4,159 | 第一层 64×64 权重 |
| 4,160～4,223 | 第一层偏置 |
| 4,224～4,287 | 第一层输出 |
| 4,288～6,335 | 第二层 32×64 权重 |
| 6,336～6,367 | 第二层偏置 |
| 6,368～6,399 | 第二层输出 |
| 6,400～6,719 | 第三层 10×32 权重 |
| 6,720～6,729 | 第三层偏置 |
| 6,730～6,739 | 十个原始分数 |

每个单元四条指令，分别为 TDOT、BIAS、ACT 或 ACC、ST。106 个单元共 424 条，末尾 ARGMAX、OUT、HALT 共三条。即使权重来自同一个文件，展开成 TASM 后仍会为每一个权重分配一个完整数据字。压缩模型、机器码文件和数据区是三种不同的表示。

## TLN3 文件

文件头小端 `<4sBBHH`，依次保存 TLN3、模型类型号、层数、输入宽度、灰度分母。类型号顺序依次为 fp32、int8、b1、tw、t3、t3a3，编号 0 至 5。每层以小端 `<HH` 记录输出数量和权重分母。权重按输出单元逐行存放。每层分别打包，行间连续。

- fp32 使用 IEEE 754 单精度小端，int8 使用带符号字节。
- b1 每个字节八个权重，最低位先写，0 为 −1，1 为 +1。
- 三值权重按每字节五个 trit 编码，与 TR02 相同。
- 每层权重后接偏置，t3 和 t3a3 为小端 int16，其余为小端 FP32。
- 最后四字节保存之前所有数据的 CRC32。读取时检查长度、填充、有限值、层形状和范围。只读取可信来源的文件。

## 接入其他分类任务

```python
from tritlab.train import train, train_valid
from tritlab.network import compile_model
from tritlab.vm import VM

(train_x, train_y), (valid_x, valid_y) = train_valid()
run = train(
    "t3", seed=17, epochs=20, dims=(64, 32, 16, 10), dataset=((train_x, train_y), (valid_x, valid_y))
)
sample = valid_x[0].tolist()
deploy = compile_model(run.model, sample)
cpu = VM(deploy.program(), exact=True).run()
assert cpu.out == [run.model.predict(sample)]
```

替换数据时，特征为二维整数矩阵并裁剪或标定到 0～16。类别为一维整数数组，编号从 0 开始。只用训练集估计标定参数，将相同变换应用到验证集和测试集。建议按人、设备或任务实例分组划分，避免同一来源的近重复样本跨集合。
