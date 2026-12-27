[首页](../README.md) · [English](../README.en.md) · [CPU 指令手册](../vm/docs/CPU.md) · [Scale 数据格式](../scale/DATA.md)

# TritLab 系统架构

TritLab 可以在普通 CPU 上解释三进制指令，也能直接在 GPU 上训练和测量低精度神经网络。两条路径各有执行器。Scale 表里的 GPU 吞吐只描述对应的 CUDA 实现。

**Two execution paths.** The VM executes TASM on the host CPU. The Scale trainer and decoder use CUDA directly. Neural benchmark throughput therefore measures the GPU implementation. The two diagrams below use the same names as the source files.

## 1　虚拟机如何执行神经符号策略

```mermaid
flowchart TB
    A["8 × 8 pixels"] --> B["Perception network · network.py"]
    B --> C["Prototype matching · symbols.py"]
    C --> D["Facts and rules · knowledge.py"]
    F["A / B feedback · session.py"] --> D
    D --> G["Direct inference"]
    D --> H["Compile policy · lower_policy"]
    C --> H
    I["TASM source · asm.py"] --> J["Program"]
    H --> J
    J --> K["VM · vm.py"]
    K --> L["Registers · RAM · OUT"]
    G --> M["Compare action codes"]
    L --> M
```

### 数位、指令与状态

默认机器有 9 个通用寄存器、9 trit 字长、18 trit 累加器与 243 个数据字。程序和数据分开存放。每个 trit 可以取 −1、0、+1，源码分别记为 `-`、`0`、`+`。位权从右向左依次为 1、3、9、27……所以 `+0-` 的十进制值是 `9 + 0 − 1 = 8`。

| 操作 | 查看位置 | 可验证的行为 |
| --- | --- | --- |
| 汇编 | [asm.py](../vm/tritlab/asm.py) · [rom.py](../vm/tritlab/rom.py) | 解析 TASM、标签与初始数据，读写程序文件 |
| 算术 | [numeric.py](../vm/tritlab/numeric.py) | 逐列进位、乘法、点积、补码参照和溢出规则 |
| 执行 | [vm.py](../vm/tritlab/vm.py) · [memory.py](../vm/tritlab/memory.py) | 取指、运算、写回、访存、输出与历史回退 |

用相同的程序分别运行逐位路径和二进制对照，观察最后的寄存器和输出。两种机器的可表示范围不同，比较时应检查是否溢出。

```sh
python vm/run.py run vm/examples/add.tasm --exact --watch 2
python vm/run.py run vm/examples/add.tasm --binary --watch 2
```

### 从接受一个符号到决定是否行动

[符号生成器](../vm/mind/symbols.py)将隐藏向量与原型方向比较。新符号只能从旧表未接纳的样本中产生。扩充时保留旧编号和方向，用无标签样本重新估计接纳范围。原型编号本身没有数字类别的语义。

[知识库](../vm/mind/knowledge.py)保留证据来源。没有证据与证据冲突都可以返回 0，冲突另有标志。程序可以分别检查「识别出哪个模式」「是否接受匹配」「应不应该执行动作」。[反馈会话](../vm/mind/session.py)保存用户教学事件，支持撤回和重新推导。

在默认图 8 的演示中，完整策略输出 `[24, 1, 1]`。对 S024 新增一次 B 反馈后输出 `[24, 1, 0]`。前两项保持不变，说明改变的是动作判断。直接推理与编译后运行的结果可以相互核对。

## 2　神经网络如何训练和测量

```mermaid
flowchart TB
    A["Corpus · spec.py"] --> C["Trainer · model.py"]
    B["Seed and sample order"] --> C
    C --> D["CUDA updates · engine.cu"]
    D --> E["Validation every 200 updates"]
    E --> F["Best checkpoint · codec.py"]
    F --> G["TDL1 model bytes"]
    G --> H["CUDA · inference.py"]
    G --> I["NumPy · cpu.py"]
    G --> J["Browser · trial_worker.js"]
    H --> K["PPL · throughput · memory"]
    I --> L["Independent replay"]
    J --> L
    K --> M["Paired statistics · analyze.py"]
    M --> N["CSV tables"]
    N --> O["Figures · draw.py"]
```

[Deep](../deep/) 还包含图像和图网络任务，使用独立的 PyTorch 训练与评测代码。[Scale](../scale/) 专注于字符级 Transformer。二者的数据预算与统计口径不同，分数应在各自实验内部比较。

| 复核问题 | 入口 |
| --- | --- |
| 结构、数据和初值如何配对 | [spec.py](../scale/spec.py) · [sweep.py](../scale/sweep.py) · [实验方案](../scale/PROTOCOL.md) |
| 三值投影、梯度和更新如何实现 | [model.py](../scale/model.py) · [layers.cuh](../scale/layers.cuh) · [optim.cuh](../scale/optim.cuh) |
| 文件为什么小于全精度模型 | [codec.py](../scale/codec.py) · [存储格式与口径](../scale/DATA.md) |
| 批量预填充与逐字解码如何计时 | [inference.py](../scale/inference.py) · [packed_infer.cuh](../scale/packed_infer.cuh) |
| 如何在没有 GPU 的机器上重算 | [cpu.py](../scale/cpu.py) · [verify_snapshot.py](../scale/verify_snapshot.py) |
| 如何从逐次训练复核图表 | [逐次记录](../scale/tables/individual.csv) · [配对差](../scale/tables/paired.csv) · [绘图脚本](figures/draw.py) |

### 追踪一个数字

1. 在 [summary.csv](../scale/tables/summary.csv) 选择 `kind=width`、`level=1536`、`mode=T3`。
2. 在 [individual.csv](../scale/tables/individual.csv) 取相同宽度、格式的六行。将每行的测试 `bpc` 求平均，再计算 2 的该次方，得到汇总测试 PPL。吞吐使用中位数。
3. 逐种子比较 T3 和 FP16 的 `bpc`。对六个配对差求均值与双侧 t 区间，得到 [paired.csv](../scale/tables/paired.csv) 中的 `bpc_diff`、`bpc_lo`、`bpc_hi`。图中的相对 PPL 变化按 `100 × (2^差值 − 1)` 计算，区间端点也做同样变换。
4. 从仓库根目录运行 `python scale/verify_snapshot.py`，再运行 `python docs/figures/draw.py --check`，分别核对分数与已提交的图。
