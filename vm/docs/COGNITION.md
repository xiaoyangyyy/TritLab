# TritLab 0.5　从隐藏层到可执行规则

本版把三种过程分开。感知网络用已知类别监督训练。符号生成器在冻结的隐藏层上寻找可复用的原型，全程不接收类别或动作标签。反馈学习器获取选中样本的二元结果，生成、修订或撤销规则。部署阶段在 TritLab 虚拟机中执行编码、归属、拒识、查表和三值门控。

## 1　发现符号

```python
from mind.audit import demo
from mind.protocol import transfer_data
from mind.symbols import discover, expand, hidden, model_id

model, reference, _ = demo()
x, _, _ = transfer_data()
h = hidden(model, x)
initial = discover(h[:480], model_id(model))
expanded = expand(initial, h[:480], h[480:])
assert expanded == reference
print(initial.first, len(expanded.vectors))
```

`discover` 只接受特征矩阵、编码器标识和容量设置。学习不依赖最终分类头的预测。对向量单位化后，以第一个非零向量为种子，每轮选择与已有中心最不相似的样本，直到最大新颖程度不足或达到上限。相似度界线为 0.82。随后最多做 12 次球面聚类更新，去掉支持数不足 5 的候选，把方向各分量乘 1,024 后取整。这些分量可以超过三值，不能把方向表当作三值神经权重。

第一批数据最多 24 个符号。`expand` 只从第二批中未通过旧表接纳条件的样本建立候选。对与旧中心过近的候选再作筛选，合计不超过 40 个符号。扩充后旧方向和编号保持不变，所有原型的接纳阈值和支持例子重新估计。因此旧图可能被分给更近的新符号。不同种子或不同网络中的同一编号没有跨模型语义。

每个符号优先保留 3 个最接近中心的样本索引，阈值根据组内相似度的第 5 百分位数和全局同一分位数加权得出，全局权重相当于 10 个样本。固定点量化使相似度是余弦的近似，极端情况下可略超过 1。零向量不会通过接纳条件。

```text
k = argmax_j dot(h, w_j)               同分取最小编号
score = dot(h, w_k) / (1024 × ||h||)
valid = dot > 0 AND dot² ≥ cut_k² × sum(h_i²)
```

整数推理先比较整数点积，再计算用于展示的相似度。若先逐元素浮点归一化，数学上相等的分数会因舍入改变顺序。测试集和迁移池对所有 20 个 T3 种子都作了整数优先的回归检查。

## 2　从反馈生成规则

对每个符号维护两个非负计数 `a`、`b`。对 A 的概率使用均匀先验更新，估计为 `(a+1)/(a+b+2)`。得分为 `(a−b)/(a+b+2)`。方向性规则在 `3 × |a−b| > a+b+2` 时才生效。等号时保留未知。这个概率只反映同一符号中的历史结果，不是网络对图像类别的概率。

以 S024 为例，零反馈时保持未知，连续两次 A 会触发 A，一次相反的 B 又会使规则撤销。正向记为 +1，反向记为 −1，暂缓为 0。若图像未通过接纳阈值，不激活相应方向规则。示例的末级是 `action = route AND enabled`。它表达“是否选择 A”，联锁为假会使结果为 −1，即 B。若需要“禁止任何动作”，必须在设备层设计单独的停机接口。本项目只有离线决策，不连接实际执行器。

```console
python run.py discover --budget 0 --out runs/lesson.json
python run.py teach runs/lesson.json event1 --symbol S024 --value 1
python run.py teach runs/lesson.json event2 --symbol S024 --value 1
python run.py agent --session runs/lesson.json --index 8 --exact
python run.py teach runs/lesson.json event2 --symbol S024 --value -1
python run.py agent --session runs/lesson.json --index 8
python run.py teach runs/lesson.json event2 --retract
```

`teach` 更新同一事件时覆盖旧记录，不会重复计数。`--out 新文件` 可保留原会话。课堂反馈由使用者提供。正式实验的自动学习只查询训练池，不能将测试图的答案写回后再计入同一次评估。

主动模式把未标注样本按最近符号分组，按支持数排序，每轮各取一个样本。每组内部沿用固定随机顺序。它能利用全部 1,200 条无标签输入选择问题，不等同于只看过 128 条输入的流式算法。感知预训练、无标签池大小与反馈成本需分别计量。

```console
python run.py discover --active --budget 32 --out runs/active.json
python run.py agent --session runs/active.json --index 8 --kb runs/symbol.json --asm runs/agent.tasm
python run.py reason runs/symbol.json
python run.py run runs/agent.tasm --binary
python run.py asm runs/agent.tasm runs/agent.trm
python -S run.py run runs/agent.trm --exact
```

## 3　逻辑归纳

组合任务不直接复用无名符号 S001…S040。它使用已知类别预测和三个预定义集合构造可缺失谓词。其目的在于隔离组合规则泛化。自动发现原型的任务另行测量，两者不能合并成“端到端自主发明了凭证与封签”。

```console
python run.py induce --out runs/inferred.json
python run.py reason runs/inferred.json --set credential:reader=1 --set seal:camera=1 --set override:desk=-1
python run.py reason runs/inferred.json --sweep
```

`induce` 用 4,200 行训练谓词和目标，在固定结构中选择分类错误最少的表达式。枚举 3 种成对顺序、4 种逻辑连接和 8 种极性。候选含有语义等价项，结果同时报告最优候选数和不同真值函数数。同分选择固定顺序的第一项。另可用 `--csv 路径` 输入自定义无表头四列 CSV，前三列 a、b、c 为三值输入，最后一列为目标。输出为 `TLKB4` 文档，可直接导入浏览器。正确公式无须传给学习器，限定候选语言本身就是结构先验。

## 4　跨任务运行

```console
python run.py agent --kind fp32 --index 8
python run.py agent --kind t3a3 --index 8 --exact
python run.py agent --dataset har --kind t3 --index 59 --exact
python run.py agent --dataset har-offset --kind t3 --index 59 --exact
python run.py discover --dataset har-offset --kind t3a3 --seed 105 --active --budget 128 --out runs/activity.json
python run.py agent --dataset har-offset --kind t3a3 --seed 105 --session runs/activity.json --index 100
```

`digits` 使用手写数字，`har` 使用传感器，`har-offset` 使用调整输入零点后重训的传感器模型。`--seed` 101 至 120。`--kind` 可以是 fp32、int8、b1、tw、t3、t3a3。只有 t3 和 t3a3 的隐藏层与偏置均可直接编译为整数 TASM。`--pixels` 或 `--features` 可接受 64 或 561 个逗号分隔的 0..16 整数。外部传感器特征需先按 `tools/prepare_har.py` 和打包的中心、尺度做同样的预处理。

## 5　存储与运行

| 文件 | 内容 |
|---|---|
| TLN3 / .tln | 感知网络及其训练用分类头，读取时检查格式及校验码 |
| TLSD5 | 模型文件 SHA-256、原型方向、阈值、支持数、代表例子及旧表大小 |
| TLTE5 | 带完整符号表、表指纹和事件 ID 的可重放会话。事件内容为零起始符号索引及 ±1 反馈 |
| TLKB4 | 声明式规则、观测来源、目标与修订号，可在 v0.4 打开 |
| TASM / TR02 | 可读的汇编程序及其 ROM 映像 |

符号名 S001 对应内部索引 0。会话绑定具体网络，网络不匹配时拒绝推理。重训后应重建原型并重新分配原始学习事件。跨表直接复制编号没有意义。哈希用于一致性检查，不提供签名认证。

TASM 首先运行训练所得的两个隐藏层，末端分类头不参与符号决策。接着使用 DOT 和 ARGMAX 匹配原型，再以平方不等式判断是否接纳。由于一次观测最多激活一个符号，可以将互斥蕴含编译成一张查找表，最后执行三值 AND。`OUT` 依次给出最近符号编号（从 1 开始）、接纳标志、动作。未接纳时第一个编号只作解释。程序使用 27 trit 字和 trap 溢出模式，对应二补码为 64 位。输出映像含代码和工作区初始化，大小不等于 TLN 模型大小。

`results/mind/agent.tasm` 和 `agent.trm` 为 101 号 T3、128 次均匀反馈、测试图 0 的已编译示例。首 64 个内存单元为输入。`results/mind/policy.json` 是未填充当前观测的策略模板。用 `agent --kb` 可生成带完整当前观测的实例。

## 6　主要代码

| 模块 | 用途 |
|---|---|
| `knowledge.py` | 证据合并、推理、反事实、源程序编译 |
| `protocol.py`、`reason.py` | 拆分、任务、有效位实现与神经推理头 |
| `symbols.py`、`session.py` | 无标签原型、证据计数、会话与端到端 TASM |
| `induction.py` | 受限公式搜索及规则导出 |
| `online.py`、`study.py` | 主实验、选样、评价和配对统计 |
| `supplement.py` | 补充的非线性头、微调和等容量消融 |
| `domains.py`、`diagnosis.py`、`offset.py` | 跨任务复核、退化诊断和输入零点检验 |
| `audit.py`、`tools/check_agents.py` | 原始结果审计和部署核对 |

详情见 [知识库手册](KNOWLEDGE.md) 与 [实验报告](RESULTS-05.md)。
