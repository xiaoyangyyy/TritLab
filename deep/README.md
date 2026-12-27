# TritLab Deep　普通深度网络的三值权重实验

> **GitHub 版本**　当前目录包含源码、离线网页、汇总结果、逐次得分表，以及测试用的 20 组组合推理样本。安装依赖后可以直接运行 `python tests.py`。需要全部 618 个模型和逐样本记录的复核步骤（包括 `python metrics.py`），请在[完整实验包](https://github.com/xiaoyangyyy/TritLab/releases/download/tritlab-0.5/TritLab-Deep.zip)解压后的独立目录里执行。

直接打开 **TritLab-Deep.html**。它是 v0.5 的独立对照实验，保留现有模拟器文件不变。无需安装、登录或连接服务器。报告见同目录的 **TritLab-Deep-Report.md**。

## 从三个问题开始

1. 进入 Transformer，在「同宽度」和「同文件上限」之间切换。比较同宽度的质量代价，以及固定文件预算允许的模型宽度。输入词表范围内的短英文，点击「补一个字符」查看不同网络的下一步预测。
2. 进入 CNN，切换「直接转三值」「转换后校准」和「三值 T3」。选择测试图，拖动遮挡滑块。右侧是种子 101 的实时结果，表格是完整原测试集的多种子得分。
3. 在 GNN 查看削弱图传播后的变化。在「组合推理」切换感知模型、推理输入和三条证据。三值规则和布尔加有效位实现的输出一致。网页展示后两项的本地预计算结果。

## 复核与运行

网页无需 Python。复核环境为 Python 3.11.4、NumPy 2.2.6、PyTorch 2.5.1。提交的图网络与推理模块复核使用 CPU 版 PyTorch，CNN 与字符预测在 CUDA 12.1 版 PyTorch 上训练和复算。如果已有相应环境可直接运行。源码命令均在本目录执行。

    python check_files.py
    python -m pip install -r requirements.txt
    python tests.py
    python metrics.py

前一个命令只需 Python 标准库，核验本包清单。单元测试只依赖本包和核心 Python 依赖。汇总脚本核对模型校验值、验证集选模、初始权重、采样签名、测试目标、逐样本预测和损失，再重建两张 CSV 与 summary.json，不需要重新训练。

重新计算模型输出需要获取三个公开数据集。原始文件约 31 MB，下载到本地 data 目录。每个文件均核对摘要。数据作者和转换说明见 [data/NOTICE.md](data/NOTICE.md)。

    python datasets.py --fetch
    python recheck.py --part graph
    python recheck.py --part heads
    python recheck.py --part vision --device cuda
    python browser_math.py
    python build_ui.py

没有可用的 CUDA 时用 `--device cpu`。跨平台浮点舍入可能产生微小差别。browser_math.py 另外需要 Node.js 以独立执行网页的推理引擎。可选的 test_page.py 使用 Playwright 和本机 Chrome。脚本在无外部网络的浏览器上下文中检查六种宽度、四个任务和导出文件。

### 单独训练一个模型

    python graph.py --seeds 101 --modes T3 --budgets 20
    python vision_text.py cnn --seeds 101 --modes T3
    python vision_text.py gpt --seeds 101 --modes T3

这些命令默认用 CPU，写入 runs 目录。后两条可加 `--device cuda --capture` 启用图捕获。训练程序在目标目录已有对应 record.json 时跳过这组任务。更改超参数、版本或数据集时，请用 `--out` 指定新的实验目录。

### 重复整套实验

    python repeat.py --out rerun --device cuda --fetch

没有支持 AVX2、FMA3 和 F16C 的 x86-64 处理器或 C++ 编译器时，可以仅做学习与普通 PyTorch 基准。该方式不生成含专用 CPU 成绩的新页面，发布版页面仍可用。

    python repeat.py --out rerun-cpu --device cpu --fetch --no-native

全套包含 404 个主模型及补充模型的训练、300 个推理模块的训练、校准和逐样本汇总，耗时明显高于单个实验。不同显卡、CPU、数值库、算子算法与批处理实现可能造成变化。完整划分与方法见 [PROTOCOL.md](PROTOCOL.md)。

### 可选的 CPU 解码器

Windows 使用 Visual Studio C++ x64 工具和 vswhere，Linux 可使用支持 C++17 的相应 x86 编译器。仅在本次 Windows 主机验证。源包不附可执行文件，首次调用从 decoder.cpp 编译。它只支持这里宽度 96 的三层、四头字符模型。

    python native.py --build --context "The king"
    python speed.py native
    python speed.py torch
    python speed.py audit --all-seeds

测速脚本会写入所选结果树的 checks 目录。要保留原始计时，请复制结果树并加 `--root`。原始发布包的测试结果保存在 results，清单用来验证发布时的内容。在原目录重生成汇总或基准后，清单可以检测到改动。

## 数据与源码索引

| 位置 | 内容 |
|---|---|
| `nets.py`、`packed.py` | 神经网络、量化、直通梯度与二进制存储格式 |
| `datasets.py`、`graph.py`、`vision_text.py` | 数据校验和划分、训练与验证集选模 |
| `calibrate.py`、`edge_probe.py` | 只更新批归一化统计量，以及减弱邻居信息的诊断 |
| `bridge/`、`export_bridge.py` | v0.5 感知表示、组合任务与旧模型基线 |
| `reasoning.py`、`fastheads.py` | 单模型定义、独立参数分组训练与复核 |
| `decoder.cpp`、`native.py`、`speed.py` | 逐字符解码、权重布局、计时和误差核对 |
| `results/scores.csv` | 618 份推理文件的逐种子得分、字节数、校验信息 |
| `results/reasoning.csv` | 组合推理得分，包含复用的旧版基线 |
| `results/*/*/*.tdl` | 模型权重，按任务、宽度、训练预算、种子和模式分组 |
| `results/*/*/*.npz` | 测试索引、目标、预测和逐项负对数似然 |
| `results/reasoning/` | 推理模块的参数、预测、训练曲线和精度 |
| `results/checks/` | 浏览器精度核验、传播诊断、原生解码核验、重放与计时原始记录 |
| `results/summary.json` | 多种子均值、波动区间、配对差和逐组合统计 |
| `shell.html`、`inference.js`、`views.js`、`style.css` | 单文件应用模板、浏览器推理和视图 |

如需从 v0.5 的原始模型重建 bridge，运行 `python export_bridge.py "已解压的 TritLab-0.5 根目录"`。该路径应包含 mind、tritlab、models 及 results/mind/rows。普通复核无需旧版安装。
