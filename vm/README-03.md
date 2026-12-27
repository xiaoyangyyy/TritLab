# TritLab 0.3.0  ·  平衡三进制计算实验室

一个可离线运行的三进制处理器、TASM 工具链和多层三值网络。v0.3 完整包含 CPU 0.2。根据提供的 v0.1 文字规格重新实现，没有读取到最初的 HTML 和源码包。保留了基础示例和常用命令，不保证兼容未提供的旧指令、旧模型文件和旧教学数据。

## 先运行，再读代码

1. 直接用新版 Chrome 或 Edge 打开 **TritLab.html**，不需要服务器、账号或联网。首页预执行了传感器示例的前 10 步。重置可以回到入口。
2. 在「处理器」中把证据改成「未知」，观察 TDOT 是否被跳过。再选「原生学习 · XOR」，以全速运行，会得到第 283 组参数及四行真值表。
3. 在「手写识别」中选择三值整数模型，点击「下一张错例」。点隐藏单元或分类条，检查每项权重的贡献，跳到对应 TDOT，单步观察 ACC、激活和写回。
4. 在「训练场」训练两套网络，点击决策图任一点，再送入处理器。页面在本机实时计算，刷新会丢失训练状态。可在处理器下载当前 TASM。
5. 在「对照实验」查看 60 次训练结果，点击「运行本机自检」。该自检重算编解码和两个三值模型的全部测试集预测，不会重新执行历史计时。

## Python 快速开始

解压整个目录，进入 run.py 所在目录。Python 3.11+ 可直接模拟、调试和运行已训练整数模型。

```console
python run.py
python run.py test
python run.py run examples/add.tasm --step
python run.py run examples/learn_xor.tasm --exact
python run.py predict --index 37 --engine exact
python run.py predict --index 37 --engine binary
python run.py predict --index 120 --export sample.tasm
python run.py run sample.tasm --watch 6735
python run.py fit
```

要重新训练或运行数值基准，安装 NumPy。没有 NumPy 时需要它的测试会显示跳过。训练会新建 runs 目录，内置参考文件保持不变。

```console
python -m pip install -r requirements.txt
python run.py train --kind t3 --epochs 60 --seed 17
python run.py train --kind t3a3 --hidden 48 24 --out runs/small
python run.py predict --model runs/train/t3.tln --index 37
python run.py experiment
python run.py bench
```

## 深度验收

| 命令 | 范围 | 额外环境 |
|---|---|---|
| `python run.py test` | 47 项单元与集成测试，含预测表和计时复核 | NumPy 可启用全部测试 |
| `python run.py verify` | 随机算术、机器码、异常、回退 | Python 标准库 |
| `python run.py verify --full --node --out runs/verification.json` | 6 trit 穷举加法、十万组随机加乘、5,090 个跨语言程序及两套模型全量逐层比对 | NumPy、Node.js，实测 Node 22 |
| `python run.py bench --native` | 计时前验证 AVX2 的 FP32、INT16、INT8、三值符号和逐行解包内核 | NumPy、AVX2、C++17 编译器 |
| `python build_web.py` | 由 web 源文件和已发布结果重建单个 HTML | Python 标准库 |
| `python tools/browser_test.py` | 离线 Chrome 全流程与多种屏宽测试 | 可选 Playwright Python 和本机 Chrome |
| `python check_files.py` | 核验发行包中每个原始文件的摘要 | Python 标准库 |

全量验证比单元测试耗时更长。Windows 上原生测试会优先使用已配置好的 cl.exe，或查找 Visual Studio 的 x64 构建工具。在 x86-64 Linux 上尝试调用 c++。内核只针对附带的固定网络。没有对应环境可直接查看实测结果，基础功能不依赖编译器。只在可信脚本和源码目录执行编译。

## 从哪里开始阅读

| 文件 | 用途 |
|---|---|
| [docs/CPU.md](docs/CPU.md) | 指令、溢出、紧凑内存、TR02 机器码、调试 API |
| [docs/NETWORK.md](docs/NETWORK.md) | 量化训练、整数推理、内存地图、TLN3、接入其他数据 |
| [docs/REPORT.md](docs/REPORT.md) | 测试与基准报告、数值解释和限制 |
| [data/NOTICE.md](data/NOTICE.md) | UCI 数据、出处和 CC BY 4.0 许可 |
| examples/ | 10 个可编辑 TASM 示例 |
| models/ | 6 份种子 17 模型，2 份完整 TASM 和 2 份机器码 |
| tritlab/ | 数位、RAM、汇编器、解释器、训练、编译、验证、基准 |
| native/kernels.cpp | AVX2 整数、浮点及压缩推理内核源码 |
| results/ | 逐样本预测、混淆矩阵、学习曲线、验证记录及原始计时 |
| tests/ 与 tools/ | Python 测试和浏览器端到端检查 |

**推荐默认使用 t3。** 它保留了整数激活，支持逐层检查，配对实验平均准确率 95.72%。FP32 为 95.90%，权重和隐藏激活都限制到三值的 t3a3 为 93.81%。速度和大小的含义见报告。此版本没有连接真实机器人、CSI-Embodied，也未模拟电气特性或测量功耗。
