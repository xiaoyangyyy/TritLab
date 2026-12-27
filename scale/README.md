# TritLab Scale

[查看中文报告](TritLab-Scale-Report.md) · [下载离线实验室](https://github.com/xiaoyangyyy/TritLab/releases/download/tritlab-0.5/TritLab-Scale.html) · [对照表](tables/summary.csv) · [逐次训练](tables/individual.csv) · [数据手册](DATA.md)

这里比较 FP32、FP16、INT8、INT4 和三值权重 Transformer。当前快照收录五种格式、六个种子完整配对的 504 次训练。原方案为 9 档同参数、6 档同存储，此处增加到 10 档和 7 档。更大的配置及补测在[扩展方案](EXTENSION.md)中列出，尚未计入本版结论。

另有一份[独立语料与训练预算复核方案](REPLICATION.md)。这份方案和脚本在新语料训练之前公开，前 504 份结果没有使用《白鲸》。`python replication.py --plan` 可列出独立对照的规模，`python test_replication.py` 可离线检查实验分组和统计计算。两条命令都需要 NumPy。

## 直接运行

在这一级目录执行。Python 3.11 及以上可直接浏览数据和复核数值。吞吐按字符每秒显示，GPU 工作区按 MiB 显示。

```sh
python check_files.py
python verify_snapshot.py
python run.py show --width 1536
python run.py show --kib 16384
```

安装 NumPy 后可在 CPU 上试用本仓库的十个部署文件，或在离线网页里对比同一个英文前缀。五个 d=96 的小模型与五个 1 MiB 定长文件都来自种子 101。其余训练的性能见结果表。

```sh
python -m pip install -r requirements.txt
python run.py test
python run.py predict --mode T3 --prompt "The king " --length 24
python run.py predict --mode INT4 --slot --length 12
```

`verify_snapshot.py` 从逐次记录独立核对参数量、字节数、训练与推理速度中位数、困惑度、配对差及模型文件。它不需要 CUDA。文件夹内含源代码、汇总、分次记录及部分权重。需要原始运行目录的审计、全量网页构建和 `test --full` 用于完整实验包。

## 自行训练

实测使用 Windows、RTX 3070 Laptop GPU、CUDA 12.2、MSVC、Python 3.11 和 NumPy。安装匹配的 CUDA 工具链后在新目录进行小规模训练。训练使用原生 CUDA 与 cuBLAS。对已有文件的复核不需要编译。

```sh
python build_cuda.py
python train.py --out my-run --widths 96 --seeds 101 --steps 400 --interval 100 --keep all --verbose
```

复现实验矩阵前，先用 `python prepare_data.py --fetch` 获取经过摘要核对的跨作者文本。用 `python sweep.py --case-set primary --folder new-runs` 运行原方案，再用 `python sweep.py --case-set extension --folder new-runs` 进行扩展。完整训练耗时较长。训练器会检查显存、系统可用内存和设备温度，重新运行时跳过已完成的训练。

## 设计与边界

- [实验方案](PROTOCOL.md)定义配对、训练量、模型和读数。
- [扩展说明](EXTENSION.md)解释容量选择、学习率、显存与不确定性复测。
- [算子说明](ARITHMETIC.md)区分量化权重、激活精度和实际整数乘法。
- [数据手册](DATA.md)说明 TDL1 文件布局、原始训练记录和表字段。补测列说明的是完整实验的格式。

主图使用短上下文、三层英文字符级模型。T3 在 12 个投影矩阵上用三值代码，保留缩放与部分浮点参数。低位模型以量化感知方式训练，使用浮点主权重和优化器。单台二进制 GPU 的测量不能预测专用三进制硬件的功耗。
