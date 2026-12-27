# 数据与使用说明

本包提供本机训练的模型、逐样本结果、复核用的派生特征以及读取数据的脚本。源数据可以通过 `python datasets.py --fetch` 下载到本目录。只下载校验表里缺失的文件，逐一核对 SHA-256。未把外部代码或来源不明的序列化对象作为数据载入。原始语料、引文数据与完整图像压缩文件不在发布包中。

- **Tiny Shakespeare** 来自 Andrej Karpathy 的 [char-rnn 数据目录](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare)，取该项目的 input.txt。[nanoGPT 的字符处理示例](https://github.com/karpathy/nanoGPT/blob/master/data/shakespeare_char/prepare.py) 也指向同一文件。本实验使用从训练段建立的字符索引，按时间顺序单独分出验证段和测试段。离线页内置词表和自拟短输入。
- **Fashion-MNIST**，Han Xiao、Kashif Rasul、Roland Vollgraf，Zalando Research，2017。[数据及说明](https://github.com/zalandoresearch/fashion-mnist)，[论文](https://arxiv.org/abs/1708.07747)。使用原始 fashion 目录下四个 gzip 文件。网页包含测试集各类按原始行序的前六张图，并允许本地遮挡。使用许可见同目录的 `FASHION-LICENSE`，网页内也附有该许可。
- **Cora**，LINQS [关系数据目录](https://linqs.org/datasets/)，[公开文本包](https://linqs-data.soe.ucsc.edu/public/lbc/cora.tgz)。参见 Sen 等，[Collective Classification in Network Data](https://linqs.org/assets/resources/sen-aim08.pdf)。只读压缩包内的 cora.content 和 cora.cites。本实验改变了图的方向、自环和抽样方式，不能把结果直接当成其他划分的公开排行榜成绩。网页样本仅显示测试序号、类别、邻居数和预测结果。
- **Optical Recognition of Handwritten Digits**，E. Alpaydin 与 C. Kaynak，1998。[UCI 数据集](https://doi.org/10.24432/C50P49)，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 授权使用。TritLab v0.5 选定训练子集，训练感知模型并组合为带掩码的三输入问题。本包在 bridge 目录复用隐藏特征、测试顺序、标签与 v0.5 原始预测，另以相同训练池构造覆盖全部 27 种组合的对照。网页展示其中的汇总得分。需要重新构建这部分时，把 v0.5 源码包解压后传给 `export_bridge.py`。

所有比较和结论由 TritLab 在本机独立产生。原作者没有参与本实验。
