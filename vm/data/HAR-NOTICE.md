# 手机活动数据来源与改动

Reyes-Ortiz, J., Anguita, D., Ghio, A., Oneto, L., & Parra, X. (2013). [Human Activity Recognition Using Smartphones](https://doi.org/10.24432/C54S4K) [Dataset]. UCI Machine Learning Repository.

数据采用 [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/) 授权。参见 [UCI 数据说明及许可](https://archive.ics.uci.edu/dataset/240/human%2Bactivity%2Brecognition%2Busing%2Bsmartphones) 和 [原始压缩包](https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip)。实验与分析由 TritLab 生成，不代表数据作者或 UCI 的认可。

TritLab 从官方 561 维窗口特征中按参与者和任务拆分，抽取 6,896 行，按预训练子集的均值和标准差将各维映射到 0..16 的整数。原始训练 7,352 行在前，测试 2,947 行在后。保留拼接后的零起始原行号、官方匿名参与者编号及缩放参数。重编码为 0 步行、1 上楼、2 坐、3 躺、4 下楼、5 站立。没有改动官方测试集的顺序。原始信号、视频和完整原始压缩包均未打包。实验仅使用窗口特征与行为类别。

压缩包 SHA-256 为 `c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031`。随附派生数据 har.npz 的 SHA-256 为 `8d435584b5b8a3ec1f896ecd5d9119aa79e30dacde8b7428347d9432cb5adb7b`。

需要从原始压缩包复建时，使用以下命令。通常直接使用随附 har.npz 即可。

    python tools/prepare_har.py 路径/har.zip --out runs/har.npz

不同压缩库版本产生的 ZIP 字节可能不同，可用 NumPy 对照每个数组。正式实验只读取随包核验过的本地文件。
