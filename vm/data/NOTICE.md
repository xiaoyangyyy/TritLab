# 数据许可与来源

E. Alpaydin 与 C. Kaynak (1998)，*Optical Recognition of Handwritten Digits* [Dataset]，UCI Machine Learning Repository。

- [数据集与作者信息](https://doi.org/10.24432/C50P49)
- [UCI 原始下载包](https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip)
- [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/)

本目录的 optdigits.tra、optdigits.tes 和 optdigits.names 为原文件，未改变内容。训练脚本从官方训练文件额外划出验证集，HTML 把官方测试表按原顺序转换为字节数组。实验生成的模型、预测、图表和指标均由 TritLab 计算，不代表原作者或 UCI 的背书。

| 文件 | SHA-256 |
|---|---|
| optdigits.tra | e1b683cc211604fe8fd8c4417e6a69f31380e0c61d4af22e93cc21e9257ffedd |
| optdigits.tes | 6ebb3d2fee246a4e99363262ddf8a00a3c41bee6014c373ed9d9216ba7f651b8 |

每行依次为 64 个像素和 1 个整数标签。8 × 8 数组按行展开。官方训练文件有 3,823 行，测试文件有 1,797 行，训练和测试的书写者分离。
