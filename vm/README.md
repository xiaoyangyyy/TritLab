# TritLab 0.5　平衡三进制神经符号实验室

完整包可独立使用，包含 0.2 CPU、0.3 感知网络、0.4 三值知识库和 0.5 符号发现与反馈学习。浏览器实验无需联网或服务器。先看 [实测对照报告](docs/RESULTS-05.md)。

**实验结果**　显式规则能改善这组未见组合上的表现，更新符号能改善对新输入的处理。带有效位的二进制规则与三值规则逐项一致。两类真实输入和合成动作反馈未显示三进制本身有稳定的学习优势。

## 一分钟体验

1. 解压后用新版 Chrome 或 Edge 打开 `TritLab.html`。默认图 8 的旧表判断为拒识，扩充后匹配 S024。点「本地重建符号表」，浏览器重新编码 1,200 条无数字标签输入，检查两轮原型、接纳阈值与样本归属。
2. 点「调整这个符号的反馈」。默认有 2 次 A，增加一次 B 后，对图 8 的判断从选择 A 变成暂缓。撤回最近一次教学就能恢复。可从零回放，或切换主动选样。刷新前请导出会话。
3. 回到「符号发现」点「看推理」，查看从 S024 到动作的规则链。点「送入处理器」可调试当前知识库。若在「符号发现」直接送入处理器，会包含整条网络和符号匹配程序。点击运行后依次输出符号编号、接纳标志和动作。
4. 在「证据推理」选择包裹放行或门禁复核，修改证据。点「手写输入」可用旧版画板自绘图像，再点「匹配符号」交给新模型。
5. 「认知对照」展示主实验学习曲线、置信区间和组合推理，页面底部提供一键本机自检。「跨任务」比较手写和手机传感器任务。「对照实验」保留 v0.3 的十分类与计时结果。
   
浏览器里用于符号发现的是 101 号八分类 T3 网络。旧「手写识别」中保留的十分类网络使用另一套训练数据和参数。传回认知实验室时只传像素。浏览器个人教学不会改写压缩包中的对照统计。导入会话需匹配 101 号手写 T3 模型。

## Python 3.11 及以上

在解压后包含 `run.py` 的目录执行。仅运行虚拟机、已编译智能体或知识库时可只用标准库。

```console
python check_files.py
python -S run.py reason --sweep
python -S run.py reason --retract seal:audit
python -S run.py run results/mind/agent.trm --exact
python -S run.py run results/mind/agent.tasm --binary
```

自动发现、重新训练、统计分析和构建 v0.5 HTML 需要 NumPy。在已有环境里可以直接使用。复现实验时推荐与本次相同的 Python 3.11 和 NumPy 2.2.6。

```console
python -m pip install -r requirements.txt
python run.py test
python run.py discover --budget 128 --out runs/lesson.json
python run.py agent --session runs/lesson.json --index 8 --exact --kb runs/agent.json --asm runs/agent.tasm
python run.py teach runs/lesson.json event1 --symbol S024 --value -1
python run.py agent --session runs/lesson.json --index 8
python run.py teach runs/lesson.json event1 --retract
python run.py induce --out runs/rule.json
python run.py agent --kind fp32 --index 8
python run.py agent --kind t3a3 --index 8 --exact
python run.py agent --dataset har --index 59
python run.py agent --dataset har-offset --index 59
```

## 验证与复现

以下命令直接核对随包发布的结果。`--full` 会逐位执行示例模型的全部 1,797 张图，耗时较长。`check_agents.py` 对 120 个整数智能体抽取不同测试行，增加 `--full` 可以让所有抽中行也经逐位执行。

```console
python run.py verify-mind --full --out runs/audit.json
python run.py cross-study --audit --out results/domain
python run.py offset-study --audit --out results/offset
python tools/check_agents.py --out runs/deploy.json
```

下列命令分别重新训练主实验 80 个模型、额外的 160 个跨任务模型和 120 个零点调整模型。新结果放在 `runs`，不覆盖发布数据。建议顺序执行，大量复算时减少同时打开的浏览器页面。省略 `--refit` 并使用默认模型路径即可只重算评估。

```console
python run.py study --refit --out runs/main
python tools/repeat_mind.py runs/main
python run.py cross-study --refit --main runs/main/models --primary runs/main --out runs/cross
python tools/repeat_secondary.py domain runs/cross
python run.py offset-study --refit --base runs/cross --reference runs/cross/models --out runs/offset
python tools/repeat_secondary.py offset runs/offset
```

严格复现脚本按原始数组内容和模型文件比对。跨版本、跨硬件的浮点结果可能不同。`study`、`cross-study`、`offset-study` 是三个任务，不能把某个任务的结果目录当作另一个任务的输入目录。

可选的开发检查需要 Node.js，浏览器自动验收需另装 Playwright 和 Chrome。使用离线 HTML 本身不需要这些开发工具。

```console
python build_web.py
python -S tools/check_knowledge.py --cases 1000 --node
python run.py verify --node
python tools/browser_mind.py
python tools/browser_test.py
```

## 资料与数据

| 想了解的内容 | 入口 |
|---|---|
| 三值语义、来源与规则 | [知识库手册](docs/KNOWLEDGE.md) |
| 自动生成符号、规则搜索和部署 | [开发说明](docs/COGNITION.md) |
| 主实验与追加对照 | [主方案](docs/PROTOCOL-05.md) · [追加分析](docs/EXPLORATORY-05.md) |
| 第二类任务与失败诊断 | [跨任务方案](docs/PROTOCOL-HAR.md) · [输入敏感性](docs/SENSITIVITY.md) |
| 数据许可和预处理 | [Optdigits](data/NOTICE.md) · [HAR](data/HAR-NOTICE.md) |
| 其他命令和原始基准 | [0.3 操作手册](README-03.md) · [指令集](docs/CPU.md) · [网络](docs/NETWORK.md) |
| 主实验原始值 | `results/mind/study.json`、`summary.json`、`rows/`、`extra/`、`supplement.json` |
| 跨任务数据 | `results/domain/` 和 `results/offset/` 各含模型评估、原始预测、汇总及审计记录 |

测试基于 0.3 原有软件与数据扩展。TASM 虚拟机是在二进制宿主上运行的功能模拟器。模型训练、聚类和任务生成由 Python 实现。决策部署和知识库推理可编译到已有指令集，不依赖新增的专用神经符号指令。当前没有真实机器人驱动、原生芯片速度或功耗结论。
