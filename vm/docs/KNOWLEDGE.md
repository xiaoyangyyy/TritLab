# TritLab 0.4　可追溯三值知识库

## 几分钟看懂一次推理

打开 `TritLab.html` 的「认知实验室 → 证据推理」。摄像头认为封签完整，复核员认为封签不完整。凭证有效，没有获得特批。常规审核不能通过或否决，目标暂缓。

- 点击右侧「封签完整为真」，页面临时把封签的所有来源替换为一个肯定的假设，目标变为真。退出试算会还原，编辑中未保存的证据不会丢失。
- 点击复核员旁的 ×，撤回这一来源，摄像头的肯定仍然有效。撤销恢复冲突。点击「＋ 来源」也能添加新的来源，重复使用同名来源相当于修订。
- 选择「门禁复核」，查看多条规则如何给同一目标提供相反的结论。选择「编辑规则」可修改 JSON。「保存 JSON」导出当前快照，在试算模式下导出的是假设快照。
- 点击「送入处理器」。浏览器先核对三进制和二补码输出，再载入 TASM。运行至 HALT 之前可以单步、回退、修改内存或设置断点。寄存器 R8 和最后一条 OUT 给出结论。

命令行在包含 `run.py` 的文件夹执行，使用 Python 3.11 或更高版本。以下命令仅需标准库。

```console
python run.py reason
python run.py reason --sweep
python run.py reason --what-if seal=1
python run.py reason --retract seal:audit --save runs/approved.json --asm runs/release.tasm
python run.py reason runs/approved.json --set seal:camera=-1
python run.py run runs/release.tasm --exact
python run.py run runs/release.tasm --binary
python run.py reason knowledge/review.json --sweep
```

命令行先执行所有撤回，再执行写入。`--what-if` 单列临时结果，不污染其他字段，`--save` 和 `--asm` 只输出实际修订后的内容。这和浏览器导出当前视图快照的约定有区别。默认知识库只读，除非明确指定同一路径保存。数据仅在本机读写。

## 值与证据

| 值 | 含义 | NOT |
|---:|---|---:|
| −1 | 否定 | +1 |
| 0 | 未能确定 | 0 |
| +1 | 肯定 | −1 |

使用强 Kleene 三值逻辑。按 −1、0、+1 排序，AND 取较小值，OR 取较大值，NOT 取相反数。假且未知仍为假，真或未知仍为真。只有显式条件为真时才触发有方向的蕴含。逻辑未知、数值零、传感器值为零、分类器平局各有独立语义。

```text
常规审核 = 凭证有效 AND 封签完整
允许放行 = 常规审核 OR 获得特批
```

在相同输入名下，不同来源相互独立。同名来源只保留最后一次写入。重复提交相同值不会增加修订号。用正向支持和负向支持两个标记合并所有来源，无证据、全为零均返回零。正负同时出现也返回零，保留冲突标记。多数票不能覆盖少数来源给出的反证。冲突不会推导出任意其他命题。如果有一个独立为真的充分条件，最终目标仍可成立。执行器需要遇到任何冲突就暂停时，可显式检查 `conflicts`，这不是默认推理语义。

| 证据 | 值 | proof 中的状态 |
|---|---:|---|
| 没有此输入的记录 | 0 | missing |
| 输入全为未知，或所有蕴含均未触发 | 0 | unknown |
| 支持且没有反证 | +1 | supported |
| 反证且没有支持 | −1 | refuted |
| 支持与反证并存 | 0 | conflict |

状态标志在同一个符号上记录。一个上游冲突可导致下游没有定论。沿 `proof` 的 `depends` 回看依赖即可识别来源。

## TLKB4 交换格式

```json
{
  "format": "TLKB4",
  "inputs": ["sensor", "manual"],
  "rules": [
    {"id": "auto", "head": "ok", "expr": "sensor", "then": 1},
    {"id": "block", "head": "ok", "expr": {"not": "manual"}, "then": -1}
  ],
  "goal": "ok",
  "observations": [
    {"name": "sensor", "source": "camera", "value": 1},
    {"name": "manual", "source": "operator", "value": -1}
  ],
  "revision": 0
}
```

- 名称为 1 至 64 个文字、数字、点、下划线或连字符。输入项不能同时为派生事实。规则 ID 唯一，规则可任意排序。同一目标可有多条规则。
- `expr` 可用名称引用其他输入或派生结果，也可用 `{"all":[...]}`、`{"any":[...]}`、`{"not":...}` 嵌套。省略 `then` 为定义式，三值都向后传递。`then` 只能是 ±1，表示当条件为真时才提供该方向的证据。条件为假时没有反向推断。
- `observations` 和 `revision` 可省略。输入个数 1 至 512，规则数最多 512，表达式最多 32 层，每个 all 或 any 有 1 至 256 个子项。拒绝未声明名称、循环依赖、空运算、重复来源条目和布尔值冒充数字。
- 执行时按拓扑顺序前向重算，修改或撤回无需手动清理旧结论。每次查询都返回完整结果。`explain` 只保留到目标的依赖链，`alternatives` 找出仅替换单个输入就能改变目标的干预。它不搜索多个输入的联合干预，也不证明现实因果关系。

```python
from mind.knowledge import Knowledge, truth_check

k = Knowledge.load("knowledge/parcel.json")
assert k.infer()["proof"]["seal"]["state"] == "conflict"
assert k.infer({"seal": 1})["value"] == 1
assert k.infer()["value"] == 0
assert truth_check(k)["rows"] == 81
k.retract("seal", "audit")
print(k.explain())
program = k.compile()
print(program.inputs, program.locations, program.conflicts)
assert program.machine(exact=True).run().out == [1]
assert program.machine(binary=True).run().out == [1]
```

## 编译与验证

每个输入来源有自己的内存格。缺少来源的输入保留一个默认为零的格。KNOWN 拒绝不合法的输入。定义式使用 AND、OR 和 NOT。蕴含把条件的正值部分取出，再赋正负方向。多来源的最高正票与最低负票相加得到有符号值，二者绝对值的较小者给出冲突标志。每个节点的值和冲突标志均可经编译对象定位。

`truth_check` 穷举来源槽位。基础公式有 3 个槽位共 27 行，包裹示例有 4 个槽位共 81 行，门禁示例 27 行。每行核对 Python 知识库、快速三进制、紧凑二补码和逐位三进制的所有节点与冲突位。默认拒绝超过 10,000 行的穷举，可用 Python 指定预算。大程序仍受虚拟机的内存和指令数上限约束。

使用 Node.js 复核浏览器脚本时可运行

```console
python -S tools/check_knowledge.py --cases 1000 --node --out runs/logic.json
```

对应原始验收记录见 `results/logic.json`。随机图包含 6,903 个节点、827 处冲突和 1,788 个会改变结论的单输入假设。JavaScript 也独立编译并运行三进制与二补码程序，全部匹配。

## 语义边界

本版支持无环命题规则，未加入递归、量词、概率因果网络或跨时间推理。三值运算对重复变量不保留所有关联。例如 `p` 未知时，`p OR NOT p` 也未知。因此“枚举所有布尔补全”与本引擎只在已验证的特定公式上作等价声明。用两位布尔数区分是否已知和真假，可在二进制机器上表达相同逻辑。
