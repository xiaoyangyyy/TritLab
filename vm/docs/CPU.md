# TritLab CPU 0.2 开发手册

这是一台功能级的平衡三进制计算机。取指、译码、运算、写回和停机均可观察。它不模拟时钟、并行流水线、电路延时或能耗。PC 的单位为指令，步数是提交的指令数。

## 从头启动

需要 Python 3.11 或更高版本。以下命令从包含 run.py 的目录执行，不需要 NumPy。

```console
python run.py
python run.py test
python run.py number 0t+0-
python run.py run examples/add.tasm --exact --watch 2
python run.py run examples/factorial.tasm --step
python run.py run examples/sum.tasm --binary --packed
python run.py run examples/decision.tasm --set 0=0 --trace
python run.py run examples/learn_xor.tasm --exact
python run.py run examples/overflow.tasm --overflow sat
python run.py asm examples/add.tasm add.trm
python run.py run add.trm --dump memory.bin
python run.py disasm add.trm recovered.tasm
python run.py fit
python run.py verify
```

`--step` 在交互终端等待输入。按回车或 s 执行一步，c 继续到断点，u 回退一步，r 查看寄存器，m 2 查看地址 2，q 退出。管道模式输出逐步轨迹。`--break 2` 在 PC 2 执行前暂停，允许重复指定。默认最多提交 100,000 条指令，可用 `--budget` 修改。命令行交互调试保留最近 4,096 步，浏览器保留 2,048 步。Python API 可以自选历史容量。错误退出码为 2，测试失败为 1。

## 机器契约

| 部件 | 规则 |
|---|---|
| 数位 | -1、0、+1，文本依次写成 ASCII 的 -、0、+ |
| 平衡字长 | 3、6、9、18、27 trit，默认 9 |
| 二进制对照 | 8、16、32、64 位有符号二补码。三进制宽度 3/6/9/18/27 分别映射到 8/16/16/32/64 位 |
| 数值范围 | w 个 trit 包含 3^w 个值，绝对值上限 M = (3^w − 1)/2。9 trit 的 M 为 9,841 |
| 通用寄存器 | R0 至 R8，均可读写，初值 0 |
| ACC | 字长两倍。9 trit 模式下范围 −193,710,244～193,710,244 |
| 内存 | 数据 RAM 与指令区分离。默认 243 字，短字机器会缩小。地址从 0 到容量减一。最多 min(M + 1, 1,000,000) 字，指令区独立应用同样上限 |
| 栈 | 数据栈与返回栈分离，默认各 243 项，禁止越界，CALL 必须有合法返回地址 |
| 成功提交 | 正常指令 PC 加一或跳转。HALT 也算一步，PC 指向其下一位置。落出指令区在下次取指时报错 |
| 异常 | 除零、非法逻辑输入、栈异常、非法访存、断言失败和 trap 溢出均在写回前终止，当前指令的寄存器、内存、栈、输出和步数不变 |
| 溢出 | wrap 按当前范围取模。sat 截止上下界。trap 产生异常。初始数据和立即数必须可表示，不会隐式回绕 |

S 保存最近一次通用寄存器或 ACC 写回结果的符号，CMP 单独设置 S。OV 保存最近一次写回前是否负溢出、无溢出或正溢出。sticky 在任一次溢出后保持真，直到 CLV 或重置。CMP 不刷新 OV。ACT 的激活截断属于正常操作，不会置 OV。检测最近一次溢出要紧接 BOV，避免中间写值覆盖 OV。

`--exact` 对三进制 ADD、SUB、ADDI 使用逐列全加器，对 MUL、FMUL、MAC、DOT 使用数位乘积与进位，对 TDOT 逐列加减并统一归一化。除法、控制流、比较和地址计算使用宿主精确整数运算。快速引擎直接使用宿主整数，按相同字长和溢出规则写回。浏览器使用 BigInt，保持宽字精确。二进制引擎沿用相同指令语义，逻辑指令也按三值解释，移位和定点缩放基数改成 2。二进制对照有更大的数值范围，两者并非等状态数的机器。

## TASM 语法

每行一条指令，英文大小写不敏感。标签形式为 `loop:`。逗号和空白均可分隔操作数。分号或 # 引入注释。允许十进制、带 0x 前缀的十六进制及 0t 前缀的平衡三进制字面量。文本从最高位到最低位排列。例子中 0t+0- 为 9−1，即 8。程序不执行 Python 表达式。

```asm
.width 9
.ram 243
.overflow trap
.entry start
.const COUNT 3
.array 0 7 4 2
.array 3 1 -1 1
.word 6 -2

start:
  TDOT 0, 3, COUNT
  BIAS 6
  ACC R0
  OUT R0
  HALT
```

结果是 3。常量定义建议放在首次引用之前。数据初始化不得重叠。汇编器先收集标签，再解析操作数并验证范围。标签和行号只用于源码调试。反汇编保留指令及数据语义，不保留注释和符号名。二进制对照可从同一 TASM 源码构建，TR02 只存三进制程序。

## 指令集

R、X、Y 是寄存器。i 为立即数，a、b 为直接内存地址，t 为标签或 PC，n 是长度或移位量。向量非空。运算先读取全部操作数，所以目标可与输入重叠。

| 指令 | 语义 |
|---|---|
| NOP / HALT | 空操作 / 停机 |
| LI R,i / MOV R,X | 装入立即数 / 复制 X |
| LD R,a / ST R,a | M[a] 读入 R / R 写入 M[a] |
| LDX R,X / STX R,X | 以 X 的值为数据地址 |
| PUSH R / POP R | 压栈 / 弹栈至 R |
| ADD R,X,Y / ADDI R,X,i / SUB R,X,Y | 加、加立即数、减 |
| MUL R,X,Y | 全精度相乘再缩窄 |
| DIV R,X,Y / MOD R,X,Y | 商向零截断，余数为 X−商×Y，除零报错 |
| NEG R,X / ABS R,X | 取相反数 / 绝对值 |
| MIN R,X,Y / MAX R,X,Y | 较小值 / 较大值 |
| SHL R,X,n / SHR R,X,n | 乘以基数的 n 次方 / 除以基数的 n 次方并向零截断。n 可为 0 至字长 |
| FMUL R,X,Y,n | X×Y 后除以基数的 n 次方，舍入到最近整数，中点远离零。输入输出使用相同小数位数 |
| CMP X,Y / SIGN R,X | 仅设置 S 为 X−Y 的符号 / 符号写入 R |
| AND R,X,Y / OR R,X,Y | 强 Kleene 三值合取和析取，分别取 min、max |
| NOT R,X / KNOWN R,X | 三值取反 / 已知给 +1，未知给 −1 |
| CONS R,X,Y | 两个三值一致时返回该值，否则返回 0 |
| JMP t | 无条件跳转 |
| JZ R,t / JN R,t / JP R,t / JNZ R,t | R 为 0、负、正、非零时跳转 |
| BEQ t / BLT t / BGT t | S 为 0、负、正时跳转 |
| BOV t / CLV | 最近 OV 非零则跳转 / 清除 OV 和 sticky |
| CALL t / RET | 压入下一 PC 并跳转 / 弹出 PC |
| CLR / SETACC X / ACC R | 清零 ACC / 令 ACC 为 X / 将 ACC 缩窄至 R |
| MAC X,Y | ACC 增加 X×Y，在双字宽度写回 |
| DOT a,b,n / TDOT a,b,n | 两段内存点积覆盖 ACC。只在最终写回时检查溢出。TDOT 要求第二个向量为三值权重 |
| BIAS a | 将 M[a] 加至 ACC |
| ACT R,m,d,c | 将 ACC×m/d 四舍五入，中点远离零，再限制到 [−c,c]。三个常量均为正整数 |
| ARGMAX R,a,n | 取 M[a] 开始的 n 个值中首个最大值的相对下标 |
| OUT R / ASSERT R,i | 追加一个整数至输出序列 / 检查 R 等于 i |

`python run.py isa` 输出机器签名。V 表示有符号立即数，A 表示数据地址，J 表示跳转地址，P 表示正整数，F 表示小数位数或移位量。逻辑、权重和奖励在 Python API 中分别用 Logic、Weight、Reward 枚举表示。机器寄存器是不带类型标签的字，逻辑和 TDOT 在指令边界检查合法性。业务层仍需显式区分零、未知和同分。

## 数据和机器码格式

紧凑内存以 5 trit 为一组，每个数位 t 编成 t + 1。最低位先写，5 个代码按三进制合成一个 0～242 的字节。字之间不填充，可共享字节。最后一组未用高位填代码 0。全零字节对应五个 −1，五个数值为零的 trit 对应字节 121。N 个 w-trit 字需要 ceil(Nw/5) 个字节。二进制使用小端二补码。`--dump` 导出纯内存字节流，调用者需要保留字长、基数与容量。

TR02 文件头按小端 `<4sBBIIII` 排列，依次是 TR02 标识、字长、策略编号（0 回绕、1 饱和、2 中断）、RAM 字数、入口、指令数、初始化项数。紧随一个连续紧凑流，每条指令先用 4 trit 存储操作码序号减 40，再根据签名编码。寄存器以 2 trit 存编号减 4，其余字段为一个机器字。操作码顺序固定为 tritlab/asm.py 中 ISA 的声明顺序。指令之后是初始化地址和值，每项占两字。末尾 4 字节小端 CRC32 覆盖文件头及紧凑流，用于检测意外损坏。CRC 不验证来源。

## 编程接口

```python
from pathlib import Path
from tritlab.asm import assemble
from tritlab.vm import VM
from tritlab.memory import PackedRAM

program = assemble(Path("examples/add.tasm").read_text(encoding="utf-8"))
cpu = VM(program, exact=True, history=32).reset({1: 7})
cpu.run(breaks={2})
cpu.step()
assert cpu.r[2] == 15
assert cpu.back() and cpu.r[2] == 0
cpu.run()
blob = bytes(cpu.mem)
copy = PackedRAM.from_bytes(program.fmt, program.size, blob)
assert copy[2] == 15
```

## 两个学习实验

`learn_xor.tasm` 完全由虚拟机执行。输入为两个 ±1，输出在不同值时为 +1，相同值时为 −1。两个隐藏单元和一个输出单元各有两个权重及一个偏置，均从 +1 开始。每遇一行出错即换一组参数，三进制里程顺序为 +1、−1、0。默认程序第 283 组即通过，随后在相同四行上重放并输出 `[283, -1, 1, 1, -1]`。这是有限枚举与非线性表示能力的演示，四行都是训练数据，不能用来推断泛化效果。

`python run.py fit` 在训练集枚举 27 种权重。证据为已知且支持、评分为正时才参与候选，按分数降序和稳定行号选取预算允许的动作。测试集固定 512 行，两组均切换 76 次。收益由带噪声的人造教师生成，刻意让第三项有用。收益提升只检验学习流程，不能证明真实机器人收益。
