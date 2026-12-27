"""Small Harvard VM. Each instruction commits all changes or none."""

from collections import deque
from dataclasses import dataclass

from .asm import Program
from .memory import PackedRAM
from .numeric import Logic, add_exact, bounds, check_trit, div0, mul_exact, nearest, sign, tdot_exact


class Fault(RuntimeError):
    def __init__(self, pc, ins, msg):
        self.pc, self.ins = pc, ins
        super().__init__(f"PC {pc} (line {ins.line}, {ins}): {msg}" if ins else f"PC {pc}: {msg}")


class Budget(Fault):
    pass


@dataclass(frozen=True)
class Change:
    regs: tuple
    acc: int
    sign: int
    ov: int
    sticky: bool
    pc: int
    store: tuple | None
    stack: tuple
    calls: tuple
    outlen: int


class VM:
    """exact enables digit-level arithmetic. Fast mode preserves the ISA."""

    def __init__(self, p: Program, *, exact=False, history=0, stack_limit=243, packed=None):
        if exact and p.fmt.radix != 3:
            raise ValueError("digit engine requires ternary program")
        if history < 0 or stack_limit < 1:
            raise ValueError("invalid history or stack size")
        self.p, self.fmt, self.exact = p, p.fmt, exact
        self.packed = exact if packed is None else packed
        self._image = None
        self.history = deque(maxlen=history)
        self.stack_limit = stack_limit
        self.reset()

    def reset(self, values=None):
        if self._image is None:
            mem = [0] * self.p.size
            for a, v in self.p.data:
                mem[a] = v
            self._image = bytes(PackedRAM.load(self.fmt, mem)) if self.packed else tuple(mem)
        mem = (
            PackedRAM.from_bytes(self.fmt, self.p.size, self._image)
            if self.packed
            else list(self._image)
        )
        lo, hi = bounds(self.fmt.radix, self.fmt.width)
        for a, x in (values or {}).items():
            if type(a) is not int or not 0 <= a < len(mem):
                raise ValueError(f"invalid address {a}")
            if type(x) is not int or not lo <= x <= hi:
                raise ValueError(f"invalid input {x}")
            mem[a] = x
        self.mem = mem
        self.r = [0] * 9
        self.pc = self.p.entry
        self.acc = self.s = self.ov = self.steps = 0
        self.sticky = self.halted = False
        self.stack = []
        self.calls = []
        self.out = []
        self.history.clear()
        self.last_store = None
        return self

    def state(self, memory=False):
        d = dict(
            pc=self.pc,
            r=self.r.copy(),
            s=self.s,
            ov=self.ov,
            sticky=self.sticky,
            acc=self.acc,
            steps=self.steps,
            halted=self.halted,
            out=self.out.copy(),
            stack=self.stack.copy(),
            calls=self.calls.copy(),
        )
        if memory:
            d["mem"] = self.mem.copy()
        return d

    def back(self):
        if not self.history:
            return False
        h = self.history.pop()
        self.r[:] = h.regs
        self.acc, self.s, self.ov, self.sticky, self.pc = h.acc, h.sign, h.ov, h.sticky, h.pc
        if h.store:
            self.mem[h.store[0]] = h.store[1]
        self.stack[:], self.calls[:] = h.stack, h.calls
        del self.out[h.outlen :]
        self.halted = False
        self.steps -= 1
        self.last_store = None
        return True

    def run(self, budget=100000, *, breaks=(), observer=None):
        if type(budget) is not int or budget < 0:
            raise ValueError("invalid instruction budget")
        stop = self.steps + budget
        while not self.halted and self.pc not in breaks:
            if self.steps >= stop:
                raise Budget(self.pc, None, "instruction budget exhausted")
            ins = self.step()
            if observer is not None:
                observer(self, ins)
        return self

    def step(self):
        if self.halted:
            raise Fault(self.pc, None, "halted")
        if not 0 <= self.pc < len(self.p.code):
            raise Fault(self.pc, None, "fell off instruction memory")
        ins = self.p.code[self.pc]
        try:
            self._exec(ins)
        except (ValueError, ArithmeticError) as e:
            raise Fault(self.pc, ins, str(e)) from e
        return ins

    def _exec(self, ins):
        op, a = ins.op, ins.args
        f, r, m, w = self.fmt, self.r, self.mem, self.fmt.width
        pc = self.pc + 1
        val = wide = sflag = store = None
        if op == "LI":
            val = a[1]
        elif op == "MOV":
            val = r[a[1]]
        elif op in ("LD", "LDX", "ST", "STX"):
            i = a[1] if op in ("LD", "ST") else r[a[1]]
            if not 0 <= i < len(m):
                raise ValueError(f"address {i} outside RAM")
            if op.startswith("L"):
                val = m[i]
            else:
                store = (i, r[a[0]])
        elif op in ("ADD", "ADDI", "SUB"):
            x = r[a[1]]
            y = a[2] if op == "ADDI" else r[a[2]]
            if op == "SUB":
                y = -y
            val = add_exact(x, y, w) if self.exact else x + y
        elif op in ("MUL", "FMUL", "MAC"):
            i = 0 if op == "MAC" else 1
            x, y = r[a[i]], r[a[i + 1]]
            z = mul_exact(x, y, w) if self.exact else x * y
            if op == "MAC":
                wide = add_exact(self.acc, z, w * 2) if self.exact else self.acc + z
            elif op == "MUL":
                val = z
            else:
                val = nearest(z, f.radix ** a[3])
        elif op in ("DIV", "MOD"):
            x, y = r[a[1]], r[a[2]]
            q = div0(x, y)
            val = q if op == "DIV" else x - q * y
        elif op == "NEG":
            val = -r[a[1]]
        elif op == "ABS":
            val = abs(r[a[1]])
        elif op == "MIN":
            val = min(r[a[1]], r[a[2]])
        elif op == "MAX":
            val = max(r[a[1]], r[a[2]])
        elif op == "SHL":
            val = r[a[1]] * f.radix ** a[2]
        elif op == "SHR":
            val = div0(r[a[1]], f.radix ** a[2])
        elif op == "CMP":
            sflag = sign(r[a[0]] - r[a[1]])
        elif op == "SIGN":
            val = sign(r[a[1]])
        elif op in ("AND", "OR", "NOT", "KNOWN", "CONS"):
            x = Logic(r[a[1]])
            if op == "NOT":
                val = (~x).value
            elif op == "KNOWN":
                val = 1 if x is not Logic.UNKNOWN else -1
            else:
                y = Logic(r[a[2]])
                if op == "CONS":
                    val = x.value if x == y else 0
                else:
                    val = ((x & y) if op == "AND" else (x | y)).value
        elif op in ("JMP", "JZ", "JN", "JP", "JNZ", "BEQ", "BLT", "BGT", "BOV"):
            if (
                op == "JMP"
                or op == "JZ"
                and r[a[0]] == 0
                or op == "JN"
                and r[a[0]] < 0
                or op == "JP"
                and r[a[0]] > 0
                or op == "JNZ"
                and r[a[0]] != 0
                or op == "BEQ"
                and self.s == 0
                or op == "BLT"
                and self.s < 0
                or op == "BGT"
                and self.s > 0
                or op == "BOV"
                and self.ov
            ):
                pc = a[-1]
        elif op in ("PUSH", "CALL"):
            if len(self.stack if op == "PUSH" else self.calls) >= self.stack_limit:
                raise ValueError("stack overflow")
            if op == "CALL":
                if pc >= len(self.p.code):
                    raise ValueError("invalid return address")
                pc = a[0]
        elif op == "POP":
            if not self.stack:
                raise ValueError("empty data stack")
            val = self.stack[-1]
        elif op == "RET":
            if not self.calls:
                raise ValueError("empty return stack")
            pc = self.calls[-1]
        elif op == "CLR":
            wide = 0
        elif op == "SETACC":
            wide = r[a[0]]
        elif op == "ACC":
            val = self.acc
        elif op in ("DOT", "TDOT"):
            x, y, n = a
            xs, ys = m[x : x + n], m[y : y + n]
            if self.exact and op == "TDOT":
                wide = tdot_exact(xs, ys, w)
            elif self.exact:
                # Accumulate without intermediate saturation, including long DOT.
                # 3w trits suffice for every legal vector (length <= word max).
                wide = 0
                for u, v in zip(xs, ys):
                    if u and v:
                        prod = mul_exact(u, v, w)
                        wide = add_exact(wide, prod, 3 * w)
            else:
                if op == "TDOT":
                    for weight in ys:
                        check_trit(weight)
                wide = sum(u * v for u, v in zip(xs, ys))
        elif op == "BIAS":
            wide = add_exact(self.acc, m[a[0]], 2 * w) if self.exact else self.acc + m[a[0]]
        elif op == "ACT":
            _, mul, den, cap = a
            val = max(-cap, min(cap, nearest(self.acc * mul, den)))
        elif op == "ARGMAX":
            _, start, n = a
            row = m[start : start + n]
            val = row.index(max(row))
        elif op == "ASSERT":
            if r[a[0]] != a[1]:
                raise ValueError(f"assertion failed: got {r[a[0]]}")
        elif op not in ("NOP", "HALT", "OUT", "CLV"):
            raise ValueError(f"unsupported opcode {op}")

        if val is not None:
            val, ov = f.narrow(val)
        elif wide is not None:
            wide, ov = f.narrow(wide, True)
        if self.history.maxlen:
            old = (store[0], m[store[0]]) if store else None
            self.history.append(
                Change(
                    tuple(r),
                    self.acc,
                    self.s,
                    self.ov,
                    self.sticky,
                    self.pc,
                    old,
                    tuple(self.stack),
                    tuple(self.calls),
                    len(self.out),
                )
            )
        # Commit only after all possible faults.
        self.last_store = store
        if store:
            m[store[0]] = store[1]
        if val is not None or wide is not None:
            if val is not None:
                r[a[0]] = val
                self.s = sign(val)
            else:
                self.acc = wide
                self.s = sign(wide)
            self.ov = ov
            self.sticky |= bool(ov)
        if sflag is not None:
            self.s = sflag
        if op == "PUSH":
            self.stack.append(r[a[0]])
        elif op == "POP":
            self.stack.pop()
        elif op == "CALL":
            self.calls.append(self.pc + 1)
        elif op == "RET":
            self.calls.pop()
        elif op == "CLV":
            self.ov = 0
            self.sticky = False
        elif op == "OUT":
            self.out.append(r[a[0]])
        elif op == "HALT":
            self.halted = True
        self.pc = pc
        self.steps += 1
