"use strict";
// Shared by the offline browser and Node cross-checks. No eval or dynamic code.
const Trit = (() => {
  const spec = /*__ISA__*/ require("./isa.json");
  const safe = (x) =>
    typeof x === "bigint" ? (x < -9007199254740991n || x > 9007199254740991n ? String(x) : Number(x)) : x;
  const sign = (x) => (x > 0n ? 1 : x < 0n ? -1 : 0);
  const abs = (x) => (x < 0n ? -x : x);
  const near = (n, d) => BigInt(sign(n)) * ((abs(n) + d / 2n) / d);
  const clamp = (n, lo, hi) => (n < lo ? lo : n > hi ? hi : n);
  const fail = (msg) => {
    throw new Error(msg);
  };
  function bounds(base, width) {
    const span = BigInt(base) ** BigInt(width);
    return [-(span / 2n), (span - 1n) / 2n];
  }
  function encode(x, width, base = 3) {
    x = BigInt(x);
    const [lo, hi] = bounds(base, width);
    if (x < lo || x > hi) fail("无法在当前字长中表示");
    if (base === 2) return BigInt.asUintN(width, x).toString(2).padStart(width, "0");
    let s = "";
    for (let i = 0; i < width; i++) {
      const v = (((x + 1n) % 3n) + 3n) % 3n;
      s = "-0+"[Number(v)] + s;
      x = (x - v + 1n) / 3n;
    }
    return s;
  }
  function literal(s, constants = new Map()) {
    if (constants.has(s.toUpperCase())) return constants.get(s.toUpperCase());
    if (s.length > 180) fail("数字过长");
    if (/^[+-]?[0-9]+$/.test(s)) return BigInt(s);
    if (/^[+-]?0x[0-9a-f]+$/i.test(s)) return (s[0] === "-" ? -1n : 1n) * BigInt(s.replace(/^[-+]/, ""));
    if (/^0t[0+-]+$/i.test(s))
      return [...s.slice(2)].reduce((v, t) => v * 3n + BigInt("-0+".indexOf(t) - 1), 0n);
    fail("无效数字或未定义的符号 " + s);
  }
  function assemble(source, base = 3, policy = "auto") {
    if (source.length > 2000000) fail("源文件超过浏览器限制");
    const code = [],
      data = new Map(),
      conf = new Map(),
      labels = new Map(),
      constants = new Map();
    const reg = /^R[0-8]$/i,
      name = /^[A-Za-z_][A-Za-z_0-9]*$/;
    let line = 0;
    const num = (s) => literal(s, constants);
    const err = (msg) => fail("第 " + line + " 行 · " + msg);
    const named = (s) => name.test(s) && !reg.test(s) && !constants.has(s) && !labels.has(s);
    for (const raw of source.split(/\r\n?|\n/)) {
      line++;
      let text = raw.split(/[;#]/)[0].trim();
      if (!text) continue;
      if (text.includes(":")) {
        const key = text.slice(0, text.indexOf(":")).toUpperCase().trim();
        if (!named(key)) err("标签无效或重复");
        labels.set(key, BigInt(code.length));
        text = text.slice(text.indexOf(":") + 1).trim();
        if (!text) continue;
      }
      if (/(^,|,\s*,|,$|^\S+\s+,)/.test(text)) err("逗号位置错误");
      const [head, ...a] = text.split(/[,\s]+/),
        op = head.toUpperCase();
      if (op === ".CONST") {
        if (a.length !== 2 || !named(a[0].toUpperCase())) err("常量定义无效");
        constants.set(a[0].toUpperCase(), num(a[1]));
      } else if (op === ".WORD" || op === ".ARRAY") {
        if (a.length < 2 || (op === ".WORD" && a.length !== 2)) err("初始数据无效");
        const start = Number(num(a[0]));
        a.slice(1).forEach((v, i) => {
          if (data.has(start + i)) err("重复初始化地址 " + (start + i));
          data.set(start + i, num(v));
        });
      } else if ([".WIDTH", ".OVERFLOW", ".ENTRY", ".RAM"].includes(op)) {
        if (a.length !== 1 || conf.has(op)) err("指令重复或格式无效");
        conf.set(op, a[0]);
      } else {
        if (!Object.hasOwn(spec, op)) err("未知指令 " + op);
        if (a.length !== spec[op].length) err(op + " 需要 " + spec[op].length + " 个操作数");
        code.push({ op, a, line, text });
      }
    }
    let width = Number(num(conf.get(".WIDTH") || (base === 3 ? "9" : "16")));
    if (base === 2) width = { 3: 8, 6: 16, 9: 16, 18: 32, 27: 64 }[width] || width;
    if (!(base === 3 ? [3, 6, 9, 18, 27] : [8, 16, 32, 64]).includes(width)) fail("不支持的字长");
    const [lo, hi] = bounds(base, width);
    const size = Number(num(conf.get(".RAM") || String(Math.min(243, Number(hi) + 1))));
    const overflow = policy === "auto" ? (conf.get(".OVERFLOW") || "wrap").toLowerCase() : policy;
    if (!["wrap", "sat", "trap"].includes(overflow)) fail("溢出策略无效");
    if (size < 1 || size > hi + 1n || size > 1000000) fail("内存大小越界");
    if (!code.length || code.length > hi + 1n || code.length > 50000)
      fail("程序为空或超出浏览器指令上限");
    for (const [addr, v] of data)
      if (addr < 0 || addr >= size || v < lo || v > hi) fail("地址或初始值越界 M[" + addr + "]");
    const ranges = {
      R: [0, 8],
      A: [0, size - 1],
      J: [0, code.length - 1],
      V: [lo, hi],
      P: [1, hi],
      F: [0, width],
    };
    function parse(s, k) {
      s = s.toUpperCase();
      if (k === "R" && !reg.test(s)) err("寄存器应介于 R0 和 R8");
      const v = k === "R" ? BigInt(s[1]) : k === "J" && labels.has(s) ? labels.get(s) : num(s);
      const [a, b] = ranges[k];
      if (v < a || v > b) err("操作数越界 " + s);
      return k === "V" || k === "P" ? v : Number(v);
    }
    for (const ins of code) {
      line = ins.line;
      const { op } = ins;
      const a = (ins.a = ins.a.map((s, i) => parse(s, spec[op][i])));
      if (["ARGMAX", "TDOT", "DOT"].includes(op)) {
        a[2] = Number(a[2]);
        if (a[1] + a[2] > size || (op !== "ARGMAX" && a[0] + a[2] > size)) err("向量超出内存范围");
      }
    }
    const entry = parse(conf.get(".ENTRY") || "0", "J");
    return { code, data, size, width, base, overflow, entry };
  }
  class Machine {
    constructor(p, history = 0) {
      this.p = p;
      this.max = history;
      this.limits = [bounds(p.base, p.width), bounds(p.base, 2 * p.width)];
      this.reset();
    }
    reset(overrides = {}) {
      const m = Array(this.p.size).fill(0n);
      for (const [i, x] of this.p.data) m[i] = x;
      for (const [key, v] of Object.entries(overrides)) {
        const i = Number(key),
          x = BigInt(v),
          [lo, hi] = this.limits[0];
        if (!Number.isInteger(i) || i < 0 || i >= m.length || x < lo || x > hi)
          fail("输入值或地址越界 M[" + i + "]");
        m[i] = x;
      }
      Object.assign(this, {
        m,
        r: Array(9).fill(0n),
        acc: 0n,
        s: 0,
        ov: 0,
        sticky: false,
        pc: this.p.entry,
        steps: 0,
        halted: false,
        out: [],
        stack: [],
        calls: [],
        history: [],
        last: null,
      });
      return this;
    }
    state(memory = false) {
      const state = {
        pc: this.pc,
        r: this.r.map(safe),
        s: this.s,
        ov: this.ov,
        sticky: this.sticky,
        acc: safe(this.acc),
        steps: this.steps,
        halted: this.halted,
        out: this.out.map(safe),
        stack: this.stack.map(safe),
        calls: this.calls.slice(),
      };
      if (memory) state.mem = this.m.map(safe);
      return state;
    }
    back() {
      const h = this.history.pop();
      if (!h) return false;
      if (h.old) this.m[h.old[0]] = h.old[1];
      this.out.length = h.outlen;
      Object.assign(this, h.before);
      return true;
    }
    step() {
      if (this.halted) fail("已停机");
      const ins = this.p.code[this.pc];
      if (!ins) fail("指令地址越界，程序末尾需要 HALT");
      const { op, a } = ins,
        [i, j, k, h] = a,
        { r, m, acc } = this;
      const err = (msg) => fail("第 " + ins.line + " 行 · " + msg);
      const trit = (x) => {
        if (x < -1n || x > 1n) err("只接受 −1、0、+1");
        return x;
      };
      let v = null,
        w = null,
        cmp = null,
        store = null,
        next = this.pc + 1;
      switch (op) {
        case "LI":
          v = j;
          break;
        case "MOV":
          v = r[j];
          break;
        case "LD":
        case "ST":
        case "LDX":
        case "STX": {
          const addr = op.endsWith("X") ? Number(r[j]) : j;
          if (addr < 0 || addr >= m.length) err("访存地址越界");
          if (op[0] === "L") v = m[addr];
          else store = [addr, r[i]];
          break;
        }
        case "ADD":
          v = r[j] + r[k];
          break;
        case "ADDI":
          v = r[j] + k;
          break;
        case "SUB":
          v = r[j] - r[k];
          break;
        case "MUL":
          v = r[j] * r[k];
          break;
        case "FMUL":
          v = near(r[j] * r[k], BigInt(this.p.base) ** BigInt(h));
          break;
        case "DIV":
        case "MOD":
          if (r[k] === 0n) err("除数为 0");
          v = op === "DIV" ? r[j] / r[k] : r[j] % r[k];
          break;
        case "ABS":
          v = abs(r[j]);
          break;
        case "NEG":
          v = -r[j];
          break;
        case "MIN":
          v = r[j] < r[k] ? r[j] : r[k];
          break;
        case "MAX":
          v = r[j] > r[k] ? r[j] : r[k];
          break;
        case "SHL":
          v = r[j] * BigInt(this.p.base) ** BigInt(k);
          break;
        case "SHR":
          v = r[j] / BigInt(this.p.base) ** BigInt(k);
          break;
        case "CMP":
          cmp = sign(r[i] - r[j]);
          break;
        case "SIGN":
          v = BigInt(sign(r[j]));
          break;
        case "AND":
        case "OR":
        case "CONS": {
          const x = trit(r[j]),
            y = trit(r[k]);
          v = op === "AND" ? (x < y ? x : y) : op === "OR" ? (x > y ? x : y) : x === y ? x : 0n;
          break;
        }
        case "NOT":
          v = -trit(r[j]);
          break;
        case "KNOWN":
          v = trit(r[j]) === 0n ? -1n : 1n;
          break;
        case "JMP":
          next = i;
          break;
        case "JZ":
          if (r[i] === 0n) next = j;
          break;
        case "JN":
          if (r[i] < 0n) next = j;
          break;
        case "JP":
          if (r[i] > 0n) next = j;
          break;
        case "JNZ":
          if (r[i] !== 0n) next = j;
          break;
        case "BEQ":
          if (this.s === 0) next = i;
          break;
        case "BLT":
          if (this.s < 0) next = i;
          break;
        case "BGT":
          if (this.s > 0) next = i;
          break;
        case "BOV":
          if (this.ov) next = i;
          break;
        case "CALL":
          if (this.calls.length >= 243 || next >= this.p.code.length) err("返回地址或栈深度异常");
          next = i;
          break;
        case "RET":
          if (!this.calls.length) err("返回栈为空");
          next = this.calls.at(-1);
          break;
        case "PUSH":
          if (this.stack.length >= 243) err("数据栈溢出");
          break;
        case "POP":
          if (!this.stack.length) err("数据栈为空");
          v = this.stack.at(-1);
          break;
        case "CLR":
          w = 0n;
          break;
        case "SETACC":
          w = r[i];
          break;
        case "MAC":
          w = acc + r[i] * r[j];
          break;
        case "ACC":
          v = acc;
          break;
        case "DOT":
        case "TDOT":
          w = 0n;
          for (let t = 0; t < k; t++) w += m[i + t] * (op === "TDOT" ? trit(m[j + t]) : m[j + t]);
          break;
        case "BIAS":
          w = acc + m[i];
          break;
        case "ACT":
          v = clamp(near(acc * j, k), -h, h);
          break;
        case "ARGMAX": {
          let best = 0;
          for (let t = 1; t < k; t++) if (m[j + t] > m[j + best]) best = t;
          v = BigInt(best);
          break;
        }
        case "ASSERT":
          if (r[i] !== j) err("断言失败");
          break;
        case "CLV":
        case "HALT":
        case "NOP":
        case "OUT":
          break;
        default:
          err("无效操作码");
      }
      let ov = 0,
        z = v ?? w;
      if (z !== null) {
        const [lo, hi] = this.limits[Number(w !== null)],
          span = hi - lo + 1n;
        ov = z < lo ? -1 : z > hi ? 1 : 0;
        if (ov) {
          if (this.p.overflow === "trap") err("数值溢出，当前指令未提交");
          z = this.p.overflow === "sat" ? clamp(z, lo, hi) : ((((z - lo) % span) + span) % span) + lo;
        }
      }
      if (this.max) {
        const { pc, steps, halted, s, ov, sticky, last } = this;
        this.history.push({
          old: store ? [store[0], m[store[0]]] : null,
          outlen: this.out.length,
          before: {
            pc,
            steps,
            halted,
            s,
            ov,
            sticky,
            last,
            acc,
            r: r.slice(),
            calls: this.calls.slice(),
            stack: this.stack.slice(),
          },
        });
        if (this.history.length > this.max) this.history.shift();
      }
      if (z !== null) {
        if (v !== null) r[i] = z;
        else this.acc = z;
        this.s = sign(z);
        this.ov = ov;
        this.sticky ||= !!ov;
      }
      if (cmp !== null) this.s = cmp;
      if (store) m[store[0]] = store[1];
      if (op === "PUSH") this.stack.push(r[i]);
      if (op === "POP") this.stack.pop();
      if (op === "CALL") this.calls.push(this.pc + 1);
      if (op === "RET") this.calls.pop();
      if (op === "OUT") this.out.push(r[i]);
      if (op === "HALT") this.halted = true;
      if (op === "CLV") {
        this.ov = 0;
        this.sticky = false;
      }
      this.last = {
        pc: this.pc,
        op,
        store,
        dst: v !== null ? i : w !== null ? "ACC" : null,
        value: z,
        change:
          v !== null
            ? "R" + i + " ← " + z
            : w !== null
              ? "ACC ← " + z
              : store
                ? "M[" + store[0] + "] ← " + store[1]
                : op === "OUT"
                  ? "输出 " + r[i]
                  : op === "HALT"
                    ? "停机"
                    : op === "CMP"
                      ? "S ← " + cmp
                      : "PC → " + next,
      };
      this.steps++;
      this.pc = next;
      return this.last;
    }
    run(budget = 100000) {
      while (!this.halted) {
        if (budget-- <= 0) fail("超过执行步数上限");
        this.step();
      }
      return this;
    }
  }
  return { assemble, Machine, spec, encode, literal, safe, bounds, near };
})();
if (typeof module !== "undefined" && module.exports) module.exports = Trit;
