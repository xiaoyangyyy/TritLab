"use strict";
const LogicLab = (() => {
  const fail = (s) => {
    throw new Error(s);
  };
  const trit = (x) => {
    if (![-1, 0, 1].includes(x)) fail("真值须为 −1、0 或 1");
    return x;
  };
  const name = (x) => {
    if (typeof x !== "string" || !/^[-.\p{L}\p{N}_]{1,64}$/u.test(x))
      fail("名称只能含文字、数字、点、下划线和连字符，最长 64 字");
    return x;
  };
  const obj = (x) => x !== null && typeof x === "object" && !Array.isArray(x);
  const same = (o, allowed) => obj(o) && Object.keys(o).every((k) => allowed.includes(k));
  const dict = () => Object.create(null);
  function deps(e, out = new Set(), depth = 0) {
    if (depth > 32) fail("表达式超过 32 层");
    if (typeof e === "string") return out.add(name(e));
    if (!obj(e) || Object.keys(e).length !== 1) fail("每个表达式需要一个操作");
    const [op, x] = Object.entries(e)[0];
    if (op === "not") return deps(x, out, depth + 1);
    if (!["all", "any"].includes(op) || !Array.isArray(x) || !x.length || x.length > 256)
      fail("all / any 需要 1 至 256 个子项");
    x.forEach((a) => deps(a, out, depth + 1));
    return out;
  }
  function graph(d) {
    if (
      !same(d, ["format", "inputs", "goal", "rules", "observations", "revision"]) ||
      d.format !== "TLKB4" ||
      !Array.isArray(d.inputs) ||
      !Array.isArray(d.rules)
    )
      fail("需要 TLKB4 文档");
    if (
      !d.inputs.length ||
      d.inputs.length > 512 ||
      d.rules.length > 512 ||
      new Set(d.inputs).size !== d.inputs.length
    )
      fail("重复或过多的输入、规则");
    if ("revision" in d && (!Number.isSafeInteger(d.revision) || d.revision < 0))
      fail("版本号应为非负整数");
    const pending = new Map(),
      ids = new Set(),
      rules = dict(),
      facts = dict();
    d.inputs.forEach((k) => {
      pending.set(name(k), new Set());
      facts[k] = [];
    });
    for (const r of d.rules) {
      if (
        !same(r, ["id", "head", "expr", "then"]) ||
        ids.has(name(r.id)) ||
        d.inputs.includes(name(r.head))
      )
        fail("规则 ID 重复或与输入定义冲突");
      if ("then" in r && !trit(r.then)) fail("then 只能为 +1 或 −1");
      ids.add(r.id);
      if (!pending.has(r.head)) {
        pending.set(r.head, new Set());
        rules[r.head] = [];
      }
      rules[r.head].push(r);
      deps(r.expr).forEach((k) => pending.get(r.head).add(k));
    }
    if (!pending.has(name(d.goal))) fail("目标未声明");
    const order = [];
    while (pending.size) {
      const next = [...pending.keys()].filter((k) => !pending.get(k).size);
      if (!next.length) fail("存在循环依赖或未声明的符号");
      order.push(...next);
      next.forEach((k) => pending.delete(k));
      for (const s of pending.values()) next.forEach((k) => s.delete(k));
    }
    if ("observations" in d && !Array.isArray(d.observations)) fail("证据应为列表");
    for (const row of d.observations || []) {
      if (!same(row, ["name", "source", "value"]) || !facts[name(row.name)]) fail("只能为输入添加证据");
      name(row.source);
      trit(row.value);
      const rows = facts[row.name];
      if (rows.some((q) => q.source === row.source)) fail("同一个输入下来源不能重复");
      rows.push(row);
    }
    return { doc: d, order, facts, rules };
  }
  function evaluate(e, v) {
    if (typeof e === "string") return v[e];
    const [op, x] = Object.entries(e)[0];
    if (op === "not") return -evaluate(x, v) || 0;
    return (op === "all" ? Math.min : Math.max)(...x.map((c) => evaluate(c, v)));
  }
  function reason(g, over = {}) {
    if (!obj(over) || Object.keys(over).some((k) => !g.facts[k])) fail("只能替换输入");
    const values = dict(),
      trace = dict(),
      clashes = [];
    for (const k of g.order) {
      const reasons = g.facts[k]
        ? Object.hasOwn(over, k)
          ? [{ source: "假设", value: trit(over[k]) }]
          : g.facts[k]
        : g.rules[k].map((r) => {
            const guard = evaluate(r.expr, values);
            return {
              id: r.id,
              expr: r.expr,
              guard,
              value: "then" in r ? (guard === 1 ? r.then : 0) : guard,
            };
          });
      const pos = reasons.some((x) => x.value === 1),
        neg = reasons.some((x) => x.value === -1);
      if (pos && neg) clashes.push(k);
      values[k] = Number(pos) - Number(neg);
      trace[k] = {
        reasons,
        value: values[k],
        state:
          pos && neg
            ? "conflict"
            : pos
              ? "supported"
              : neg
                ? "refuted"
                : reasons.length
                  ? "unknown"
                  : "missing",
      };
    }
    return { value: values[g.doc.goal], values, clashes, trace };
  }
  function alternatives(g) {
    const current = reason(g),
      items = [];
    for (const key of g.doc.inputs)
      for (const v of [-1, 0, 1]) {
        if (current.values[key] === v) continue;
        const next = reason(g, { [key]: v });
        if (next.value !== current.value) items.push({ key, v, answer: next.value });
      }
    return items;
  }
  function compile(g) {
    const memory = [],
      ops = [],
      loc = dict(),
      conflicts = dict(),
      inputs = [];
    const cell = (v = 0) => memory.push(v) - 1;
    const op = (mn, a, b) => {
      const dst = cell();
      ops.push(`LD R0, ${a}`);
      if (b === undefined) ops.push(`${mn} R2, R0`);
      else ops.push(`LD R1, ${b}`, `${mn} R2, R0, R1`);
      ops.push(`ST R2, ${dst}`);
      return dst;
    };
    const lower = (e) => {
      if (typeof e === "string") return loc[e];
      const [k, v] = Object.entries(e)[0];
      if (k === "not") return op("NOT", lower(v));
      let t = lower(v[0]);
      for (const x of v.slice(1)) t = op(k === "all" ? "AND" : "OR", t, lower(x));
      return t;
    };
    const zero = cell();
    for (const k of g.order) {
      const votes = [];
      ops.push("; " + k);
      if (g.facts[k]) {
        const facts = g.facts[k].length
          ? [...g.facts[k]].sort((a, b) => (a.source < b.source ? -1 : 1))
          : [{ source: "missing", value: 0 }];
        for (const f of facts) {
          const adr = cell(f.value);
          inputs.push([k, f.source, adr]);
          votes.push(adr);
          ops.push(`LD R0, ${adr}`, "KNOWN R1, R0");
        }
      } else
        for (const r of g.rules[k]) {
          let t = lower(r.expr);
          if ("then" in r) {
            t = op("MAX", zero, t);
            if (r.then < 0) t = op("NEG", t);
          }
          votes.push(t);
        }
      if (votes.length === 1) {
        loc[k] = votes[0];
        conflicts[k] = zero;
      } else {
        let lo = zero,
          hi = zero;
        for (const vote of votes) {
          hi = op("MAX", hi, vote);
          lo = op("MIN", lo, vote);
        }
        loc[k] = op("ADD", hi, lo);
        conflicts[k] = op("MIN", hi, op("NEG", lo));
      }
    }
    ops.push("LD R8, " + loc[g.doc.goal], "OUT R8", "HALT");
    const width = Math.max(ops.length, memory.length) <= 9841 ? 9 : 18;
    const lines = [".width " + width, ".ram " + memory.length, ".overflow trap"];
    memory.forEach((v, i) => {
      if (v) lines.push(`.word ${i} ${v}`);
    });
    return { text: [...lines, ...ops].join("\n") + "\n", loc, conflicts, inputs };
  }
  return { graph, reason, alternatives, compile, evaluate, deps };
})();
if (typeof module !== "undefined" && module.exports) module.exports = LogicLab;
