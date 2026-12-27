"use strict";
const fs = require("node:fs"),
  logic = require("./logic.js"),
  T = require("./engine.js");
const docs = JSON.parse(fs.readFileSync(0, "utf8"));
const answers = docs.map((doc) => {
  const g = logic.graph(doc),
    r = logic.reason(g),
    c = logic.compile(g);
  for (const base of [3, 2]) {
    const cpu = new T.Machine(T.assemble(c.text, base)).run();
    if (Number(cpu.out[0]) !== r.value || cpu.sticky) throw Error("JS lowering error");
    for (const key of g.order) {
      if (
        Number(cpu.m[c.loc[key]]) !== r.values[key] ||
        Number(cpu.m[c.conflicts[key]]) !== Number(r.clashes.includes(key))
      )
        throw Error("JS node mismatch");
    }
  }
  return [r.value, r.values, r.clashes, logic.alternatives(g).map((row) => [row.key, row.v, row.answer])];
});
process.stdout.write(JSON.stringify(answers));
