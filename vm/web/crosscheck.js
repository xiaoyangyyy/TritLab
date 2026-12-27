"use strict";
const fs = require("node:fs"),
  crypto = require("node:crypto");
const Trit = require("./engine.js");
const sum = (x) => crypto.createHash("sha256").update(JSON.stringify(x)).digest("hex");
const [, , root] = process.argv;
const request = JSON.parse(fs.readFileSync(0, "utf8"));
function check(row) {
  const [src, base, inputs] = row;
  const v = new Trit.Machine(Trit.assemble(src, base), 25000).reset(inputs),
    log = [];
  let error = false;
  const init = sum(v.state(true));
  while (!v.halted && v.steps < 25000) {
    try {
      v.step();
    } catch {
      error = true;
      break;
    }
    const s = v.state(),
      w = v.last.store;
    log.push([
      s.pc,
      s.r,
      s.s,
      s.ov,
      s.sticky,
      s.acc,
      s.steps,
      s.halted,
      s.out,
      s.stack,
      s.calls,
      w ? [w[0], Trit.safe(w[1])] : null,
    ]);
  }
  const digest = sum([log, v.state(true).mem, error]);
  while (v.back()) {}
  if (sum(v.state(true)) !== init) throw new Error("undo mismatch");
  return digest;
}
const output = { programs: request.rows.map(check), models: {} };
for (const name of request.models) {
  const src = fs.readFileSync(root + "/models/" + name + ".tasm", "utf8");
  const vm = new Trit.Machine(Trit.assemble(src)),
    traces = [];
  for (const row of request.samples) {
    vm.reset(row).run(500);
    traces.push([
      ...request.regions[name].map(([a, n]) => vm.m.slice(a, a + n).map(Number)),
      Number(vm.out[0]),
    ]);
  }
  output.models[name] = sum(traces);
}
output.all9 = sum(Array.from({ length: 19683 }, (_, i) => Trit.encode(i - 9841, 9)));
console.log(JSON.stringify(output));
