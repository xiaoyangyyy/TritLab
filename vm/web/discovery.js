"use strict";
const SymbolsLab = (() => {
  const dot = (a, b) => {
    let t = 0;
    for (let j = 0; j < a.length; j++) t += a[j] * b[j];
    return t;
  };
  const unit = (x) => {
    const n = Math.sqrt(dot(x, x)) || 1;
    return x.map((v) => v / n);
  };
  const best = (v, W) => {
    let top = -Infinity,
      id = -1;
    for (let i = 0; i < W.length; i++) {
      const c = dot(v, W[i]);
      if (c > top) {
        id = i;
        top = c;
      }
    }
    return { id, top };
  };
  const even = (x) => {
    const n = Math.floor(x);
    return x - n === 0.5 ? (n % 2 === 0 ? n : n + 1) : Math.round(x);
  };
  const quantile = (rows, q) => {
    const arr = rows.slice().sort((a, b) => a - b),
      i = (arr.length - 1) * q;
    return arr[Math.floor(i)] + (arr[Math.ceil(i)] - arr[Math.floor(i)]) * (i - Math.floor(i));
  };
  function recognize(h, b) {
    const { id, top } = best(h, b.vectors),
      s = dot(h, h);
    return {
      id,
      top,
      score: s ? top / (1024 * Math.sqrt(s)) : 0,
      cut: b.cuts[id] / 1024,
      ok: top > 0 && top ** 2 >= s * b.cuts[id] ** 2,
    };
  }
  function directions(data, cap) {
    const x = data.map(unit).filter((v) => dot(v, v) > 0.25);
    if (x.length < 5 || cap < 1) return [];
    let centers = [x[0]];
    const scores = x.map((v) => dot(v, x[0]));
    while (centers.length < cap) {
      const min = Math.min(...scores);
      if (min >= 0.82) break;
      const z = x[scores.indexOf(min)];
      centers.push(z);
      x.forEach((v, i) => {
        scores[i] = Math.max(scores[i], dot(v, z));
      });
    }
    for (let t = 0; t < 12; t++) {
      const sums = centers.map((v) => v.map(() => 0));
      for (const row of x) {
        const h = sums[best(row, centers).id];
        row.forEach((v, j) => {
          h[j] += v;
        });
      }
      const next = sums.filter((row) => dot(row, row) > 1e-20).map(unit);
      if (!next.length) break;
      const done =
        next.length === centers.length &&
        centers.every((r, i) => r.every((v, j) => Math.abs(v - next[i][j]) < 1e-9));
      centers = next;
      if (done) break;
    }
    const n = centers.map(() => 0);
    x.forEach((v) => n[best(v, centers).id]++);
    return centers.filter((v, i) => n[i] >= 5);
  }
  function calibrate(x, w, first) {
    const bins = w.map(() => []),
      scores = x.map((h, i) => {
        const { id, top } = best(h, w);
        bins[id].push(i);
        return top / ((Math.sqrt(dot(h, h)) || 1) * 1024);
      });
    const base = quantile(scores, 0.05),
      cuts = [],
      examples = [];
    for (const rows of bins) {
      const n = rows.length;
      const low = n
        ? quantile(
            rows.map((i) => scores[i]),
            0.05,
          )
        : base;
      cuts.push(Math.max(1, Math.min(1024, even((1024 * (n * low + 10 * base)) / (n + 10)))));
      examples.push(rows.sort((a, b) => scores[b] - scores[a]).slice(0, 3));
    }
    return { vectors: w, cuts, counts: bins.map((b) => b.length), examples, first };
  }
  function rebuild(x) {
    const fixed = (vs) => vs.map((r) => r.map((v) => even(1024 * v)));
    const history = x.slice(0, 480),
      stream = x.slice(480);
    const first = fixed(directions(history, 24));
    const initial = calibrate(history, first, first.length);
    const novel = stream.filter((h) => !recognize(h, initial).ok);
    const prior = first.map(unit);
    const add = directions(novel, 40 - first.length).filter((h) => best(h, prior).top < 0.98);
    return { initial, book: calibrate(x, [...first, ...fixed(add)], first.length), rejected: novel.length };
  }
  function evidence(size, events) {
    const bins = Array.from({ length: size }, () => ({ good: 0, bad: 0 }));
    for (const [id, v] of events) bins[id][v === 1 ? "good" : "bad"]++;
    return bins.map(({ good, bad }) => {
      const n = good + bad,
        delta = good - bad;
      return {
        good,
        bad,
        margin: delta / (n + 2),
        state: 3 * Math.abs(delta) > n + 2 ? Math.sign(delta) : 0,
      };
    });
  }
  const key = (i) => "S" + String(i + 1).padStart(3, "0");
  function rules(evidence, match, gate) {
    const inputs = evidence.map((row, i) => key(i));
    const rules = evidence.flatMap(({ state }, i) =>
      state ? [{ id: "learn_" + key(i), head: "route", expr: key(i), then: state }] : [],
    );
    if (!rules.length) inputs.push("route");
    inputs.push("enabled");
    rules.push({ id: "gate", head: "action", expr: { all: ["route", "enabled"] } });
    return {
      format: "TLKB4",
      inputs,
      goal: "action",
      rules,
      observations: [
        { name: key(match.id), source: "encoder", value: Number(match.ok) },
        { name: "enabled", source: "interlock", value: gate },
      ],
    };
  }
  function lower(template, address, x, states, gate) {
    return template
      .replace(/^\.word (\d+) -?\d+$/m, ".word $1 " + gate)
      .replace(/^\.array 0 .+$/m, ".array 0 " + x.join(" "))
      .replace(
        new RegExp("^\\.array " + address + " .+$", "m"),
        ".array " + address + " " + states.join(" "),
      );
  }
  return { recognize, rebuild, evidence, key, rules, lower, dot };
})();
if (typeof module !== "undefined" && module.exports) module.exports = SymbolsLab;
