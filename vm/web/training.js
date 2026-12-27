function randomSource(seed) {
  let state = Number(seed) >>> 0;
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 4294967296;
  };
}
function toyData(rng, name) {
  const data = [];
  const jitter = () => (rng() + rng() + rng() - 1.5) * 0.105;
  for (let i = 0; i < 512; i++) {
    const label = i % 2,
      t = rng() * Math.PI;
    let a, b;
    if (name === "moons") {
      a = ((label ? 1 - Math.cos(t) : Math.cos(t)) - 0.5) * 0.54;
      b = ((label ? 0.5 - Math.sin(t) : Math.sin(t)) - 0.25) * 1.08;
    } else if (name === "ring") {
      const r = (label ? 0.74 : 0.33) + jitter();
      a = r * Math.cos(2 * t);
      b = r * Math.sin(2 * t);
    } else {
      a = (0.18 + rng() * 0.64) * (rng() < 0.5 ? 1 : -1);
      b = (0.18 + rng() * 0.64) * Math.sign(a) * (label ? 1 : -1);
    }
    data.push({ x: [a + jitter(), b + jitter()].map((v) => Math.round(8 + 8 * range(v, 1))), label });
  }
  return { train: data.slice(0, 384), valid: data.slice(384) };
}
function initToy(dims, rng, kind) {
  const layers = [];
  for (let i = 1; i < dims.length; i++) {
    const fan = dims[i - 1],
      n = dims[i],
      d = Math.max(1, Math.round(Math.sqrt(fan) * 0.72));
    const w = Float32Array.from({ length: n * fan }, () => (rng() * 2 - 1) * Math.sqrt(3 / fan));
    layers.push({
      w,
      bias: new Float32Array(n),
      fan,
      d,
      m: new Float32Array(w.length + n),
      v: new Float32Array(w.length + n),
      g: new Float32Array(w.length + n),
    });
  }
  return { layers, kind, step: 0, loss: [], acc: [], snap: null };
}
function projectToy(net, mix) {
  const integer = integerKind(net.kind),
    cap = net.kind === "t3a3" ? 1 : 16;
  let q = 16;
  const layers = net.layers.map((l) => {
    const d = integer ? l.d : 1;
    const w = Array.from(l.w, (v) => (integer ? range(qround(v * d), 1) : v));
    const bias = Array.from(l.bias, (b) => (integer ? qround(b * q * d) : b));
    const eff = Float32Array.from(w, (v, i) => l.w[i] * (1 - mix) + (mix * v) / d);
    const b = Float32Array.from(bias, (v, i) =>
      integer ? l.bias[i] * (1 - mix) + (mix * v) / (q * d) : v,
    );
    q = cap;
    return { d, w, bias, eff, b };
  });
  return { kind: net.kind, layers };
}
function updateToy(net, rows, lr, mix) {
  const projected = projectToy(net, mix),
    quant = integerKind(net.kind),
    cap = net.kind === "t3a3" ? 1 : 16;
  const cache = net.layers.map((l) => ({
    v: new Float32Array(l.bias.length),
    mask: new Float32Array(l.bias.length),
    delta: new Float32Array(l.bias.length),
  }));
  const x = new Float32Array(2);
  for (const l of net.layers) l.g.fill(0);
  for (const p of rows) {
    x[0] = p.x[0] / 16;
    x[1] = p.x[1] / 16;
    let v = x;
    for (let i = 0; i < net.layers.length; i++) {
      const l = projected.layers[i],
        c = cache[i],
        last = i === net.layers.length - 1;
      for (let a = 0; a < c.v.length; a++) {
        let z = l.b[a];
        for (let j = 0; j < v.length; j++) z = Math.fround(z + v[j] * l.eff[a * v.length + j]);
        c.mask[a] = Math.abs(z) <= 1 ? 1 : 0;
        let y = last ? z * 3 : range(z, 1);
        if (quant && !last) y = y * (1 - mix) + (mix * qround(y * cap)) / cap;
        c.v[a] = y;
      }
      v = c.v;
    }
    const prob = 1 / (1 + Math.exp(v[1] - v[0]));
    let delta = cache.at(-1).delta;
    delta[0] = 3 * (prob - (p.label === 0 ? 1 : 0));
    delta[1] = -delta[0];
    for (let i = net.layers.length - 1; i >= 0; i--) {
      const l = net.layers[i],
        v = i ? cache[i - 1].v : x,
        w = projected.layers[i].eff;
      const prev = i ? cache[i - 1].delta : null;
      if (i) prev.fill(0);
      for (let a = 0; a < delta.length; a++) {
        const d = delta[a];
        for (let j = 0; j < v.length; j++) {
          const k = a * v.length + j;
          l.g[k] += d * v[j];
          if (i) prev[j] += w[k] * d;
        }
        l.g[w.length + a] += d;
      }
      if (i) {
        for (let j = 0; j < v.length; j++) prev[j] *= cache[i - 1].mask[j];
        delta = prev;
      }
    }
  }
  net.step++;
  const alpha = (lr * Math.sqrt(1 - Math.pow(0.999, net.step))) / (1 - Math.pow(0.9, net.step));
  for (const l of net.layers) {
    for (let i = 0; i < l.g.length; i++) {
      const g = l.g[i] / rows.length;
      l.m[i] = 0.9 * l.m[i] + 0.1 * g;
      l.v[i] = 0.999 * l.v[i] + 0.001 * g * g;
      const upd = (alpha * l.m[i]) / (Math.sqrt(l.v[i]) + 1e-8);
      if (i < l.w.length) l.w[i] = quant ? range(l.w[i] - upd, 1.5 / l.d) : l.w[i] - upd;
      else l.bias[i - l.w.length] -= upd;
    }
  }
}
let toy = null,
  trainer = null;
function evaluateToy(net) {
  net.snap = projectToy(net, 1);
  let correct = 0,
    loss = 0;
  for (const p of toy.data.valid) {
    const { pred, logits } = infer(net.snap, p.x);
    correct += Number(pred === p.label);
    const margin = logits[1 - p.label] - logits[p.label];
    loss += Math.max(margin, 0) + Math.log1p(Math.exp(-Math.abs(margin)));
  }
  net.loss.push(loss / toy.data.valid.length);
  net.acc.push(correct / toy.data.valid.length);
}
function heatMap(net, canvas) {
  const ctx = canvas.getContext("2d"),
    cw = canvas.width / 17,
    ch = canvas.height / 17;
  for (let ix = 0; ix < 17; ix++)
    for (let iy = 0; iy < 17; iy++) {
      const z = infer(net.snap, [ix, iy]).logits;
      const a = 0.24 + 0.76 * Math.tanh(Math.abs(z[0] - z[1]) * 0.55);
      ctx.fillStyle = "#fff";
      ctx.fillRect(ix * cw, (16 - iy) * ch, cw + 1, ch + 1);
      ctx.fillStyle = z[0] >= z[1] ? "rgba(170,218,245," + a + ")" : "rgba(255,209,171," + a + ")";
      ctx.fillRect(ix * cw, (16 - iy) * ch, cw + 1, ch + 1);
    }
  for (const p of toy.data.valid) {
    ctx.beginPath();
    ctx.arc((p.x[0] + 0.5) * cw, (16.5 - p.x[1]) * ch, 4.8, 0, Math.PI * 2);
    ctx.fillStyle = p.label ? "#ca552e" : "#1f6eb0";
    ctx.fill();
    ctx.strokeStyle = "#ffffffed";
    ctx.lineWidth = 1.7;
    ctx.stroke();
  }
  const [x, y] = toy.point;
  ctx.strokeStyle = "#162d3a";
  ctx.lineWidth = 2.7;
  ctx.strokeRect(x * cw + 2, (16 - y) * ch + 2, cw - 4, ch - 4);
}
function showToy() {
  for (const key of ["t", "f"]) {
    const net = toy[key];
    heatMap(net, $(key + "Map"));
    $(key + "Acc").textContent = pct(net.acc.at(-1), 1);
    $(key + "Info").innerHTML =
      "<span>损失 " +
      net.loss.at(-1).toFixed(4) +
      "</span><span>点 (" +
      toy.point.join(", ") +
      ") → 类别 " +
      infer(net.snap, toy.point).pred +
      "</span>";
  }
  $("epoch").textContent = "第 " + toy.epoch + " / 200 轮";
  plot("lossPlot", toy.t.loss, toy.f.loss, false);
  $("onceTrain").disabled = trainer !== null || toy.epoch === 200;
  $("startTrain").disabled = toy.epoch === 200;
}
function stopTraining() {
  if (trainer != null) clearTimeout(trainer);
  trainer = null;
  $("startTrain").innerHTML = icon("play") + (toy && toy.epoch ? "继续训练" : "开始训练");
  $("onceTrain").disabled = toy?.epoch === 200;
}
function resetToy() {
  stopTraining();
  const seed = Math.max(1, Math.min(999999, Math.trunc(Number($("seed").value)) || 17));
  $("seed").value = seed;
  const dims = [2, ...$("hiddenSize").value.split(" × ").map(Number), 2];
  const data = toyData(randomSource(seed + 412), $("dataset").value);
  toy = {
    epoch: 0,
    data,
    t: initToy(dims, randomSource(seed), $("quant").value),
    f: initToy(dims, randomSource(seed), "fp32"),
    rng: randomSource(seed + 255),
    point: [8, 8],
  };
  evaluateToy(toy.t);
  evaluateToy(toy.f);
  showToy();
  $("startTrain").innerHTML = icon("play") + "开始训练";
}
function trainEpoch() {
  if (toy.epoch >= 200) return;
  const rows = toy.data.train;
  for (let i = rows.length - 1; i > 0; i--) {
    const j = Math.floor(toy.rng() * (i + 1));
    [rows[i], rows[j]] = [rows[j], rows[i]];
  }
  toy.epoch++;
  const rate =
    Number($("rate").value) * (0.1 + 0.9 * 0.5 * (1 + Math.cos((Math.PI * (toy.epoch - 1)) / 200)));
  for (let i = 0; i < rows.length; i += 64) {
    const batch = rows.slice(i, i + 64);
    updateToy(toy.t, batch, rate, Math.min(toy.epoch / 45, 1));
    updateToy(toy.f, batch, rate, 1);
  }
  evaluateToy(toy.t);
  evaluateToy(toy.f);
}
$("restartTrain").onclick = resetToy;
for (const node of all("#config select,#config input")) node.onchange = resetToy;
$("onceTrain").onclick = () => {
  trainEpoch();
  showToy();
};
$("startTrain").onclick = () => {
  if (trainer != null) {
    stopTraining();
    return;
  }
  $("startTrain").innerHTML = icon("pause") + "暂停训练";
  function tick() {
    trainEpoch();
    showToy();
    if (toy.epoch >= 200) {
      stopTraining();
      $("startTrain").textContent = "训练完成";
      return;
    }
    trainer = setTimeout(tick, 40);
  }
  trainer = setTimeout(tick, 1);
  $("onceTrain").disabled = true;
};
for (const canvas of [$("tMap"), $("fMap")])
  canvas.onclick = (e) => {
    const r = canvas.getBoundingClientRect();
    toy.point = [
      Math.floor((17 * (e.clientX - r.left)) / r.width),
      16 - Math.floor((17 * (e.clientY - r.top)) / r.height),
    ].map((x) => Math.max(0, Math.min(16, x)));
    showToy();
  };
$("trainVm").onclick = () => {
  stopTraining();
  transfer(
    toy.t.snap,
    toy.point,
    "训练场 · 第 " + toy.epoch + " 轮",
    "输入 (" + toy.point.join(", ") + ")",
  );
};
