const modelNames = {
  fp32: "FP32 浮点",
  int8: "INT8 权重",
  b1: "二值权重",
  tw: "三值权重",
  t3: "三值整数",
  t3a3: "三值激活",
};
const digitBytes = Uint8Array.from(atob(DATA.test), (c) => c.charCodeAt(0));
const examples = Array.from({ length: 10 }, () => []);
for (let i = 0; i < 1797; i++) examples[digitBytes[65 * i + 64]].push(i);
let pixels = [],
  trueLabel = null,
  sample = 0,
  brush = 1,
  activeModel = "t3";
const qround = (x) => Math.sign(x) * Math.floor(Math.abs(x) + 0.5);
const range = (x, cap) => Math.min(cap, Math.max(-cap, x));
const integerKind = (k) => ["t3", "t3a3"].includes(k);
function infer(model, input) {
  const integer = integerKind(model.kind),
    cap = model.kind === "t3a3" ? 1 : 16;
  const layers = [];
  let v = integer ? input : input.map((x) => x / 16),
    q = 16;
  for (const [i, l] of model.layers.entries()) {
    const last = i + 1 === model.layers.length;
    const z = l.bias.map((bias, k) => {
      let sum = 0;
      for (let j = 0; j < v.length; j++) sum += v[j] * l.w[k * v.length + j];
      if (!integer) {
        const y = sum / l.d + bias;
        return last ? y * 3 : range(y, 1);
      }
      const raw = sum + bias;
      return last ? (raw * 3) / (q * l.d) : range(qround((raw * cap) / (q * l.d)), cap);
    });
    layers.push(z);
    q = cap;
    v = z;
  }
  return { layers, pred: v.indexOf(Math.max(...v)), logits: v };
}
function lower(model, input) {
  const cap = model.kind === "t3a3" ? 1 : 16;
  let write = input.length,
    base = 0,
    q = 16;
  const asm = [".array 0 " + input.join(" ")],
    code = [];
  for (const [i, l] of model.layers.entries()) {
    const n = l.bias.length,
      fan = l.w.length / n,
      w = write,
      bias = w + l.w.length,
      dest = bias + n;
    write = dest + n;
    asm.push("; 第 " + (i + 1) + " 层");
    code.push("; 第 " + (i + 1) + " 层 · M[" + dest + "…" + (write - 1) + "]");
    for (let j = 0; j < n; j++) {
      asm.push(".array " + (w + j * fan) + " " + l.w.slice(j * fan, (j + 1) * fan).join(" "));
      code.push(
        "TDOT " + base + ", " + (w + j * fan) + ", " + fan,
        "BIAS " + (bias + j),
        i === model.layers.length - 1 ? "ACC R0" : "ACT R0, " + cap + ", " + q * l.d + ", " + cap,
        "ST R0, " + (dest + j),
      );
    }
    asm.push(".array " + bias + " " + l.bias.join(" "));
    base = dest;
    q = cap;
  }
  code.push("ARGMAX R1, " + base + ", " + model.layers.at(-1).bias.length, "OUT R1", "HALT");
  return [".width 9", ".ram " + write, ".overflow trap", ...asm, ...code].join("\n");
}
function transfer(model, input, title, meta) {
  const text = lower(model, input),
    pred = infer(model, input).pred;
  try {
    const vm = new Trit.Machine(Trit.assemble(text)).run();
    if (Number(vm.out[0]) !== pred) throw new Error("导出结果不一致");
    openCPU(text, title, meta + " · 参考预测 " + pred);
  } catch (e) {
    toast(e.message);
  }
}
$("toVM").onclick = () =>
  transfer(
    DATA.models[activeModel],
    pixels,
    "识别 · " + modelNames[activeModel],
    trueLabel == null ? "手写输入" : "样本 " + sample + " · 标签 " + trueLabel,
  );
$("modelName").innerHTML = Object.entries(modelNames)
  .map(([k, v]) => '<option value="' + k + '">' + v + "</option>")
  .join("");
$("modelName").value = activeModel;
$("modelName").onchange = (e) => {
  activeModel = e.target.value;
  drawDigit();
};
$("digitSamples").innerHTML = examples
  .map((_, i) => '<button data-number="' + i + '">' + i + "</button>")
  .join("");
$("digitSamples").onclick = (e) => {
  const n = e.target.dataset.number;
  if (n === undefined) return;
  const group = examples[n],
    next = (group.indexOf(sample) + 1) % group.length;
  loadDigit(group[next]);
};
function loadDigit(i) {
  if (!Number.isInteger(i) || i < 0 || i >= 1797) return;
  sample = i;
  trueLabel = digitBytes[65 * i + 64];
  pixels = Array.from(digitBytes.slice(65 * i, 65 * i + 64));
  $("sampleIndex").value = i;
  drawDigit();
}
$("indexForm").onsubmit = (e) => {
  e.preventDefault();
  loadDigit(Number($("sampleIndex").value));
};
$("randomDigit").onclick = () => loadDigit((sample + 1 + Math.floor(Math.random() * 1796)) % 1797);
$("mistake").onclick = () => {
  for (let i = 1; i <= 1797; i++) {
    const j = (sample + i) % 1797;
    const input = Array.from(digitBytes.slice(65 * j, 65 * j + 64));
    if (infer(DATA.models[activeModel], input).pred !== digitBytes[65 * j + 64]) {
      loadDigit(j);
      return;
    }
  }
  toast("当前模型没有错例");
};
$("clearDigit").onclick = () => {
  pixels.fill(0);
  trueLabel = null;
  chooseBrush(1);
  drawDigit();
};
function chooseBrush(n) {
  brush = n;
  $("pencil").classList.toggle("active", n === 1);
  $("eraser").classList.toggle("active", n === -1);
}
$("pencil").onclick = () => chooseBrush(1);
$("eraser").onclick = () => chooseBrush(-1);
let stroke = null;
function paint(e) {
  const rect = $("pixel").getBoundingClientRect(),
    x = ((e.clientX - rect.left) / rect.width) * 8 - 0.5,
    y = ((e.clientY - rect.top) / rect.height) * 8 - 0.5;
  const [sx, sy] = stroke || [x, y],
    n = Math.max(1, Math.ceil(Math.hypot(x - sx, y - sy) * 4));
  for (let a = 1; a <= n; a++) {
    const u = sx + ((x - sx) * a) / n,
      v = sy + ((y - sy) * a) / n;
    for (let t = 0; t < 64; t++) {
      const dist = Math.hypot((t % 8) - u, Math.floor(t / 8) - v);
      const val = Math.min(16, Math.max(0, Math.round((1.15 - dist) * 19)));
      pixels[t] = brush === 1 ? Math.max(pixels[t], val) : Math.min(pixels[t], 16 - val);
    }
  }
  stroke = [x, y];
  trueLabel = null;
  drawDigit();
}
$("pixel").onpointerdown = (e) => {
  e.target.setPointerCapture(e.pointerId);
  stroke = null;
  paint(e);
};
$("pixel").onpointermove = (e) => {
  if (stroke) paint(e);
};
$("pixel").onlostpointercapture =
  $("pixel").onpointerup =
  $("pixel").onpointercancel =
    () => (stroke = null);
function heat(name, row, n, layer = -1) {
  const cells = row
    .map((v, j) => {
      const f = Math.abs(v / n),
        rgb = v > 0 ? [9, 152, 127] : [225, 103, 63];
      const mix = rgb.map((v, i) => Math.round(v * f + [236, 241, 245][i] * (1 - f)));
      const title = "单元 " + j + " · " + Number(v.toFixed(4)),
        attrs = 'title="' + title + '" style="background:rgb(' + mix.join(",") + ')"';
      return layer < 0
        ? "<b " + attrs + "></b>"
        : "<button " +
            attrs +
            ' aria-label="' +
            title +
            '" data-unit="' +
            layer +
            "," +
            j +
            '"></button>';
    })
    .join("");
  return (
    '<div class="layer-title"><h3>' +
    name +
    "</h3><small>" +
    row.length +
    ' 个值</small></div><div class="heat">' +
    cells +
    "</div>"
  );
}
function drawDigit() {
  const canvas = $("pixel"),
    ctx = canvas.getContext("2d");
  ctx.fillStyle = "#2a4250";
  ctx.fillRect(0, 0, 384, 384);
  for (let t = 0; t < 64; t++) {
    const a = pixels[t] / 16;
    ctx.fillStyle = "rgb(" + [17 + 225 * a, 38 + 215 * a, 51 + 201 * a].join(",") + ")";
    ctx.fillRect((t % 8) * 48, Math.floor(t / 8) * 48, 47, 47);
  }
  $("digitMeta").textContent = trueLabel === null ? "自绘" : "样本 " + sample;
  const allVotes = Object.fromEntries(Object.entries(DATA.models).map(([k, m]) => [k, infer(m, pixels)]));
  const { layers, logits, pred } = allVotes[activeModel],
    int = integerKind(activeModel);
  const cap = activeModel === "t3" ? 16 : 1;
  $("layers").innerHTML =
    heat("输入 · 灰度", pixels, 16) +
    heat("隐藏层 01", layers[0], cap, 0) +
    heat("隐藏层 02", layers[1], cap, 1) +
    '<div class="scale">−' +
    cap +
    "<i></i>+" +
    cap +
    '</div><p class="muted small">' +
    (int
      ? (cap === 1 ? "两层隐藏激活均限制为 −1、0、+1。" : "三值权重配合 −16～16 的整数激活。") +
        "点击隐藏单元或分类条，可查看计算并跳转到对应指令。"
      : "当前模型含浮点激活。点击隐藏单元或分类条查看计算。切换到整数激活模型可逐条执行。") +
    "</p>";
  $("modelTag").textContent = modelNames[activeModel];
  $("toVM").disabled = !int;
  const max = Math.max(...logits),
    exp = logits.map((v) => Math.exp(v - max)),
    total = exp.reduce((a, b) => a + b, 0);
  const blank = pixels.every((x) => x === 0);
  const label = blank
    ? "请写一个数字"
    : trueLabel === null
      ? "自绘图像"
      : trueLabel === pred
        ? "预测正确"
        : "预测错误";
  $("prediction").innerHTML =
    '<div class="result"><span class="pred-no">' +
    (blank ? "–" : pred) +
    "</span><div><h2>" +
    label +
    "</h2><small>" +
    (trueLabel === null ? "无真实标签" : "真实标签 " + trueLabel) +
    "</small></div></div><div>" +
    exp
      .map(
        (v, i) =>
          '<button data-unit="2,' +
          i +
          '" class="scoreline ' +
          (i === pred && !blank ? "win" : "") +
          '"><span>' +
          i +
          '</span><span class="track"><b style="width:' +
          (blank ? 0 : (v / total) * 100) +
          '%"></b></span><strong>' +
          (blank ? "—" : pct(v / total, 1)) +
          "</strong></button>",
      )
      .join("") +
    '<p class="small muted" style="margin-top:12px">Softmax 相对分数，未经概率校准。</p></div>';
  $("votes").innerHTML = Object.entries(modelNames)
    .map(
      ([k, name]) =>
        '<button class="' +
        (activeModel === k ? "active" : "") +
        '" data-model="' +
        k +
        '">' +
        name +
        "<b>" +
        (blank ? "–" : allVotes[k].pred) +
        "</b></button>",
    )
    .join("");
}
$("votes").onclick = (e) => {
  const b = e.target.closest("[data-model]");
  if (b) {
    activeModel = b.dataset.model;
    $("modelName").value = activeModel;
    drawDigit();
  }
};
function unitDetail(layer, index) {
  const m = DATA.models[activeModel],
    l = m.layers[layer],
    integer = integerKind(m.kind);
  const res = infer(m, pixels),
    cap = m.kind === "t3a3" ? 1 : 16;
  const prev = layer ? res.layers[layer - 1] : pixels.map((x) => (integer ? x : x / 16));
  const bias = l.bias[index],
    fmt = (x) => Number(x.toFixed(5)).toString();
  const rows = prev.map((x, i) => {
    const w = l.w[prev.length * index + i] / (integer ? 1 : l.d);
    return { i, x, w, v: x * w };
  });
  const sum = rows.reduce((v, item) => v + item.v, 0),
    raw = sum + bias;
  const divisor = (layer ? cap : 16) * l.d;
  const out = res.layers[layer][index];
  const cal =
    layer === 2
      ? integer
        ? "原始分数 × 3 / " + divisor
        : "加偏置后 × 3"
      : integer
        ? "乘 " + cap + " / " + divisor + "，最近舍入并截到 ±" + cap
        : "截到 ±1";
  const body =
    '<div class="inspect-math">点积 ' +
    fmt(sum) +
    "　偏置 " +
    signed(Number(fmt(bias))) +
    "　合计 <b>" +
    fmt(raw) +
    "</b><br>" +
    cal +
    " → <b>" +
    fmt(out) +
    "</b></div>" +
    "<p>各项按贡献绝对值排序。" +
    (layer === 2 ? "此处是 Softmax 之前的分数。" : "") +
    "</p>" +
    '<div class="contrib"><table><thead><tr><th>输入编号</th><th>输入值</th><th>权重</th><th>乘积</th></tr></thead><tbody>' +
    rows
      .sort((a, b) => Math.abs(b.v) - Math.abs(a.v))
      .map(
        (r) =>
          "<tr><td>" +
          r.i +
          "</td><td>" +
          fmt(r.x) +
          "</td><td>" +
          fmt(r.w) +
          '</td><td style="color:' +
          (r.v > 0 ? "#007961" : r.v < 0 ? "#b9482c" : "#647b86") +
          '">' +
          fmt(r.v) +
          "</td></tr>",
      )
      .join("") +
    "</tbody></table></div>" +
    (integer ? '<button class="primary" id="jumpUnit">定位到 TDOT 指令</button>' : "");
  modal((layer === 2 ? "输出层" : "隐藏层 0" + (layer + 1)) + " · 单元 " + index, body);
  if (integer)
    $("jumpUnit").onclick = () => {
      closeModal();
      transfer(m, pixels, "识别 · " + modelNames[m.kind], "单元 " + index);
      const target = ([0, 64, 96][layer] + index) * 4;
      for (let i = 0; i < target; i++) if (!action()) break;
      reason = "单元定位";
      moveMemory(cpu.p.code[cpu.pc].a[1]);
      renderCPU();
    };
}
$("layers").onclick = $("prediction").onclick = (e) => {
  const b = e.target.closest("[data-unit]");
  if (b) unitDetail(...b.dataset.unit.split(",").map(Number));
};
