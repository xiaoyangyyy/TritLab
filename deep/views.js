"use strict";
const D = JSON.parse(document.getElementById("data").textContent);
const el = (id) => document.getElementById(id);
const set = (id, html) => {
  el(id).innerHTML = html;
};
const round = (a, n = 2) => Number((Number(a) + 1e-12).toFixed(n)).toFixed(n);
const percent = (a, n = 2) => round(100 * a, n) + "%";
const sign = (n, k = 2) => (n > 0 ? "+" : "") + round(n, k);
const bytes = (n) => n.toLocaleString("en-US");
const lines = (a) => a.map(([l, r]) => `<div class="result-line"><span>${l}</span><b>${r}</b></div>`).join("");
const esc = (s) =>
  String(s).replace(
    /[&<>"']/g,
    (x) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[x],
  );
const categories = ["短袖上衣", "长裤", "套头衫", "连衣裙", "外套", "凉鞋", "衬衫", "运动鞋", "包", "短靴"];
const topics = ["案例推理", "遗传算法", "神经网络", "概率方法", "强化学习", "规则学习", "理论"];
const names = {
  FP32: "FP32",
  FP16: "FP16",
  T3: "三值 T3",
  W8: "8 位 W8",
  W4: "4 位 W4",
  B1: "二值 B1",
  PTQ: "直接转三值",
  Cal: "转换后校准",
  T3A8: "T3 + A8",
  "T3-expanded": "T3 展开",
};
const heads = {
  MLP: "MLP",
  attention: "Transformer",
  cnn: "1D CNN",
  gnn: "GNN",
  rules: "三值规则",
  boolean: "布尔＋有效位",
};
const tri = ["假", "未知", "真"];
const state = {
  task: "gpt",
  cap: false,
  mode: "T3",
  prompt: "The king",
  pic: 0,
  cover: 0,
  paper: 0,
  mix: 4,
  encoder: "fp32",
  space: "latent",
  combo: [1, 1, -1],
};
const classOf = (m) => (m === state.mode ? "chosen" : m === "FP32" ? "base" : "");
const key = () =>
  state.task === "gpt"
    ? state.cap
      ? "cap"
      : "gpt-96-2400"
    : state.task === "cnn"
      ? "cnn-16-2200"
      : "gcn-32-20";
const cur = () => D.groups[key()].rows;
const prefs = () => ["FP32", "FP16", "W8", "W4", "T3", "B1", "PTQ", "Cal"].filter((k) => cur()[k]);
const table = (titles, body) =>
  `<table class="stat-table"><thead><tr>${titles.map((t) => '<th scope="col">' + t + "</th>").join("")}</tr></thead><tbody>${body}</tbody></table>`;
const row = (list, cls = "") => `<tr class="${cls}">${list.map((s) => "<td>" + s + "</td>").join("")}</tr>`;
const buttons = (id, values, active, cl = "switch") =>
  `<div class="${cl}" id="${id}">${Object.entries(values)
    .map(
      ([k, v]) => `<button type="button" data-val="${k}" aria-pressed="${k === String(active)}">${v}</button>`,
    )
    .join("")}</div>`;
const metric = (m, val, note, extra = "") =>
  `<div class="metric ${extra}"><span>${m}</span><b>${val}</b><small>${note}</small></div>`;
function bindSwitch(id, fn) {
  el(id).onclick = (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    fn(b.dataset.val);
  };
}
function compare() {
  const text = state.task === "gpt",
    cap = key() === "cap",
    vision = state.task === "cnn";
  const rows = cur(),
    m = state.mode,
    base = rows.FP32,
    sel = rows[m],
    unit = text ? "ppl" : "acc",
    label = text ? "字符困惑度 ↓" : "准确率 ↑";
  const switcher = text
    ? buttons("size-switch", { fixed: "同宽度", cap: "同文件上限" }, cap ? "cap" : "fixed")
    : `<span class="pill">${base.acc.n} 组配对</span>`;
  const caption = text
    ? cap
      ? "每份模型文件不超过 133,000 字节。各格式取最大可用宽度，计算量不同。"
      : "三层、四头、宽 96 的因果 Transformer。测试 111,488 个字符位置，困惑度越低越好。"
    : vision
      ? "四层卷积网络，输入为 28 × 28 灰度图。测试集共 10,000 张，分为 10 类。"
      : "两层 GCN 对 2,708 篇论文进行主题分类。每类 20 个训练标签，每轮测试 1,000 个节点。";
  const score = (r) => (text ? round(r.ppl.mean) : percent(r.acc.mean));
  const delta = sel["delta_" + unit],
    k = text ? 1 : 100;
  const signed = (v) => sign(v * k, text ? 3 : 2);
  const change = delta.mean < 0 ? "低" : "高";
  const changeText =
    delta.mean === 0
      ? "相同"
      : change + round(Math.abs(delta.mean) * k, text ? 3 : 2) + (text ? "" : " 个百分点");
  const size = cap
    ? `宽 ${sel.width}，文件 ${bytes(sel.bytes)} 字节`
    : `模型文件为 FP32 的 ${percent(sel.bytes / base.bytes, 1)}`;
  const title = text ? "预测下一个字符" : vision ? "识别服饰类别" : "根据引用判断论文主题";
  const displayMax = Math.max(...Object.values(rows).map((x) => x.bytes));
  const trs = prefs()
    .map((s) => {
      const t = rows[s],
        val = text ? percent(t.acc.mean) : round(t.nll.mean, 3);
      return `<tr class="${classOf(s)}"><td>${names[s]}</td>${cap ? "<td>" + t.width + "</td>" : ""}<td>${score(t)}</td><td>${val}</td><td class="measure"><i style="width:${(t.bytes / displayMax) * 87}%"></i><span>${bytes(t.bytes)}</span></td></tr>`;
    })
    .join("");
  return `<section class="panel"><div class="head"><h2>${title}</h2>${switcher}</div>
 <p class="caption">${caption}</p><div class="cards">
 ${metric("FP32 · " + label, score(base), (cap ? "宽 " + base.width + " · " : "") + bytes(base.bytes) + " 字节")}
 ${metric(names[m] + " · " + label, score(sel), (cap ? "宽 " + sel.width + " · " : "") + bytes(sel.bytes) + " 字节", "t")}</div>
 ${table(["格式", ...(cap ? ["宽度"] : []), text ? "困惑度 ↓" : "准确率 ↑", text ? "命中率 ↑" : "交叉熵 ↓", "文件 / 字节"], trs)}
 <div class="callout"><b>${names[m]}</b> 的${text ? "困惑度" : "准确率"}比 FP32 ${changeText}。${size}。</div>
 <p class="foot">${sel.acc.n} 组配对 · 差值约 95% 区间 [${signed(delta.lo)}, ${signed(delta.hi)}]${text ? "" : " 个百分点"}。${text ? "命中率指最高概率字符猜对的比例。" : "交叉熵越低越好。"}</p>
 </section>`;
}
function selector() {
  return `<label>对照格式 <select id="format" aria-label="对照格式">${prefs()
    .filter((k) => k !== "FP32")
    .map((k) => `<option value="${k}" ${k === state.mode ? "selected" : ""}>${names[k]}</option>`)
    .join("")}</select></label>`;
}
const cache = new Map();
function model(m) {
  const k = key() === "cap" && m === "T3" ? "gpt-96-2400" : key(),
    full = k + "/" + m;
  if (!cache.has(full)) cache.set(full, DeepNet.read64(D.models64[k][m]));
  return cache.get(full);
}
function nameChar(c) {
  return c === " " ? "空格" : c === "\n" ? "换行" : c;
}
function top(data, labels, n = 4) {
  const ids = Array.from(data.keys())
    .sort((a, b) => data[b] - data[a])
    .slice(0, n);
  return ids
    .map(
      (i) =>
        `<div class="rating"><b>${esc(labels[i])}</b><span>${percent(data[i], 1)}</span></div><div class="rail"><div style="width:${data[i] * 100}%"></div></div>`,
    )
    .join("");
}
function predictions(a, b, labels, n = 4) {
  set(
    "pred",
    `<div class="prediction"><h3>FP32</h3>${top(a, labels, n)}</div><div class="prediction alt"><h3>${names[state.mode]}</h3>${top(b, labels, n)}</div>`,
  );
}
function lab(task) {
  let body = "";
  if (task === "gpt")
    body = `<label class="small" for="prompt">英文上下文 · 最多 64 个字符</label>
 <textarea id="prompt" spellcheck="false" maxlength="64" autocomplete="off" lang="en">${esc(state.prompt)}</textarea>
 <div class="prompt-controls"><button id="change">换个例子</button><small id="size"></small><button class="primary" id="append">补一个字符</button></div>
 <div id="validation" class="warning" hidden></div>`;
  if (task === "cnn")
    body = `<div class="target"><canvas aria-label="输入的服饰灰度图" id="mainimg" width="28" height="28"></canvas><div><p id="imageindex"></p><b id="name"></b><p>测试图真实类别</p></div></div>
 <div class="between"><span class="small">选择图片 · 每类 6 张</span><button id="more" class="small">下一组</button></div>
 <div id="samples" class="samples"></div>
 <label class="range-label" for="cover">从底部遮住 <output id="nrows"></output></label>
 <input id="cover" type="range" min="0" max="28" step="1" value="${state.cover}">`;
  if (task === "gcn")
    body = `<div class="example"><div class="between"><b id="graph-id"></b><button id="another" class="small">下一篇</button></div><p id="paperinfo"></p></div>
 <label class="range-label" for="mix">两层的图传播系数 <output id="coef"></output></label>
 <input id="mix" type="range" min="0" max="4" step="1" value="${state.mix}">
 <div class="between small"><span>只看自己</span><span>完整图传播</span></div>
 <div class="hint" id="graph-rate"></div>`;
  const note =
    task === "gpt"
      ? "65 字符词表，输入只在本地计算。“补一个字符”选取当前对照模型概率最高的字符。"
      : task === "cnn"
        ? "遮挡区域置为黑色。两侧均用改动后的像素实时计算，左表始终为原测试集成绩。"
        : "使用本地保存的 5 档传播结果。两层都把归一化图与单位矩阵按系数混合，整个过程保持权重不变。";
  return `<section class="panel lab"><div class="head"><h2>${task === "gpt" ? "试一段英文" : task === "cnn" ? "遮住图片再识别" : "调整邻居的影响"}</h2><span class="pill green">${task === "gcn" ? "离线回放" : "本地试算"}</span></div>
 <div class="selectrow">${selector()}<span>种子 101</span></div>
 ${body}<div class="predictions" id="pred" aria-live="polite"></div>
 <p class="foot">${note}</p></section>`;
}
function doText() {
  const input = el("prompt");
  input.value = state.prompt;
  let next = "";
  const examples = ["The king", "To be", "Where is my", "I have a", "The night is"];
  let example = 0;
  function calc() {
    const txt = (state.prompt = input.value);
    const ids = Array.from(txt).map((c) => D.vocab.indexOf(c));
    el("size").textContent = ids.length + " / 64";
    const msg =
      ids.length === 0
        ? "请先输入英文。"
        : ids.includes(-1)
          ? "有字符不在训练词表中。请试试英文字母、空格或常用标点。"
          : "";
    el("validation").hidden = !msg;
    el("validation").textContent = msg;
    el("append").disabled = !!msg || ids.length >= 64;
    if (msg) {
      set("pred", "");
      return;
    }
    const evaluate = (m) => DeepNet.softmax(DeepNet.gpt(model(m), ids));
    const a = evaluate("FP32"),
      b = evaluate(state.mode);
    next = D.vocab[b.indexOf(Math.max(...b))];
    predictions(a, b, Array.from(D.vocab).map(nameChar), 5);
  }
  input.addEventListener("input", calc);
  el("append").onclick = () => {
    input.value += next;
    calc();
  };
  el("change").onclick = () => {
    input.value = examples[++example % examples.length];
    calc();
  };
  calc();
}
function draw(c, x) {
  const ctx = c.getContext("2d");
  const img = ctx.createImageData(28, 28);
  x.forEach((v, i) => img.data.set([v, v, v, 255], i * 4));
  ctx.putImageData(img, 0, 0);
}
function doCNN() {
  const refresh = () => {
    const p = D.photos[state.pic],
      x = DeepNet.bytes(p.pixels);
    x.fill(0, 28 * (28 - state.cover));
    draw(el("mainimg"), x);
    el("name").textContent = categories[p.label];
    el("imageindex").textContent = "测试图 #" + p.index;
    el("nrows").textContent = state.cover + " / 28 行";
    const evalC = (m) => DeepNet.softmax(DeepNet.cnn(model(m), x));
    predictions(evalC("FP32"), evalC(state.mode), categories, 3);
    el("samples")
      .querySelectorAll("button")
      .forEach((b) => b.setAttribute("aria-pressed", Number(b.dataset.i) === state.pic));
  };
  function thumbs() {
    const start = state.pic - (state.pic % 10);
    set(
      "samples",
      D.photos
        .slice(start, start + 10)
        .map(
          (p, i) =>
            `<button aria-label="${categories[p.label]} 第 ${1 + start / 10} 组" data-i="${start + i}"><canvas width="28" height="28"></canvas></button>`,
        )
        .join(""),
    );
    el("samples")
      .querySelectorAll("button")
      .forEach((b) => {
        const k = Number(b.dataset.i);
        draw(b.firstChild, DeepNet.bytes(D.photos[k].pixels));
        b.onclick = () => {
          state.pic = k;
          refresh();
        };
      });
  }
  el("cover").oninput = (e) => {
    state.cover = Number(e.target.value);
    refresh();
  };
  el("more").onclick = () => {
    state.pic = (state.pic + 10) % 60;
    thumbs();
    refresh();
  };
  thumbs();
  refresh();
}
function doGraph() {
  function refresh() {
    const i = state.mix,
      g = D.graph,
      r = g.rates,
      p = g.examples[state.paper],
      m = state.mode;
    el("graph-id").textContent = "测试样本 " + (state.paper + 1) + " / 50";
    el("paperinfo").textContent = "真实主题为" + topics[p.label] + "，共 " + p.degree + " 个相邻节点。";
    el("coef").textContent = g.mix[i].toFixed(2);
    set(
      "graph-rate",
      `<b>20 组平均准确率</b><br>FP32 &nbsp; ${percent(r.FP32[i])}　${names[m]} &nbsp; ${percent(r[m][i])}`,
    );
    predictions(p.FP32[i], p[m][i], topics);
  }
  el("mix").oninput = (e) => {
    state.mix = +e.target.value;
    refresh();
  };
  el("another").onclick = () => {
    state.paper = (state.paper + 1) % D.graph.examples.length;
    refresh();
  };
  refresh();
}
function costs() {
  if (state.task === "gpt") {
    const r = D["speed-native"].results;
    const t = table(
      ["计算方式", "权重缓冲 / 字节", "微秒 / 字符 ↓"],
      ["FP32", "FP16", "W8", "W4", "T3", "T3A8", "B1"]
        .map((k) =>
          row([names[k], bytes(r[k].resident_weights), round(r[k].median_us, 2)], k === "T3" ? "chosen" : ""),
        )
        .join(""),
    );
    const a = cur();
    const p =
      key() === "cap"
        ? `在本次设置中，三值与 4 位的困惑度差为 ${sign(-a.W4.vs_t3_ppl.mean, 3)}，配对区间为 [${sign(-a.W4.vs_t3_ppl.hi, 3)}, ${sign(-a.W4.vs_t3_ppl.lo, 3)}]。这组数据无法区分两者的稳定优劣。`
        : `直接压缩的困惑度为 ${round(a.PTQ.ppl.mean)}，从训练开始就用三值权重为 ${round(a.T3.ppl.mean)}。这两种模型文件一样大。`;
    return `<section class="panel"><h2>紧凑权重解码有多快？</h2><p class="caption">固定宽度 96 · Ryzen 7 5800H · 单线程 AVX2</p>${t}
   <p class="foot">每轮连续计算 8 个 64 字符片段，复用段内 KV 缓存。31 轮的中位数，不含加载。三值文件每字节 5 个代码，运行时每字节 4 个。缓存另占 147,456 字节。</p></section>
   <section class="panel"><h2>省下的字节可以怎么用？</h2><p class="caption">字符预测 · 每份模型最多 133,000 字节</p>
   ${table(
     ["权重", "宽度", "困惑度 ↓", "文件 / 字节"],
     ["FP32", "FP16", "W8", "W4", "T3", "B1"]
       .map((k) => {
         const z = D.groups.cap.rows[k];
         return row([names[k], z.width, round(z.ppl.mean), bytes(z.bytes)], k === "T3" ? "chosen" : "");
       })
       .join(""),
   )}
   <p class="note">${p}</p></section>`;
  }
  let left = "";
  if (state.task === "cnn") {
    left = `<section class="panel"><h2>训练方式改变多少准确率？</h2><p class="caption">下面三种方法使用相同的权重文件格式。</p>
      ${lines([
        ["直接把 FP32 转为三值", percent(cur().PTQ.acc.mean)],
        ["再用训练图片校准", percent(cur().Cal.acc.mean)],
        ["从训练开始就用三值权重", percent(cur().T3.acc.mean)],
      ])}
      <p class="note">校准只更新四个批归一化层的均值和方差。使用 1,024 张训练图，无需类别标签，所有权重代码都保持不变。</p></section>`;
  } else {
    left = `<section class="panel"><h2>训练标签少时，哪种权重更有效？</h2>
   ${table(["每类标签", "FP32", "W8", "三值 T3", "二值 B1"], [2, 5, 10, 20].map((n) => row([n, ...["FP32", "W8", "T3", "B1"].map((m) => percent(D.groups["gcn-32-" + n].rows[m].acc.mean))])).join(""))}
   <p class="foot">共 7 类。各档共享 500 个验证节点和 1,000 个测试节点。所有模型训练时都能看到全图关系和词特征。</p></section>`;
  }
  const r = D["speed-torch"].tasks[state.task === "cnn" ? "cnn-1" : "gcn"].results;
  return (
    left +
    `<section class="panel"><h2>普通 CPU 推理</h2><p class="caption">PyTorch 单线程 · ${state.task === "cnn" ? "1 张图像" : "整张引文图"} · 31 轮</p>
 ${table(["载入格式", "中位数 / 微秒", "P10 到 P90"], ["FP32", "W8", "T3", "B1"].map((k) => row([names[k], round(r[k].median_us, 1), round(r[k].p10_us, 1) + " – " + round(r[k].p90_us, 1)], k === "T3" ? "chosen" : "")).join(""))}
 <p class="foot">均在加载时展开为 FP32 权重，再用相同算子计算。运行时间的小差异包含系统噪声。没有调用低比特专用算子。</p></section>`
  );
}
function logic() {
  const d = D.reason[state.encoder + "-" + state.space],
    r = D.reason["fp32-all27"],
    latent = D.reason["fp32-latent"];
  const compareTable = table(
    ["推理方法", "已见", "未见", "误判为确定"],
    Object.entries(heads)
      .map(([k, v]) =>
        row(
          [v, percent(d[k].seen.mean), percent(d[k].held.mean), percent(d[k].false_certainty.mean)],
          k === "rules" ? "chosen" : k === "attention" ? "base" : "",
        ),
      )
      .join(""),
  );
  const coverageTable = table(
    ["网络", "只见 21 种", "见过 27 种"],
    ["attention", "cnn", "gnn"]
      .map((k) => row([heads[k], percent(latent[k].held.mean), percent(r[k].held.mean)]))
      .join(""),
  );
  const intro = `<section class="panel"><div class="head"><h2>同一批图片，考新组合</h2><span class="pill">20 组配对</span></div>
 <p class="caption">三张数字图对应三条证据，每条都可能缺失。训练只覆盖 21 种组合。测试同时覆盖已见的 21 种和未见的 6 种。</p>
 <div class="pair">${buttons("encoder", { fp32: "FP32 感知", t3: "v0.5 T3 感知" }, state.encoder)}
 ${buttons("space", { latent: "隐藏向量", bits: "估计谓词" }, state.space)}</div>
 ${compareTable}
 <p class="foot">“误判为确定”指全部真实未知样本中，给出确定答案的比例。此处的 CNN、GNN 和 Transformer 是在相同感知结果上训练的 FP32 推理模块。</p>
 <div class="callout">神经网络要从答案中学习规律。两种规则实现预先知道公式，都使用感知模型给出的谓词，结果完全一致。</div></section>`;
  const trial = `<section class="panel"><div class="head"><h2>试一组证据</h2><span class="pill green">27 种组合</span></div>
 <p class="caption">选择真实的证据状态，再看对应测试组中各模型的表现。</p>
 ${state.combo.map((v, i) => `<div class="evidence"><b>${"ABC"[i]}</b>${buttons("factor-" + i, { a: "假", b: "未知", c: "真" }, "abc"[v + 1], "seg")}</div>`).join("")}
 <div class="formula" id="expression"></div><div id="combo-rate" aria-live="polite"></div>
 <p class="foot">每种组合 200 题，按 20 组配对取平均。规则也可能因为感知错误而失分。</p></section>`;
  const lower = `<section class="panel"><h2>训练题仍为 4,200 条，只改变覆盖面</h2><p class="caption">固定 FP32 感知及隐藏向量输入，比较原来留出的那 6 种组合。</p>${coverageTable}
 <p class="note">覆盖 27 种组合后，这 6 种已在训练中出现。测试图保持独立，衡量新图片上的表现。</p></section>
 <section class="panel"><h2>符号的含义</h2>
 ${lines([
   ["A", "第一张图是偶数"],
   ["B", "第二张图至少为 4"],
   ["C", "第三张图属于 1、2、4、7"],
 ])}
 <p class="note">判断范围为数字 0 到 7。证据未知时枚举它可能取的真假，如果不同补全方式得出不同答案，就输出未知。这里“未知”是推理状态。权重 0 只表示这条连接没有数值贡献。</p></section>`;
  set("content", `<div class="grid">${intro}${trial}</div><div class="lower">${lower}</div>`);
  bindSwitch("encoder", (x) => {
    state.encoder = x;
    render();
  });
  bindSwitch("space", (x) => {
    state.space = x;
    render();
  });
  function calc() {
    const [a, b, c] = state.combo,
      id = 9 * (a + 1) + 3 * (b + 1) + c + 1;
    const target = Math.max(Math.min(a, b), c),
      held = D.held.includes(id);
    set("expression", `(A 且 B) 或 C &nbsp; → &nbsp; <strong>${tri[target + 1]}</strong>`);
    set(
      "combo-rate",
      `<div class="between"><span class="small">该组合的准确率</span><span class="pill">${held ? "训练未见" : "训练已见"}</span></div>` +
        lines(
          ["attention", "cnn", "gnn", "rules"]
            .map((k) => [heads[k], percent(d[k].case_acc[id])])
            .concat([["布尔＋有效位", percent(d.boolean.case_acc[id])]]),
        ),
    );
  }
  state.combo.forEach((_, i) =>
    bindSwitch("factor-" + i, (x) => {
      state.combo[i] = "abc".indexOf(x) - 1;
      el("factor-" + i)
        .querySelectorAll("button")
        .forEach((b) => b.setAttribute("aria-pressed", x === b.dataset.val));
      calc();
    }),
  );
  calc();
}
function render() {
  el("tabs")
    .querySelectorAll("button")
    .forEach((b) => b.setAttribute("aria-pressed", b.dataset.task === state.task));
  if (state.task === "logic") {
    logic();
    return;
  }
  if (!cur()[state.mode]) state.mode = "T3";
  set("content", `<div class="grid">${compare()}${lab(state.task)}</div><div class="lower">${costs()}</div>`);
  if (state.task === "gpt")
    bindSwitch("size-switch", (v) => {
      state.cap = v === "cap";
      render();
    });
  el("format").onchange = (e) => {
    state.mode = e.target.value;
    render();
    el("format").focus({ preventScroll: true });
  };
  ({ gpt: doText, cnn: doCNN, gcn: doGraph })[state.task]();
}
el("tabs").onclick = (e) => {
  const b = e.target.closest("button");
  if (b) {
    state.task = b.dataset.task;
    state.mode = "T3";
    render();
  }
};
el("download").onclick = () => {
  const id = state.task === "logic" ? "组合推理" : "实验得分";
  const a = document.createElement("a");
  const url = URL.createObjectURL(new Blob([DeepNet.bytes(D.csv64[id])], { type: "text/csv;charset=utf-8" }));
  a.href = url;
  a.download = "TritLab-" + id + ".csv";
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 5000);
};
window.addEventListener("error", (e) => {
  el("error").hidden = false;
  el("error").textContent = "本地计算遇到问题。" + e.message;
});
render();
