const $ = (s) => document.querySelector(s);
const $$ = (s) => Array.from(document.querySelectorAll(s));
const DATA = JSON.parse($("#records").textContent);
const FMT = ["FP32", "FP16", "INT8", "INT4", "T3"];
const COLOR = { FP32: "#334e68", FP16: "#2767cd", INT8: "#bb691a", INT4: "#8956be", T3: "#007e68" };
const nameOf = (m) => (m === "T3" ? "三值 T3" : m);
const esc = (x) =>
  String(x).replace(
    /[&<>"']/g,
    (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c],
  );
const f = (v, n = 2) =>
  v === null || v === undefined || !Number.isFinite(v)
    ? "—"
    : v.toLocaleString("zh-CN", { minimumFractionDigits: n, maximumFractionDigits: n });
const integer = (v) => f(v, 0);
const signed = (v, n = 2) => (!Number.isFinite(v) ? "—" : (v > 0 ? "+" : "") + f(v, n));
const pct = (v, n = 1) => f(v * 100, n) + "%";
const cnt = (v) =>
  v >= 1e8 ? f(v / 1e8, 2) + " 亿" : v >= 1e4 ? f(v / 1e4, v < 1e6 ? 1 : 0) + " 万" : integer(v);
const bstr = (n, d = 2) =>
  n >= 1048576 ? f(n / 1048576, d) + " MiB" : f(n / 1024, d === 2 ? 1 : d) + " KiB";
const cap = (v) => (v < 1048576 ? integer(v / 1024) + " KiB" : integer(v / 1048576) + " MiB");
const pp = (v, n = 2) => signed(v * 100, n) + " 个百分点";
const dot = (m) => `<i class="dot" style="--c:${COLOR[m]}" aria-hidden="true"></i>`;
const cell = (m) => `<span class="tcell">${dot(m)}${nameOf(m)}</span>`;
const levelList = (k) =>
  [...new Set(DATA.summary.filter((x) => x.kind === k).map((x) => x.level))].sort((a, b) => a - b);
const grid = (k, l, m) => DATA.summary.find((x) => x.kind === k && x.level === l && x.mode === m);
const levelLabel = (k, l, short = false) =>
  k === "width" ? cnt(grid(k, l, "T3").params) + (short ? "" : " 参数") : cap(l);
const levels = { width: levelList("width"), slot: levelList("slot") };
const memoryMap = new Map((DATA.memory || []).map((r) => [[r.d, r.mode, r.phase].join(":"), r]));
const S = {
  kind: "width",
  base: "FP16",
  at: { width: levels.width.at(-1), slot: levels.slot.at(-1) },
  metric: "ppl",
  relative: false,
  hidden: new Set(),
  clock: false,
  phase: "decode",
  val: "val_bpc",
  target: 5.5,
  src: "width",
  page: "compare",
  budget: false,
};
const now = () => S.at[S.kind];
const points = () => FMT.map((m) => grid(S.kind, now(), m));
const current = (m) => grid(S.kind, now(), m);
const pairAt = (l = now(), b = S.base) =>
  DATA.paired.find((x) => x.kind === S.kind && x.level === l && x.baseline === b);
const slopeOf = (metric) =>
  DATA.trends.find((x) => x.kind === S.kind && x.baseline === S.base && x.metric === metric);
const sel = (v, a) => (v === a ? "selected" : "");
const press = (v) => `aria-pressed="${v}"`;
const tierLabel = () => levelLabel(S.kind, now());
const BPC = "BPC";
const M = {
  ppl: {
    label: "测试困惑度",
    title: "下一字符预测",
    down: true,
    val: (x) => f(x, 3),
    axis: (x) => f(x, x < 12 ? 2 : 1),
    hint: "测试段的困惑度越低，模型给真实后续字符分配的概率越高。",
    diff: "bpc",
  },
  ood_ppl: {
    label: "跨作者困惑度",
    title: "换成《双城记》",
    down: true,
    val: (x) => f(x, 3),
    axis: (x) => f(x, 2),
    hint: "同一模型直接预测另一位作者的英文，没有用这段文字训练或选模。",
    diff: "ood_bpc",
  },
  acc: {
    label: "测试命中率",
    title: "下一字符命中率",
    down: false,
    val: (x) => pct(x, 2),
    axis: (x) => pct(x, 1),
    hint: "模型概率最高的字符与真实下一字符相同的比例。",
    diff: "acc",
  },
  bpc: {
    label: "每字符比特数",
    title: "测试损失",
    down: true,
    val: (x) => f(x, 4),
    axis: (x) => f(x, 2),
    hint: "BPC 越低越好。相差 1 BPC 意味着困惑度相差一倍。",
    diff: "bpc",
  },
  train_tps: {
    label: "训练吞吐",
    title: "训练字符数 / 秒",
    down: false,
    val: integer,
    axis: (x) => cnt(x),
    hint: "包括量化、前后向和 AdamW，前 10 步不计时。剔除验证、导出与散热暂停。",
    log: true,
  },
  prefill_tps: {
    label: "整段推理吞吐",
    title: "预填充字符数 / 秒",
    down: false,
    val: integer,
    axis: (x) => cnt(x),
    hint: "每批 16 段 × 64 字符。低位矩阵按层解包，没有把解包成本排除。",
    log: true,
  },
  decode_tps: {
    label: "逐字推理吞吐",
    title: "逐字生成字符数 / 秒",
    down: false,
    val: integer,
    axis: (x) => cnt(x),
    hint: "单路 KV 缓存，按 64 步均摊。直接读压缩权重，不含抽样与主机通信。",
    log: true,
  },
  decode_us: {
    label: "单字符延迟",
    title: "每次解码耗时",
    down: true,
    val: (x) => f(x, 1) + " μs",
    axis: (x) => integer(x),
    hint: "单位为微秒。固定 64 步的平均单字符耗时，不含屏幕显示。",
    log: true,
  },
  train_mem: {
    label: "训练显存",
    title: "训练工作区",
    down: true,
    val: bstr,
    axis: (x) => bstr(x, 1),
    hint: "包括 FP32 主权重、梯度、优化器、激活和工作区。进程总占用见显存实测。",
    log: true,
  },
  prefill_mem: {
    label: "整段推理显存",
    title: "预填充工作区",
    down: true,
    val: bstr,
    axis: (x) => bstr(x, 1),
    hint: "包括常驻权重、激活、按层展开缓冲和显式 cuBLAS 工作区。",
    log: true,
  },
  decode_mem: {
    label: "逐字推理显存",
    title: "逐字解码工作区",
    down: true,
    val: bstr,
    axis: (x) => bstr(x, 1),
    hint: "包括实际部署权重、KV 缓存和逐字输出缓冲，按设备分配量统计。",
    log: true,
  },
  bytes: {
    label: "文件大小",
    title: "模型有效字节",
    down: true,
    val: bstr,
    axis: (x) => bstr(x, 1),
    hint: "包含词嵌入、归一化、行缩放和文件头，未把未用的槽空间计入。",
    log: true,
  },
  bits: {
    label: "每参数位数",
    title: "实际平均位数",
    down: true,
    val: (x) => f(x, 3) + " bit",
    axis: (x) => f(x, 1),
    hint: "完整文件字节数乘 8，再除以模型参数量。未限于投影矩阵。",
  },
  params: {
    label: "参数总量",
    title: "独立参数数目",
    down: false,
    val: cnt,
    axis: (x) => cnt(x),
    hint: "共享输入输出嵌入只计一次。派生的行缩放没有加入训练参数总量。",
    log: true,
  },
};
const DIR = { compare: "对比结果", learning: "学习曲线", memory: "显存实测", try: "试用模型" };
const TITLES = {
  compare: "模型越大，三值权重的优势越明显吗？",
  learning: "同样的训练量，哪种模型学得更快？",
  memory: "权重文件变小，实际显存省了多少？",
  try: "同一句开头，五种模型怎么接？",
};
const info = DATA.info;
const tabs = Object.keys(DIR);
function configure() {
  $("#status").textContent =
    (DATA.preview ? "阶段版　·　" : "") +
    `RTX 3070 Laptop　·　${integer(info.verified_runs)} 次训练　·　${info.data_seeds.length} 个配对种子`;
  $("#baseline").innerHTML = FMT.slice(0, -1)
    .map((m) => `<option>${m}</option>`)
    .join("");
  $("#baseline").value = S.base;
  $("#baseline").onchange = (e) => {
    S.base = e.target.value;
    S.hidden.clear();
    render();
  };
  $$("#basis button").forEach((b) => {
    b.disabled = !levels[b.dataset.kind].length;
    b.onclick = () => {
      S.kind = b.dataset.kind;
      S.budget = false;
      render();
    };
  });
  $("#level").onchange = (e) => setLevel(Number(e.target.value));
  $("#scope-note").textContent = DATA.scope;
  $("#audit-text").textContent =
    `已复核 ${integer(info.validation_points)} 个验证点、${integer(info.training_updates)} 次参数更新。部署文件回读后验证集平均损失的最大绝对差为 ${f(info.max_reload_gap, 7)}。逐字解码与整段计算在 ${integer(info.kv_tokens)} 个位置的首选字符一致率为 ${pct(info.kv_top1_agreement, 3)}。源码包含校验程序、原始记录和独立复算方法。`;
  const sets = [
    ["summary", "各档汇总"],
    ["paired", "三值与参照的差距"],
    ["individual", "逐次训练记录"],
    ["curves", "学习曲线"],
    ["efficiency", "相同训练时限"],
    ["targets", "五个验证目标的最小模型"],
    ["trends", "规模趋势与区间"],
    ["primary_trends", "原方案的规模趋势"],
    ["memory", "进程显存复测"],
    ["bounded", "上限内按验证集选宽度"],
    ["lr", "学习率对照"],
    ["lr_pairs", "学习率配对差"],
    ["integer_paths", "推理算子对照"],
    ["resample_1024", "重采样 · 1,024 字符"],
    ["resample_4096", "重采样 · 4,096 字符"],
  ];
  $("#files").innerHTML = sets
    .filter(([key]) => DATA[key]?.length)
    .map(([key, n]) => `<button type="button" data-key="${key}">${n} · CSV</button>`)
    .join("");
  $("#download").onclick = () => toggleFiles($("#files").hidden);
  $$("#files button").forEach(
    (b) =>
      (b.onclick = () => {
        download(b.dataset.key);
        toggleFiles(false);
      }),
  );
  document.addEventListener("pointerdown", (e) => {
    if (!e.target.closest(".export")) toggleFiles(false);
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") toggleFiles(false);
  });
  window.addEventListener("hashchange", navigate);
  let frame = 0;
  window.addEventListener("resize", () => {
    cancelAnimationFrame(frame);
    frame = requestAnimationFrame(() => {
      if (S.page !== "try") paintChart();
    });
  });
  navigate();
}
function toggleFiles(v) {
  $("#files").hidden = !v;
  $("#download").setAttribute("aria-expanded", String(v));
}
function download(key) {
  const rows = DATA[key],
    keys = Object.keys(rows[0]);
  const clean = (x) => '"' + String(x ?? "").replaceAll('"', '""') + '"';
  const content =
    "\ufeff" +
    keys.join(",") +
    "\r\n" +
    rows.map((row) => keys.map((k) => clean(row[k])).join(",")).join("\r\n");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([content], { type: "text/csv;charset=utf-8" }));
  a.download = "TritLab-Scale-" + key + ".csv";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1500);
}
function navigate() {
  let v = location.hash.slice(1);
  const isMethod = v === "method";
  S.page = tabs.includes(v) ? v : isMethod ? S.page : "compare";
  render();
  if (isMethod) $("#method").scrollIntoView();
  else window.scrollTo(0, 0);
}
function setLevel(v, keep) {
  if (!levels[S.kind].includes(v)) return;
  S.at[S.kind] = v;
  const old = window.scrollY;
  render();
  if (keep) {
    document.querySelector(keep)?.focus({ preventScroll: true });
    window.scrollTo(0, old);
  }
}
function nextLevel(offset, keep) {
  const set = levels[S.kind],
    i = set.indexOf(now());
  setLevel(set[Math.min(set.length - 1, Math.max(0, i + offset))], keep);
}
function header() {
  $$("nav a").forEach((a) => {
    if (a.hash === "#" + S.page) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  });
  $("#title").textContent = TITLES[S.page];
  $("#lead").textContent = {
    compare: DATA.lead,
    learning:
      "每次训练看过 245.76 万个目标字符。横轴可切换到实际计算秒数，比较达到相同预测水平需要的训练量。",
    memory: "文件、GPU 工作区和整个进程的占用分别计量。切换训练、整段推理和逐字解码，查看差别。",
    try: "在本机浏览器运行同一训练种子的部署权重，比较下一字符的概率。这里的计算不参与 GPU 测速。",
  }[S.page];
  $("#settings").hidden = S.page === "try";
  $$("#basis button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.kind === S.kind)));
  $("#level").innerHTML = levels[S.kind]
    .map(
      (l) =>
        `<option value="${l}" ${sel(now(), l)}>${levelLabel(S.kind, l)}${S.kind === "width" ? " · d" + l : ""}</option>`,
    )
    .join("");
}
function render() {
  try {
    header();
    if (S.page === "try") {
      demo();
      return;
    }
    if (typeof cancelDemo === "function") cancelDemo();
    $("#stage").innerHTML = { compare: comparePage, learning: learningPage, memory: memoryPage }[S.page]();
    bind();
    paintChart();
  } catch (e) {
    fail(e);
  }
}
function fail(e) {
  $("#error").hidden = false;
  $("#error").textContent = "本地界面遇到问题。" + e.message;
  console.error(e);
}
function bind() {
  bindCapacity();
  bindTargets();
  bindArithmetic();
  $$("[data-shift]").forEach(
    (b) => (b.onclick = () => nextLevel(+b.dataset.shift, '[data-shift="' + b.dataset.shift + '"]')),
  );
  $$("[data-setting]").forEach(
    (b) =>
      (b.onclick = () => {
        const key = b.dataset.setting;
        S[key] = typeof S[key] === "boolean" ? b.dataset.opt === "true" : b.dataset.opt;
        S.hidden.clear();
        render();
      }),
  );
  $$("[data-format]").forEach(
    (b) =>
      (b.onclick = () => {
        const m = b.dataset.format;
        if (S.hidden.has(m)) S.hidden.delete(m);
        else if (S.hidden.size < 4) S.hidden.add(m);
        syncLegend();
        paintChart();
      }),
  );
  if ($("#metric"))
    $("#metric").onchange = (e) => {
      S.metric = e.target.value;
      S.relative = false;
      S.hidden.clear();
      render();
    };
  if ($("#val"))
    $("#val").onchange = (e) => {
      S.val = e.target.value;
      render();
    };
  if ($("#phase"))
    $("#phase").onchange = (e) => {
      S.phase = e.target.value;
      render();
    };
}
function segment(key, options) {
  return `<div class="seg seglite" role="group">${options.map(([v, text]) => `<button type="button" data-setting="${key}" data-opt="${v}" ${press(S[key] === v)}>${text}</button>`).join("")}</div>`;
}
function legend() {
  return `<div class="legend">${FMT.map((m) => `<button class="key ${m === "T3" ? "act" : ""} ${S.hidden.has(m) ? "off" : ""}" style="--c:${COLOR[m]}" type="button" data-format="${m}" ${press(!S.hidden.has(m))}><i></i>${nameOf(m)}</button>`).join("")}</div>`;
}
function syncLegend() {
  $$("[data-format]").forEach((b) => {
    const off = S.hidden.has(b.dataset.format);
    b.classList.toggle("off", off);
    b.setAttribute("aria-pressed", String(!off));
  });
}
function panel(title, widgets, key, foot) {
  return `<article class="paper chart-panel">
 <div class="section-head"><h2>${title}</h2><div class="metric-pick">${widgets}</div></div>
 ${key}<div id="chart" class="chartbox"></div>
 <div class="hint"><span aria-hidden="true">ⓘ</span><span>${foot}</span></div>
 </article>`;
}
function side(focus, rows, foot) {
  const levelsHere = levels[S.kind],
    idx = levelsHere.indexOf(now());
  return `<aside class="paper selection">
 <div class="shift"><h2>${tierLabel()}</h2><div class="arrows"><button aria-label="上一档" type="button" data-shift="-1" ${idx === 0 ? "disabled" : ""}>‹</button><button aria-label="下一档" type="button" data-shift="1" ${idx === levelsHere.length - 1 ? "disabled" : ""}>›</button></div></div>
 <div>${focus}</div><div class="reads">${rows}</div><div class="note-box">${foot}</div></aside>`;
}
const stat = (name, big, text, cl = "") =>
  `<div class="focus-name">${name}</div><div class="big-stat ${cl}">${big}</div><div class="stat-label">${text}</div>`;
const read = (label, value, cl = "") =>
  `<div class="read-row ${cl}"><span>${label}</span><strong>${value}</strong></div>`;
function table(head, rows, caption) {
  return `<div class="table-wrap" tabindex="0" role="region" aria-label="${esc(caption)}"><table aria-label="${esc(caption)}"><thead><tr>${head.map((x) => `<th scope="col">${x}</th>`).join("")}</tr></thead><tbody>${rows.join("")}</tbody></table></div>`;
}
function modelRow(m, cols, classes = []) {
  return `<tr class="${m === "T3" ? "highlight" : ""}"><td>${cell(m)}</td>${cols.map((x, i) => `<td class="${classes[i] || ""}">${x}</td>`).join("")}</tr>`;
}
function range(lo, hi, n = 3) {
  return lo == null ? "尚无多种子区间" : `[${signed(lo, n)}, ${signed(hi, n)}]`;
}
function qualityNote() {
  const item = M[S.metric];
  const p = pairAt();
  if (!item.diff) return "";
  const k = item.diff;
  const diff = p[k + "_diff"],
    lo = p[k + "_lo"],
    hi = p[k + "_hi"];
  const acc = k === "acc";
  return `<strong>配对种子 · ${p[k + "_wins"]} / ${p.n} 次占优</strong><p>三值减参照${acc ? "的命中率" : "的 BPC"}为 ${acc ? pp(diff) : signed(diff, 4)}。${lo !== null ? "95% 区间 " + (acc ? range(lo * 100, hi * 100, 2) + " 个百分点" : range(lo, hi, 4)) + "。" : ""}</p>`;
}
function compareReadout() {
  const a = current("T3"),
    b = current(S.base),
    k = S.metric,
    item = M[k];
  const ratio = a[k] / b[k],
    money = k.endsWith("_mem") || ["bytes", "bits"].includes(k);
  const better = item.down ? ratio < 1 : ratio > 1;
  const speed = k.endsWith("_tps");
  const scale = money ? 1 / ratio : ratio;
  const heading = money
    ? "参照占用 ÷ 三值占用"
    : speed
      ? "三值吞吐 ÷ 参照吞吐"
      : k === "params"
        ? "三值参数 ÷ 参照参数"
        : "三值相对参照的变化";
  const big =
    money || speed || k === "params"
      ? f(scale, 2) + "<small>×</small>"
      : k === "acc"
        ? signed((a[k] - b[k]) * 100, 2) + "<small>个百分点</small>"
        : signed((ratio - 1) * 100, 2) + "<small>%</small>";
  const text = money
    ? "超过 1 倍表示三值占用更少"
    : speed
      ? "超过 1 倍表示三值更快"
      : k === "params"
        ? "更多参数也会增加计算量"
        : k === "decode_us"
          ? "负值表示单字符延迟更低"
          : item.down
            ? "负值表示三值的预测损失更低"
            : "正值表示三值的命中率更高";
  const rows =
    [a, b].map((r, i) => read(cell(r.mode), item.val(r[k]), i ? "" : "chosen")).join("") +
    read("训练吞吐比", f(a.train_tps / b.train_tps, 2) + " ×") +
    read("逐字吞吐比", f(a.decode_tps / b.decode_tps, 2) + " ×");
  const note =
    qualityNote() ||
    `<strong>${S.kind === "width" ? "同参数量" : "同存储上限"}</strong><p>${item.hint}</p>`;
  return side(stat(heading, big, text, better && k !== "params" ? "" : "neutral"), rows, note);
}
