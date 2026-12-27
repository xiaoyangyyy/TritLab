"use strict";
const $ = (id) => document.getElementById(id),
  all = (s) => [...document.querySelectorAll(s)];
const paths = {
  chip: "M5 5h14v14H5z M9 9h6v6H9z M9 2v3 M15 2v3 M9 19v3 M15 19v3 M2 9h3 M2 15h3 M19 9h3 M19 15h3",
  grid: "M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z",
  network:
    "M7 5a2.5 2.5 0 1 1-5 0 2.5 2.5 0 0 1 5 0 M7 19a2.5 2.5 0 1 1-5 0 2.5 2.5 0 0 1 5 0 M15 12a3 3 0 1 1-6 0 3 3 0 0 1 6 0 M22 5a2.5 2.5 0 1 1-5 0 2.5 2.5 0 0 1 5 0 M22 19a2.5 2.5 0 1 1-5 0 2.5 2.5 0 0 1 5 0 M6.5 6.5 10 10 M6.5 17.5 10 14 M14 10l3.5-3.5 M14 14l3.5 3.5",
  chart: "M3 3v18h18 M7 16v-4 M12 16V5 M17 16V9",
  book: "M12 6C9 4 6 3 2 4v15c4-1 7 0 10 2 3-2 6-3 10-2V4c-4-1-7 0-10 2v15",
  reset: "M4 10a8 8 0 1 1 1 7 M4 4v6h6",
  back: "M5 5v14 M19 5 9 12l10 7z",
  step: "M19 5v14 M5 5l10 7-10 7z",
  play: "M6 4l13 8-13 8z",
  pause: "M7 5h3v14H7z M14 5h3v14h-3z",
  code: "m7 6-5 6 5 6 M17 6l5 6-5 6 M14 3l-4 18",
  pen: "M4 16l-1 5 5-1L21 7l-4-4z M14 6l4 4",
  save: "M12 3v12 M7 10l5 5 5-5 M4 15v5h16v-5",
  folder: "M3 19V5h7l2 3h9v11H3 M3 11h18",
  pulse: "M2 12h4l3-9 6 18 3-9h4",
  history: "M3 11a9 9 0 1 1 2 7 M3 4v7h6 M12 7v5l3 2",
  ram: "M2 6h20v11H2z M6 10v3 M10 10v3 M14 10v3 M18 10v3 M5 17v3 M9 17v3 M15 17v3 M19 17v3",
  left: "m15 6-6 6 6 6",
  right: "m9 6 6 6-6 6",
  x: "M5 5l14 14 M5 19 19 5",
  shuffle: "M3 5h4l10 14h4 M3 19h4l4-6 M14 9l3-4h4 M18 2l3 3-3 3 M18 16l3 3-3 3",
  eraser: "M8 20l-5-5L15 3l6 6L10 20H8z M8 10l6 6 M10 20h11",
};
$("icons").innerHTML = Object.entries(paths)
  .map(([k, d]) => '<symbol id="i-' + k + '" viewBox="0 0 24 24"><path d="' + d + '"/></symbol>')
  .join("");
const icon = (k) => '<svg class="icon" aria-hidden="true"><use href="#i-' + k + '"></use></svg>';
all("i[data-icon]").forEach((e) => (e.outerHTML = icon(e.dataset.icon)));
const escapeText = (s) =>
  String(s).replace(
    /[&<>"']/g,
    (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c],
  );
const pct = (x, d = 2) => (100 * x).toFixed(d) + "%";
const signed = (x) => (x > 0 ? "+" + x : String(x));
const pretty = (x, n = 3) => String(x).padStart(n, "0");
const saveFile = (name, body, type = "text/plain") => {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([body], { type: type + ";charset=utf-8" }));
  a.download = name;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
};
let notice;
function toast(s) {
  $("toast").textContent = s;
  $("toast").hidden = false;
  clearTimeout(notice);
  notice = setTimeout(() => ($("toast").hidden = true), 3500);
}
function modal(title, body) {
  pause();
  stopTraining();
  $("modalTitle").textContent = title;
  $("modalBody").innerHTML = body;
  $("modal").showModal();
}
const closeModal = () => $("modal").close();
$("closeModal").onclick = closeModal;
$("modal").onclick = (e) => {
  if (
    e.target === $("modal") &&
    (e.clientX < e.target.getBoundingClientRect().left ||
      e.clientX > e.target.getBoundingClientRect().right)
  )
    closeModal();
};
$("guide").onclick = () => {
  const groups = DATA.reference
    .map(
      ([group, rows]) =>
        "<h3>" +
        group +
        "</h3>" +
        rows.map(([k, v]) => "<p><code>" + k + "</code> " + v + "</p>").join(""),
    )
    .join("");
  modal(
    "TASM 0.2 · 指令手册",
    "<p>F10 单步，Shift + F10 回退，Ctrl + Enter 运行或暂停。点击指令行号切换断点。重置保留内存输入，切换示例恢复默认值。</p><h3>格式</h3><p>R0～R8 为通用寄存器。R、X、Y 代表寄存器，i 是立即数，a 是地址，n 是长度，t 是标签或指令编号。可用 0t+0− 表示 8，实际输入使用英文减号。PC 从 0 开始，行号从 1 开始。</p><p>例如 <code>.word 0 8</code>、<code>.array 1 1 -1 0</code>、<code>.const N 9</code>。用 .width 选 3/6/9/18/27 trit，.ram 指定内存字数，.entry 指定入口，.overflow 选择 wrap / sat / trap。用 ; 或 # 写注释。</p>" +
      groups +
      "<h3>标志</h3><p>S 为最近一次写值的符号或比较结果。OV 为最近一次写值的溢出方向。累计标志记住是否曾经溢出。三值逻辑仅接受 −1、0、+1。逻辑未知、数值零、动作同分需由程序分别解释。</p>",
  );
};
let cpu,
  src = "",
  example = "sensor",
  initial = {},
  stops = new Set(),
  timer = null,
  running = false,
  logs = [],
  fault = "",
  reason = "",
  memStart = 0;
const sampleNames = {
  sensor: "传感器决策",
  decision: "三值证据门控",
  learn_xor: "原生学习 · XOR",
  add: "加法 · 8 + 5",
  sum: "循环求和",
  factorial: "递归阶乘",
  wide: "宽累加器",
  fixed: "定点乘法",
  logic: "三值逻辑",
  overflow: "溢出测试",
};
let custom = "",
  customName = "自定义程序",
  debugSample = null;
function setExamples() {
  $("example").innerHTML =
    Object.entries(sampleNames)
      .map(([k, v]) => '<option value="' + k + '">' + v + "</option>")
      .join("") + (custom ? '<option value="custom">' + escapeText(customName) + "</option>" : "");
  $("example").value = example;
}
const policy = () => ({ wrap: "回绕", sat: "饱和", trap: "中断" })[cpu.p.overflow];
function loadCPU(text, key, opts = {}) {
  const p = Trit.assemble(text, Number($("base").value), $("overflow").value);
  const init = opts.keep ? initial : {};
  const next = new Trit.Machine(p, 2048).reset(init);
  pause();
  cpu = next;
  src = text;
  initial = init;
  example = key;
  logs = [];
  fault = "";
  reason = "";
  memStart = 0;
  if (!opts.keep) stops.clear();
  setExamples();
  buildSource();
  renderCPU();
}
function openCPU(text, title, meta = null) {
  const old = [$("base").value, $("overflow").value];
  $("base").value = "3";
  $("overflow").value = "auto";
  try {
    Trit.assemble(text);
    custom = text;
    customName = title;
    debugSample = meta;
    loadCPU(text, "custom");
    location.hash = "cpu";
    window.scrollTo(0, 0);
  } catch (e) {
    $("base").value = old[0];
    $("overflow").value = old[1];
    toast(e.message);
  }
}
function buildSource() {
  const map = new Map(cpu.p.code.map((c, i) => [c.line, i]));
  const rendered = src.split(/\r\n?|\n/).map((raw, index) => {
    const pc = map.get(index + 1),
      num = index + 1;
    let at = raw.search(/[;#]/);
    if (at < 0) at = raw.length;
    const code = escapeText(raw.slice(0, at)).replace(
      /([a-zA-Z_]\w*:|\.[A-Za-z]+|\b[Rr]\d\b|\b[A-Za-z_]\w*\b|[+-]?\d+)/g,
      (s) =>
        s.endsWith(":")
          ? '<span class="label">' + s + "</span>"
          : /^r\d/i.test(s)
            ? '<span class="reg">' + s + "</span>"
            : /^[+-]?\d/.test(s)
              ? '<span class="num">' + s + "</span>"
              : "<b>" + s + "</b>",
    );
    const hint =
      pc == null ? "" : 'title="PC ' + pc + ' · 切换断点" data-pc="' + pc + '" id="line' + pc + '"';
    return (
      '<div class="code-line"><button class="line-num ' +
      (stops.has(pc) ? "stop" : "") +
      '" ' +
      (pc == null ? "disabled" : hint) +
      ">" +
      num +
      "</button><span>" +
      code +
      '<span class="comment">' +
      escapeText(raw.slice(at)) +
      "</span></span></div>"
    );
  });
  $("source").innerHTML = rendered.join("");
  $("source").scrollTop = 0;
}
$("source").onclick = (e) => {
  const b = e.target.closest("[data-pc]");
  if (!b) return;
  const pc = Number(b.dataset.pc);
  if (stops.has(pc)) stops.delete(pc);
  else stops.add(pc);
  b.classList.toggle("stop", stops.has(pc));
  renderCPU(false);
};
function pause(why = "") {
  if (timer != null) clearTimeout(timer);
  timer = null;
  running = false;
  if (why) reason = why;
  if (cpu && $("run")) renderCPU(false);
}
function action() {
  try {
    const note = cpu.step();
    logs.push({ step: cpu.steps, pc: note.pc, op: note.op, change: note.change });
    if (logs.length > 2048) logs.shift();
    fault = "";
    reason = "";
    return true;
  } catch (e) {
    fault = e.message;
    return false;
  }
}
function runCPU() {
  if (running) {
    pause("已暂停");
    return;
  }
  if (cpu.halted) resetCPU();
  if (fault) return;
  let budget = 100000,
    first = true;
  running = true;
  reason = "";
  function tick() {
    if (!running) return;
    const ms = Number($("speed").value),
      limit = ms ? 1 : 128;
    const start = performance.now();
    for (let i = 0; i < limit; i++) {
      if (!first && stops.has(cpu.pc)) {
        pause("断点暂停");
        return;
      }
      first = false;
      if (budget-- <= 0) {
        pause("达到步数上限");
        toast("已运行 100,000 步，自动暂停");
        return;
      }
      if (!action() || cpu.halted) {
        pause();
        renderCPU();
        return;
      }
      if (performance.now() - start > 15) break;
    }
    renderCPU();
    timer = setTimeout(tick, ms || 0);
  }
  tick();
}
function resetCPU() {
  pause();
  cpu.reset(initial);
  logs = [];
  reason = "";
  fault = "";
  renderCPU();
}
$("run").onclick = runCPU;
$("reset").onclick = resetCPU;
$("step").onclick = () => {
  pause();
  if (!cpu.halted && !fault) action();
  renderCPU();
};
$("back").onclick = () => {
  pause();
  if (cpu.back()) {
    logs.pop();
    reason = "已回退";
    fault = "";
  }
  renderCPU();
};
$("example").onchange = () => {
  const key = $("example").value;
  try {
    loadCPU(key === "custom" ? custom : DATA.samples[key], key);
  } catch (e) {
    $("example").value = example;
    toast(e.message);
  }
};
for (const name of ["base", "overflow"]) {
  $(name).onfocus = () => ($(name).dataset.old = $(name).value);
  $(name).onchange = () => {
    try {
      loadCPU(src, example, { keep: true });
      $(name).dataset.old = $(name).value;
    } catch (e) {
      $(name).value = $(name).dataset.old || (name === "base" ? String(cpu.p.base) : "auto");
      toast(e.message);
    }
  };
}
function effectiveSource() {
  if (!Object.keys(initial).length) return src;
  const p = cpu.p,
    vals = new Map(p.data);
  for (const [k, v] of Object.entries(initial)) vals.set(Number(k), v);
  const listing = [
    ".width " + p.width,
    ".ram " + p.size,
    ".overflow " + p.overflow,
    ".entry " + p.entry,
    ...[...vals].sort((a, b) => a[0] - b[0]).map(([k, v]) => ".word " + k + " " + v),
    ...p.code.map(
      ({ op, a }) => op + " " + a.map((x, i) => (Trit.spec[op][i] === "R" ? "R" : "") + x).join(", "),
    ),
  ];
  return listing.join("\n");
}
$("saveCode").onclick = () => saveFile(example + ".tasm", effectiveSource());
$("traceDownload").onclick = () =>
  saveFile(
    "TritLab-trace.json",
    JSON.stringify({ steps: logs, state: cpu.state(), source: effectiveSource() }, null, 2),
    "application/json",
  );
$("import").onclick = () => {
  pause();
  $("upload").click();
};
$("upload").onchange = async (e) => {
  const file = e.target.files[0];
  e.target.value = "";
  if (!file) return;
  if (file.size > 2000000) return toast("文件过大");
  try {
    const text = await file.text();
    Trit.assemble(text, Number($("base").value), $("overflow").value);
    custom = text;
    customName = file.name.slice(0, 35);
    debugSample = null;
    loadCPU(text, "custom");
  } catch (err) {
    toast(err.message);
  }
};
$("edit").onclick = () => {
  modal(
    "编辑 TASM 程序",
    '<form id="editForm"><textarea spellcheck="false" id="codeInput" aria-label="汇编程序"></textarea><p class="fail" id="editErr"></p><p>汇编后会重置处理器和断点。修改过的内存输入已写入当前清单。</p><div class="actions"><button type="button" id="cancelEdit">取消</button><button class="primary">汇编并载入</button></div></form>',
  );
  $("codeInput").value = effectiveSource();
  $("cancelEdit").onclick = closeModal;
  $("editForm").onsubmit = (e) => {
    e.preventDefault();
    try {
      const txt = $("codeInput").value;
      Trit.assemble(txt, Number($("base").value), $("overflow").value);
      custom = txt;
      customName = "自定义程序";
      debugSample = null;
      loadCPU(txt, "custom");
      closeModal();
    } catch (err) {
      $("editErr").textContent = err.message;
    }
  };
};
function bits(x, n) {
  const v = Trit.encode(x, n, cpu.p.base);
  if (n > 18) return '<span class="bittext" title="' + v + '">' + v + "</span>";
  return (
    '<div class="bits ' +
    (n > 10 ? "dense" : "") +
    '" aria-label="' +
    v +
    '">' +
    [...v]
      .map(
        (c) =>
          '<span class="bit ' +
          (c === "+" || c === "1" ? "plus" : c === "-" ? "minus" : "") +
          '">' +
          (c === "-" ? "−" : c) +
          "</span>",
      )
      .join("") +
    "</div>"
  );
}
function renderCPU(scroll = true) {
  const { p, r, acc, pc, steps, halted, last } = cpu;
  const tri = p.base === 3,
    unit = tri ? "trit" : "bit",
    mode = p.width + " " + unit;
  $("cpuSubtitle").textContent =
    mode + " 字长   ·   9 个寄存器   ·   " + p.size + " 字内存   ·   溢出" + policy();
  $("cpuStatus").className = "pill " + (fault ? "err" : running || halted ? "green" : "");
  $("cpuStatus").textContent = fault
    ? "异常"
    : running
      ? "运行中"
      : halted
        ? "已停机"
        : reason || (steps ? "已暂停" : "就绪");
  $("cpuError").hidden = !fault;
  $("cpuError").textContent = fault;
  $("stepCount").textContent = pretty(steps) + " 步";
  $("step").disabled = running || halted || !!fault;
  $("back").disabled = running || !cpu.history.length;
  $("run").disabled = !!fault;
  $("run").innerHTML = icon(running ? "pause" : "play") + (running ? "暂停" : halted ? "再运行" : "运行");
  $("pcText").textContent = "PC " + pretty(pc);
  $("breakTip").textContent = stops.size
    ? "断点 " + stops.size + " 处 · 点击行号取消"
    : "点击行号设置断点";
  const prev = $("source").querySelector(".here");
  if (prev) prev.classList.remove("here");
  const line = $("line" + (halted ? last.pc : pc))?.parentNode;
  if (line) {
    line.classList.add("here");
    const pane = $("source");
    if (
      scroll &&
      (line.offsetTop < pane.scrollTop || line.offsetTop + 28 > pane.scrollTop + pane.clientHeight)
    )
      pane.scrollTop = line.offsetTop - pane.clientHeight * 0.4;
  }
  $("legend").innerHTML = tri
    ? '<span><i class="bit minus">−</i>负</span><span><i class="bit">0</i>零</span><span><i class="bit plus">+</i>正</span>'
    : "二进制补码";
  const wide = (tri ? p.width > 9 : p.width > 16) ? " wide" : "";
  $("registerTable").innerHTML =
    '<div class="regrow reg-head' +
    wide +
    '"><strong>编号</strong><div>' +
    (tri ? "平衡三进制" : "二进制") +
    " · " +
    mode +
    "</div><span>十进制</span></div>" +
    r
      .map(
        (v, i) =>
          '<div class="regrow' +
          wide +
          (last?.dst === i ? " highlight" : "") +
          '"><strong>R' +
          i +
          "</strong>" +
          bits(v, p.width) +
          "<span>" +
          v +
          "</span></div>",
      )
      .join("");
  $("acc").innerHTML =
    '<div class="acc-val ' +
    (last?.dst === "ACC" ? "changed" : "") +
    '"><strong title="双倍字长累加器">ACC</strong>' +
    bits(acc, p.width * 2) +
    "<span>" +
    acc +
    "</span></div>";
  $("flags").innerHTML = [
    ["PC", pretty(pc), "指令编号"],
    ["S", signed(cpu.s), "符号或比较结果"],
    ["OV", signed(cpu.ov), "最近一次写值的溢出方向"],
    ["累计", Number(cpu.sticky), "曾经溢出"],
    ["栈", cpu.stack.length + "/" + cpu.calls.length, "数据栈 / 返回栈"],
  ]
    .map(
      ([k, v, d]) =>
        '<span title="' +
        d +
        '">' +
        k +
        '<b class="' +
        ((k === "OV" || k === "累计") && Number(v) ? "warn" : "") +
        '">' +
        v +
        "</b></span>",
    )
    .join("");
  $("trace").innerHTML = logs.length
    ? logs
        .slice(-48)
        .reverse()
        .map(
          (l) =>
            '<div class="logrow"><time>' +
            pretty(l.step) +
            "</time><b>" +
            l.op +
            '</b><span title="' +
            l.change +
            '">' +
            l.change +
            "</span></div>",
        )
        .join("")
    : '<div class="empty">执行后显示每一步的变化</div>';
  $("traceDownload").disabled = !logs.length;
  renderOutput();
  renderMemory();
}
function renderOutput() {
  if (example === "learn_xor") {
    $("outTitle").textContent = "XOR 原生学习";
    $("outTag").textContent = "2 → 2 → 1";
    const trained = cpu.halted && cpu.out.length === 5;
    $("decision").innerHTML =
      '<div class="result"><div class="symbol ' +
      (trained ? "positive" : "neutral") +
      '">' +
      (trained ? "4/4" : "…") +
      "</div><div><h2>" +
      (trained ? "搜索完成" : cpu.halted ? "无解" : cpu.steps ? "参数搜索中" : "等待执行") +
      "</h2><small>候选编号 " +
      cpu.r[8] +
      ' · 9 个三值参数</small></div></div><div class="formula">' +
      (trained ? "输出 [ " + cpu.out.slice(1).join(", ") + " ]" : "M[0–8] 权重与偏置") +
      "</div>";
    return;
  }
  const sensor = ["decision", "sensor"].includes(example),
    digit = example === "custom" && debugSample;
  const out = cpu.out.at(-1),
    ready = sensor && out === undefined && cpu.last && ["SIGN", "JMP", "ST"].includes(cpu.last.op);
  const value = ready ? cpu.r[example === "sensor" ? 6 : 3] : out;
  $("outTitle").textContent = sensor ? "动作决策" : digit ? "网络预测" : "程序输出";
  $("outTag").textContent = ready ? "待输出" : "OUT";
  let text =
    value === undefined
      ? "等待输出"
      : sensor
        ? value > 0
          ? "执行动作"
          : value < 0
            ? "拒绝动作"
            : "暂缓决策"
        : digit
          ? "预测类别"
          : "输出值";
  let sub = sensor
    ? cpu.m[0] === 0n
      ? "证据未知"
      : cpu.m[0] < 0n
        ? "证据否决"
        : "证据支持"
    : digit
      ? debugSample
      : "OUT 指令写入";
  let html =
    '<div class="result"><div class="symbol ' +
    (!sensor || !value ? "neutral" : value > 0 ? "positive" : "negative") +
    '">' +
    (value === undefined ? "…" : sensor ? signed(value) : value) +
    "</div><div><h2>" +
    text +
    "</h2><small>" +
    escapeText(sub) +
    "</small></div></div>";
  if (sensor) {
    const m = cpu.m,
      score = m[1] * m[4] + m[2] * m[5] + m[3] * m[6];
    const expr = [0, 1, 2]
      .map((i) => {
        let t = m[i + 1] * m[4 + i];
        return i ? (t < 0 ? " − " + -t : " + " + t) : String(t);
      })
      .join("");
    html +=
      '<div class="formula">' +
      (m[0] === 1n ? expr + " = " + score : "证据门控 · 跳过打分") +
      '</div><div class="evidence">' +
      [-1, 0, 1]
        .map(
          (n, i) =>
            '<button class="minor ' +
            (m[0] === BigInt(n) ? "active" : "") +
            '" data-ev="' +
            n +
            '">' +
            ["否决", "未知", "支持"][i] +
            "</button>",
        )
        .join("") +
      "</div>";
  } else
    html +=
      '<div class="formula">' +
      (cpu.out.length ? "OUT [ " + cpu.out.slice(-10).join(", ") + " ]" : "尚未执行 OUT") +
      "</div>";
  $("decision").innerHTML = html;
}
$("decision").onclick = (e) => {
  const b = e.target.closest("[data-ev]");
  if (!b) return;
  initial[0] = b.dataset.ev;
  resetCPU();
  runCPU();
};
function renderMemory() {
  const cells = [],
    mem = cpu.m;
  $("memSize").textContent = mem.length + " 字";
  $("addr").max = mem.length - 1;
  if (document.activeElement !== $("addr")) $("addr").value = memStart;
  for (let i = memStart; i < Math.min(mem.length, memStart + 16); i++) {
    const init = Object.hasOwn(initial, i) || cpu.p.data.has(i);
    const touched = cpu.last?.store?.[0] === i || mem[i] !== BigInt(initial[i] ?? cpu.p.data.get(i) ?? 0);
    cells.push(
      '<button class="cell ' +
        (touched ? "write" : init ? "init" : "") +
        '" data-cell="' +
        i +
        '" title="M[' +
        i +
        "] = " +
        mem[i] +
        '"><small>' +
        pretty(i) +
        "</small><b>" +
        mem[i] +
        "</b></button>",
    );
  }
  $("cells").innerHTML = cells.join("");
  $("prevMem").disabled = memStart === 0;
  $("nextMem").disabled = memStart + 16 >= mem.length;
  const sensor = ["sensor", "decision"].includes(example);
  $("memFoot").innerHTML =
    "<b>初始数据</b><b>写入变化</b><span>" +
    (sensor
      ? "M[0] 证据　 M[1–3] 输入　 M[4–6] 权重　 M[7] 决策"
      : "地址 " + memStart + " – " + Math.min(mem.length - 1, memStart + 15)) +
    "</span>";
}
function moveMemory(i) {
  memStart = Math.max(0, Math.min(cpu.m.length - 1, Math.trunc(i) || 0));
  $("addr").value = memStart;
  renderMemory();
}
$("addr").onchange = (e) => moveMemory(Number(e.target.value));
$("addr").onkeydown = (e) => {
  if (e.key === "Enter") e.target.blur();
};
$("prevMem").onclick = () => moveMemory(memStart - 16);
$("nextMem").onclick = () => moveMemory(memStart + 16);
$("cells").onclick = (e) => {
  const cell = e.target.closest("[data-cell]");
  if (!cell) return;
  const i = Number(cell.dataset.cell),
    v = cpu.p.data.get(i) ?? 0n;
  modal(
    "内存 M[" + i + "]",
    '<form id="memForm"><p>当前值 ' +
      cpu.m[i] +
      "　程序初值 " +
      v +
      '<br>输入十进制整数或以 0t 开头的平衡三进制数。应用后从程序入口重新开始。</p><input aria-label="初始数据" id="memValue" required value="' +
      (initial[i] ?? v) +
      '"><p class="fail" id="memErr"></p><div class="actions"><button type="button" id="recover">恢复程序初值</button><button class="primary">应用并重置</button></div></form>',
  );
  $("memValue").select();
  $("recover").onclick = () => {
    delete initial[i];
    resetCPU();
    closeModal();
  };
  $("memForm").onsubmit = (e) => {
    e.preventDefault();
    try {
      const val = Trit.literal($("memValue").value.trim());
      Trit.encode(val, cpu.p.width, cpu.p.base);
      initial[i] = String(val);
      resetCPU();
      closeModal();
    } catch (err) {
      $("memErr").textContent = err.message;
    }
  };
};
