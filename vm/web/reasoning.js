"use strict";
const lab = {
  pane: DATA.mind ? "symbols" : "logic",
  doc: structuredClone(DATA.knowledge.parcel),
  previous: [],
  over: null,
  views: {
    logic: ["证据推理", "三值知识库", "更改证据，查看冲突、推导过程和能改变结论的条件。", drawLogic],
  },
};
const ln = Object.assign(Object.create(null), {
  credential: "凭证有效",
  seal: "封签完整",
  override: "获得特批",
  regular: "常规审核",
  release: "允许放行",
  reader: "读卡器",
  camera: "摄像头",
  audit: "复核员",
  desk: "值班台",
  badge: "持有工牌",
  hazard: "发现危险",
  waiver: "特别许可",
  review: "允许进入",
  human: "管理员",
  front: "前台",
  enabled: "允许执行",
  route: "学习结论",
  action: "最终动作",
  encoder: "感知网络",
  interlock: "联锁开关",
});
const lName = (k) => escapeText(ln[k] || k);
const lText = (v) => (v > 0 ? "真" : v < 0 ? "假" : "未知");
const lState = (v) => (v > 0 ? "yes" : v < 0 ? "no" : "wait");
const lBadge = (v, t) => `<span class="m-state ${lState(v)}">${t || lText(v)}</span>`;
const lPill = (v, t) => `<span class="m-trit ${lState(v)}">${t || signed(v)}</span>`;
const asDoc = (d) => ({ revision: 0, observations: [], ...d });
const labError = (err) => toast(err.message || String(err));
function labSwitch(key) {
  lab.pane = key;
  drawLab();
  window.scrollTo(0, 0);
}
function drawLab() {
  const active = lab.views[lab.pane];
  $("labTabs").innerHTML =
    Object.keys(lab.views).length === 1
      ? ""
      : Object.entries(lab.views)
          .map(([id, v]) => `<button data-pane="${id}" aria-pressed="${id === lab.pane}">${v[0]}</button>`)
          .join("");
  $("labTabs").hidden = !$("labTabs").innerHTML;
  $("labTabs")
    .querySelectorAll("button")
    .forEach((b) => (b.onclick = () => labSwitch(b.dataset.pane)));
  $("labTitle").textContent = active[1];
  $("labSubtitle").textContent = active[2];
  active[3]();
}
function rememberKB(d, keep = false) {
  LogicLab.graph(d);
  lab.previous.push(lab.doc);
  if (lab.previous.length > 32) lab.previous.shift();
  lab.doc = asDoc(structuredClone(d));
  lab.over = null;
  if (!keep) labSwitch("logic");
  else drawLogic();
}
function changeFact(k, s, v) {
  const d = structuredClone(asDoc(lab.doc));
  const pos = d.observations.findIndex((r) => r.name === k && r.source === s);
  if (pos >= 0 && d.observations[pos].value === v) return;
  if (pos >= 0) d.observations.splice(pos, 1);
  if (v !== null)
    d.observations.splice(pos < 0 ? d.observations.length : pos, 0, { name: k, source: s, value: v });
  d.revision++;
  rememberKB(d, true);
}
function formula(e) {
  if (typeof e === "string") return lName(e);
  const [k, v] = Object.entries(e)[0];
  if (k === "not") return "非 " + formula(v);
  return "（" + v.map(formula).join(k === "all" ? " <b>且</b> " : " <b>或</b> ") + "）";
}
function logicGraph(g, result) {
  const ranks = new Map();
  const columns = [];
  for (const name of g.order) {
    const dep = [...new Set((g.rules[name] || []).flatMap((r) => [...LogicLab.deps(r.expr)]))];
    const rank = dep.length ? 1 + Math.max(...dep.map((a) => ranks.get(a))) : 0;
    ranks.set(name, rank);
    (columns[rank] ??= []).push({ name, dep });
  }
  if (g.order.length > 18 || columns.length > 5 || columns.some((v) => v.length > 5)) {
    return (
      '<div class="m-short">' +
      g.order.map((k) => `<span>${lName(k)} ${lPill(result.values[k])}</span>`).join("") +
      "</div>"
    );
  }
  const width = Math.max(510, columns.length * 165 + 20),
    height = Math.max(260, 88 * Math.max(...columns.map((v) => v.length)));
  const colors = { yes: ["#087762", "#e3f7f0"], no: ["#b24b2c", "#fff0e9"], wait: ["#926322", "#fff5dd"] };
  const boxes = new Map();
  let paths = "",
    nodes = "";
  columns.forEach((list, i) =>
    list.forEach(({ name: k, dep }, j) => {
      const x = columns.length === 1 ? width / 2 : 75 + (i * (width - 150)) / (columns.length - 1);
      const y = (height * (j + 0.5)) / list.length;
      boxes.set(k, [x, y]);
      const t = result.trace[k],
        value = t.value,
        clash = t.state === "conflict";
      const [ink, fill] = colors[lState(value)];
      for (const a of dep) {
        const [bx, by] = boxes.get(a),
          color = colors[lState(result.values[a])][0];
        paths += `<path d="M${bx + 61} ${by} C${bx + 94} ${by} ${x - 94} ${y} ${x - 61} ${y}" stroke="${color}" fill="none" stroke-width="1.8" opacity=".64" ${result.values[a] === 0 ? 'stroke-dasharray="5 4"' : ""}/><circle cx="${x - 61}" cy="${y}" r="3.2" fill="${color}"/>`;
      }
      const caption = ln[k] || k;
      nodes += `<g transform="translate(${x - 61},${y - 29})"><title>${lName(k)} · ${lText(value)}</title>
     <rect width="122" height="58" rx="10" fill="#fff" stroke="${ink}" stroke-opacity="${k === g.doc.goal ? 1 : 0.32}" stroke-width="${k === g.doc.goal ? 2 : 1}"/>
     <rect x="10" y="13" width="30" height="32" rx="7" fill="${fill}"/>
     <text x="25" y="34" font-size="15" fill="${ink}" text-anchor="middle" font-weight="700">${signed(value)}</text>
     <text x="48" y="25" font-size="13" font-weight="600" fill="#213743">${escapeText(caption.slice(0, 5))}${caption.length > 5 ? "…" : ""}</text>
     <text x="48" y="43" font-size="11" fill="${ink}">${clash ? "证据冲突" : t.state === "missing" ? "无观测" : lText(value)}</text></g>`;
    }),
  );
  return `<svg role="img" aria-label="从输入证据到目标的有向推理图" viewBox="0 0 ${width} ${height}">${paths}${nodes}</svg>`;
}
function editKB() {
  modal(
    "编辑知识库 · TLKB4",
    `<p>定义式传递三值。添加 then 字段后，只有条件为真时才贡献指定结论。导入的文档只在本页计算。</p>
   <textarea id="kbText" spellcheck="false" aria-label="知识库 JSON"></textarea>
   <div class="fail" id="kbError" role="alert"></div><div class="m-end"><button id="kbCancel">取消</button><button class="primary" id="kbApply">验证并应用</button></div>`,
  );
  $("kbText").value = JSON.stringify(asDoc(lab.doc), null, 2);
  $("kbCancel").onclick = closeModal;
  $("kbApply").onclick = () => {
    try {
      rememberKB(JSON.parse($("kbText").value));
      closeModal();
    } catch (e) {
      $("kbError").textContent = e.message;
    }
  };
}
function newFact() {
  modal(
    "添加或更新证据",
    `<form id="kbFact">
 <label>输入项 <select id="kbInput">${lab.doc.inputs.map((k) => `<option value="${escapeText(k)}">${lName(k)}</option>`).join("")}</select></label>
 <input id="kbSource" required placeholder="来源名称，例如 复核组" maxlength="64" aria-label="来源名称">
 <div class="m-flex"><label>真值 <select id="kbValue"><option value="1">+1 真</option><option value="0">0 未知</option><option value="-1">−1 假</option></select></label>
 <button class="primary" type="submit">保存证据</button></div><p>同一输入下的同名来源会被更新。</p><div class="fail" id="kbError"></div></form>`,
  );
  $("kbFact").onsubmit = (e) => {
    e.preventDefault();
    try {
      changeFact($("kbInput").value, $("kbSource").value.trim(), Number($("kbValue").value));
      closeModal();
    } catch (err) {
      $("kbError").textContent = err.message;
    }
  };
}
function snapKB() {
  const d = structuredClone(asDoc(lab.doc));
  if (lab.over) {
    d.observations = d.observations.filter((a) => a.name !== lab.over.key);
    d.observations.push({ name: lab.over.key, source: "intervention", value: lab.over.v });
  }
  return d;
}
function drawLogic() {
  const g = LogicLab.graph(lab.doc),
    orig = LogicLab.reason(g),
    scenario = lab.over;
  const result = scenario ? LogicLab.reason(g, { [scenario.key]: scenario.v }) : orig;
  const changes = LogicLab.alternatives(g);
  const rows = lab.doc.inputs.flatMap((k) =>
    g.facts[k].length ? g.facts[k] : [{ name: k, source: null, value: 0 }],
  );
  const target = lName(lab.doc.goal),
    v = result.value;
  const proof = g.order
    .filter((k) => g.rules[k])
    .flatMap((k) =>
      g.rules[k].map((r, i) => {
        const rr = result.trace[k].reasons[i];
        return `<div class="m-rule"><code>${escapeText(r.id)}</code><div>${formula(r.expr)} <span class="m-arrow">→</span> ${lName(k)}${"then" in r ? " 为" + lText(r.then) : ""}</div><span>条件 ${lBadge(rr.guard)}</span><span>贡献 ${lPill(rr.value)}</span></div>`;
      }),
    )
    .join("");
  const cl = result.clashes;
  $("labMain").innerHTML = `
 <div class="m-bar card"><div class="m-ops"><label class="field">场景 <select id="kbCase"><option value="">当前知识库</option><option value="parcel">包裹放行</option><option value="review">门禁复核</option></select></label>
 <button class="minor" id="kbEdit">${icon("pen")} 编辑规则</button>
 <button class="minor" id="kbBack" ${lab.previous.length ? "" : "disabled"}>${icon("back")} 撤销</button></div>
 <div class="m-ops"><button id="kbImport" class="minor">${icon("folder")} 导入</button><input type="file" id="kbFile" accept=".json" hidden>
 <button id="kbSave" class="minor">${icon("save")} 保存 JSON</button>
 <button class="primary" id="kbCPU">${icon("chip")} 送入处理器</button></div></div>
 ${scenario ? `<div class="m-banner"><span>假设“${lName(scenario.key)}”为${lText(scenario.v)}。原始证据未改动，处理器和导出使用当前假设。</span><button id="kbRestore" class="minor">退出试算</button></div>` : ""}
 <div class="m-logic">
 <article class="card"><div class="card-head"><span class="heading">${icon("grid")}输入证据</span><button id="kbAdd" class="minor">＋ 来源</button></div>
 <div class="m-inputs">${rows
   .map(
     (
       { name: k, source: s, value: w },
       i,
     ) => `<div class="m-fact"><div><b>${lName(k)}</b><small>${s === null ? "未观测" : lName(s)}</small></div>
 <div class="m-choices">${[-1, 0, 1].map((t) => `<button title="${lName(k)} · ${s ? lName(s) : "手动"} · ${lText(t)}" class="${lState(t)}" data-row="${i}" data-val="${t}" aria-pressed="${s !== null && t === w}">${lText(t)}</button>`).join("")}</div>
 <button class="icon-btn" title="撤回该来源" aria-label="撤回 ${s ? lName(s) : "来源"}" data-remove="${i}" ${s ? "" : "disabled"}>${icon("x")}</button></div>`,
   )
   .join("")}</div>
 <p class="note">同一事实可以有多个来源。点击 × 撤回一条证据。</p></article>
 <article class="card"><div class="card-head"><span class="heading">${icon("network")}推理路径</span><span class="tag">${g.order.length} 个节点</span></div>
 <div class="m-graph">${logicGraph(g, result)}</div><div class="m-explanation">${cl.length ? `<b>存在冲突</b> ${cl.map(lName).join("、")}同时得到肯定和否定，合并为未知。` : "没有相互矛盾的证据。未知可能来自缺项、未知输入或尚未触发的规则。"}</div></article>
 <aside class="m-stack">
 <div class="m-outcome ${lState(v)}" aria-live="polite"><span>推理结论 · ${target}</span><div>${lPill(v)} <strong>${v > 0 ? "成立" : v < 0 ? "不成立" : "暂缓判断"}</strong></div>
 <small>${scenario ? "原结论为" + lText(orig.value) : "目标 " + escapeText(lab.doc.goal) + " · 修订 " + (lab.doc.revision || 0)}</small></div>
 <article class="card"><div class="card-head"><span class="heading">${icon("shuffle")}改变结论的条件</span></div>
 <div class="m-what">${changes.map(({ key, v, answer }, i) => `<button data-what="${i}">${lName(key)}为${lText(v)}<span>→ ${lBadge(answer)}</span></button>`).join("") || '<p class="note">单独改变任何一个输入都不会改变当前结论。</p>'}</div>
 <p class="note">选择一行，临时替换该输入的所有来源。</p></article></aside>
 </div>
 <article class="card m-top"><div class="card-head"><span class="heading">${icon("code")}逐条推导</span><span class="tag">${lab.doc.rules.length} 条规则</span></div>
 <div class="m-rulelist">${proof || '<p class="note">目标来自直接观测。</p>'}</div>
 <p class="note">且取较小值，或取较大值，非取相反数。带有“为真”或“为假”的规则只在条件为真时生效。0 表示没有确定结论。</p></article>`;
  $("kbCase").onchange = (e) => {
    if (e.target.value) rememberKB(DATA.knowledge[e.target.value]);
  };
  $("kbEdit").onclick = editKB;
  $("kbAdd").onclick = newFact;
  $("kbBack").onclick = () => {
    lab.doc = lab.previous.pop();
    lab.over = null;
    drawLogic();
  };
  $("kbImport").onclick = () => $("kbFile").click();
  $("kbFile").onchange = async (e) => {
    const f = e.target.files[0];
    if (f)
      try {
        if (f.size > 2e6) throw new Error("文件超过 2 MB，请使用命令行版");
        rememberKB(JSON.parse(await f.text()));
      } catch (err) {
        labError(err);
      } finally {
        e.target.value = "";
      }
  };
  $("kbSave").onclick = () =>
    saveFile("TritLab-KB.json", JSON.stringify(snapKB(), null, 2), "application/json");
  $("kbCPU").onclick = () => {
    try {
      const a = LogicLab.compile(LogicLab.graph(snapKB()));
      for (const base of [2, 3]) {
        const vm = new Trit.Machine(Trit.assemble(a.text, base)).run();
        if (Number(vm.out[0]) !== v) throw new Error("推理与虚拟机结果不一致");
      }
      openCPU(a.text, "推理 · " + lab.doc.goal);
    } catch (e) {
      labError(e);
    }
  };
  all("[data-row][data-val]").forEach(
    (b) =>
      (b.onclick = () => {
        const r = rows[b.dataset.row];
        changeFact(r.name, r.source || "manual", Number(b.dataset.val));
      }),
  );
  all("[data-remove]").forEach(
    (b) =>
      (b.onclick = () => {
        const r = rows[b.dataset.remove];
        changeFact(r.name, r.source, null);
      }),
  );
  all("[data-what]").forEach(
    (b) =>
      (b.onclick = () => {
        lab.over = changes[b.dataset.what];
        drawLogic();
      }),
  );
  if ($("kbRestore"))
    $("kbRestore").onclick = () => {
      lab.over = null;
      drawLogic();
    };
}
