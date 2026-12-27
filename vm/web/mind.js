"use strict";
const MD = DATA.mind,
  sy = SymbolsLab;
const poolBytes = Uint8Array.from(atob(MD.pool), (x) => x.charCodeAt(0));
const mind = {
  custom: null,
  row: 8,
  inspect: 23,
  budget: 128,
  active: false,
  gate: 1,
  manual: [],
  rebuilt: null,
  filter: "all",
  busy: false,
};
const book = MD.book,
  sid = sy.key;
const imgRow = (i) => Array.from(digitBytes.slice(i * 65, i * 65 + 64));
const trainRow = (i) => Array.from(poolBytes.slice(i * 64, i * 64 + 64));
const exampleImages = (i) => book.examples[i].map((j) => trainRow(j));
const inNew = (i) => i >= book.first;
const tagSymbol = (i) => `<span class="m-serial ${inNew(i) ? "fresh" : ""}">${sid(i)}</span>`;
const actionName = (s) => (s === 1 ? "选择 A" : s === -1 ? "选择 B" : "暂缓");
const symValue = (s) => (s === 1 ? "A" : s === -1 ? "B" : "待定");
const trainingOrder = () => (mind.active ? MD.replay.symbol_queue : MD.replay.query_order);
function historyEvents() {
  const events = Object.create(null);
  for (const n of trainingOrder().slice(0, mind.budget))
    events["pool-" + n] = [MD.replay.train_idx[n], MD.replay.feedback[n]];
  for (const [i, v, key] of mind.manual) events[key] = [i, v];
  return events;
}
function records() {
  return Object.values(historyEvents());
}
function readObservation() {
  const image = mind.custom || imgRow(mind.row);
  const h = infer(MD.model, image).layers[1],
    match = sy.recognize(h, book);
  const before = sy.recognize(h, MD.initial);
  const evidence = sy.evidence(book.vectors.length, records());
  const kb = sy.rules(evidence, match, mind.gate);
  const result = LogicLab.reason(LogicLab.graph(kb));
  return { image, h, match, before, evidence, kb, result };
}
function picture(px, size = 80, dark = true) {
  let parts = "";
  for (let i = 0; i < 64; i++) {
    const intensity = px[i] / 16;
    parts += `<rect x="${(i % 8) * 10 + 0.45}" y="${Math.floor(i / 8) * 10 + 0.45}" width="9.1" height="9.1" rx="1.6" opacity="${0.055 + 0.945 * intensity}"/>`;
  }
  return `<svg class="m-pixels" role="img" aria-label="8 乘 8 灰度手写图" width="${size}" height="${size}" viewBox="0 0 80 80" fill="${dark ? "#8cebd8" : "#204052"}">${parts}</svg>`;
}
function activations(values, max) {
  return `<div class="m-heat">${values.map((v, j) => `<span title="单元 ${j + 1} · ${v}" style="background:rgba(${v < 0 ? "201,87,56" : "0,134,114"},${0.06 + Math.min(1, Math.abs(v) / max) * 0.9})"></span>`).join("")}</div>`;
}
function detailCard(i, evidence) {
  const e = evidence[i];
  return `<article class="card m-focus"><div class="card-head"><span class="heading">${tagSymbol(i)} 记忆内容</span><span class="tag">${inNew(i) ? "新增" : "初始"}</span></div>
 <div class="m-pad">
 <div class="m-examples">${exampleImages(i)
   .map((row) => picture(row, 70, false))
   .join("")}</div>
 <div class="m-flex m-caption"><span>最接近原型的训练图</span><span>共 ${book.counts[i]} 张</span></div>
 <div class="m-pair"><span>接纳阈值</span><b>${(book.cuts[i] / 1024).toFixed(3)}</b></div>
 <div class="m-pair"><span>反馈计数</span><b>A × ${e.good}　B × ${e.bad}</b></div>
 <div class="m-pair"><span>当前规则</span>${lBadge(e.state, actionName(e.state))}</div>
 <button id="mTeach" class="m-wide">${icon("pen")} 调整这个符号的反馈</button></div></article>`;
}
function selectPicture(j) {
  if (!Number.isInteger(j) || j < 0 || j >= 1797) {
    toast("请选择 0 至 1796 之间的样本");
    return;
  }
  mind.custom = null;
  mind.row = j;
  mind.filter = "all";
  mind.inspect = readObservation().match.id;
  drawSymbols();
}
function sendAgent(o) {
  const text = sy.lower(
    MD.asm,
    MD.table,
    o.image,
    o.evidence.map((v) => v.state),
    mind.gate,
  );
  const expected = [o.match.id + 1, Number(o.match.ok), o.result.value];
  try {
    for (const radix of [3, 2]) {
      const vm = new Trit.Machine(Trit.assemble(text, radix)).run(2000);
      if (vm.sticky || String(vm.out) !== String(expected)) throw new Error("程序输出与规则推理不一致");
    }
    openCPU(text, "符号智能体 · " + (mind.custom ? "手绘" : "#" + mind.row));
    toast("OUT 依次为最近编号、接纳标志和动作。点击运行查看结果。");
  } catch (e) {
    labError(e);
  }
}
async function rebuildBook() {
  if (mind.busy) return;
  mind.busy = true;
  try {
    const h = [];
    for (let i = 0; i < 1200; i++) {
      if (i % 120 === 0) {
        if ($("mBuild")) $("mBuild").textContent = "编码 " + i + " / 1200";
        await new Promise((r) => setTimeout(r, 0));
      }
      h.push(infer(MD.model, trainRow(i)).layers[1]);
    }
    const fresh = sy.rebuild(h);
    for (const k of ["initial", "book"])
      for (const field of ["vectors", "cuts", "counts", "examples", "first"]) {
        if (JSON.stringify(fresh[k][field]) !== JSON.stringify(MD[k][field]))
          throw new Error("重建结果与预存字典不一致，字段 " + field);
      }
    if (h.some((v, i) => sy.recognize(v, fresh.book).id !== MD.replay.train_idx[i]))
      throw new Error("训练流符号分配不一致");
    Object.assign(book, fresh.book);
    mind.rebuilt = fresh.rejected;
    toast("重建完成。两轮的方向、阈值、计数和示例全部吻合。");
  } catch (e) {
    labError(e);
  } finally {
    mind.busy = false;
    if (lab.pane === "symbols") drawSymbols();
  }
}
function drawSymbols() {
  const o = readObservation(),
    id = o.match.id,
    e = o.evidence[id],
    v = o.result.value;
  const label = digitBytes[65 * mind.row + 64];
  const nearest = book.vectors
    .map((w, i) => ({ i, sim: sy.dot(o.h, w) / (1024 * Math.sqrt(sy.dot(o.h, o.h) || 1)) }))
    .sort((a, b) => b.sim - a.sim)
    .slice(0, 4);
  const fresh = book.vectors.length - book.first;
  const filter = book.vectors
    .map((_, i) => i)
    .filter((i) => mind.filter === "all" || inNew(i) === (mind.filter === "new"));
  $("labMain").innerHTML = `
 <div class="m-bar card"><div class="m-ops">
 <label class="field">测试图 <input id="mRow" type="number" min="0" max="1796" value="${mind.custom ? "" : mind.row}" placeholder="手绘"></label>
 <div class="m-arrows"><button class="minor" id="mPrev" aria-label="上一张">${icon("left")}</button><button class="minor" id="mNext" aria-label="下一张">${icon("right")}</button></div>
 <select id="mFind" aria-label="寻找样本"><option value="">选择示例</option><option value="unseen">另一张 8 或 9</option><option value="old">预训练类别</option><option value="rejected">未通过阈值</option><option value="defer">符号证据不足</option></select>
 </div><div class="m-ops">
 <button id="mSketch" class="minor">${icon("pen")} 手写输入</button><button id="mBuild" class="minor" ${mind.busy ? "disabled" : ""}>${icon("reset")} ${mind.rebuilt ? "再次重建" : "本地重建符号表"}</button>
 <button id="mCPU" class="primary">${icon("chip")} 送入处理器</button>
 </div></div>
 <div class="m-stage card">
 <div class="m-picture"><span class="m-step">01　输入图像</span>
 <div class="m-pic-inner">${picture(o.image, 143)}
 <div><strong>${mind.custom ? "自定义手写图" : "样本 #" + pretty(mind.row, 4)}</strong><small>${mind.custom ? "无标签 · 来自手写画板" : "核对标签 " + label + " · " + (label >= 8 ? "未参与预训练" : "预训练类别")}</small></div></div></div>
 <div class="m-eye"><span class="m-step">02　隐藏层</span><h3>32 维激活</h3>
 ${activations(o.h, 16)}
 <div class="m-flex m-caption"><span><i class="m-dot neg"></i>负值</span><span><i class="m-dot"></i>正值</span></div>
 <p>64 → 64 → 32 · T3</p></div>
 <div class="m-sim"><span class="m-step">03　原型匹配</span>
 <div class="m-flex"><h3>最相近的符号</h3>${lBadge(o.match.ok ? 1 : 0, o.match.ok ? "已接纳" : "未接纳")}</div>
 <div class="m-rank">${nearest.map(({ i, sim }) => `<button data-inspect="${i}" class="m-rankrow ${i === id ? "won" : ""}">${sid(i)}<span><i style="width:${Math.max(0, Math.min(100, sim * 100))}%"></i></span><b>${sim.toFixed(3)}</b></button>`).join("")}</div>
 <p>相似度 ${o.match.score.toFixed(3)} ${o.match.ok ? "≥" : "<"} 阈值 ${o.match.cut.toFixed(3)}</p></div>
 <div class="m-answer"><span class="m-step">04　规则决策</span><div class="m-verdict">${lPill(v)}<strong>${actionName(v)}</strong></div>
 <div class="m-brief">${!o.match.ok ? "最相近原型未通过阈值。" : sid(id) + " 获得 " + e.good + " 次 A 和 " + e.bad + " 次 B。"} ${mind.gate === 1 ? (!v && o.match.ok ? "证据不足，保留未知。" : "") : "联锁输入为 " + signed(mind.gate) + "。"}</div>
 <div class="m-flex"><span>${mind.budget} 次回放${mind.manual.length ? " + " + mind.manual.length + " 次教学" : ""}</span><button id="mRules" class="minor">看推理 ${icon("right")}</button></div>
 </div></div>
 <div class="m-change"><span><b>扩充前</b> ${sid(o.before.id)} · ${o.before.score.toFixed(3)} · ${o.before.ok ? "已接纳" : "拒识"}</span>
 <span class="m-arrow">→</span><span><b>扩充后</b> ${sid(id)} · ${o.match.score.toFixed(3)} · ${o.match.ok ? "已接纳" : "拒识"}</span>
 <span class="m-right">网络只看像素，标签用于核对。A / B 为本轮任务的两种选择。</span></div>
 <div class="m-gallery-layout"><article class="card"><div class="card-head"><span class="heading">${icon("grid")}符号库 <span class="tag">${book.first} → ${book.vectors.length}</span></span>
 <div class="m-ops"><select id="mFilter" aria-label="筛选符号"><option value="all">全部符号</option><option value="new">仅新增的 ${fresh} 个</option><option value="old">仅初始的 ${book.first} 个</option></select></div></div>
 <div class="m-about">${mind.rebuilt ? `<b>本地重建通过</b>　混合流中 ${mind.rebuilt} 个样本未被旧表接纳。` : "先看 480 张旧类图像，再加入 720 张混合图像。"} <span>蓝色标记代表新增符号，点击可查看样本。</span></div>
 <div class="m-gallery">${filter.map((i) => `<button data-inspect="${i}" class="m-proto ${inNew(i) ? "fresh" : ""}" aria-pressed="${i === mind.inspect}" title="${sid(i)} · ${book.counts[i]} 张">${picture(exampleImages(i)[0], 40, false)}<span>${sid(i)}</span></button>`).join("")}</div>
 </article><div id="mDetail">${detailCard(mind.inspect, o.evidence)}</div></div>
 <p class="note">图中展示每组最接近中心的一张训练样本。符号是隐藏层中相似的图像组，一个数字可能分散在多个组中，同一个组也可能包含不同数字。</p>`;
  $("mRow").onchange = (e) => selectPicture(e.target.valueAsNumber);
  $("mPrev").onclick = () => selectPicture((mind.row + 1796) % 1797);
  $("mNext").onclick = () => selectPicture((mind.row + 1) % 1797);
  $("mFind").onchange = (b) => {
    const kind = b.target.value;
    if (!kind) return;
    for (let step = 1; step <= 1797; step++) {
      const j = (mind.row + step) % 1797,
        known = digitBytes[65 * j + 64] < 8;
      if (
        {
          unseen: !known,
          old: known,
          rejected: !MD.replay.accepted[j],
          defer: MD.replay.accepted[j] && !o.evidence[MD.replay.near[j]].state,
        }[kind]
      )
        return selectPicture(j);
    }
    toast("当前反馈下没有这种样本");
    b.target.value = "";
  };
  $("mCPU").onclick = () => sendAgent(o);
  $("mSketch").onclick = () => {
    pixels = o.image.slice();
    trueLabel = null;
    location.hash = "digits";
    toast("编辑画布，点击“匹配符号”回到认知实验室。");
  };
  $("mRules").onclick = () => rememberKB(o.kb);
  $("mBuild").onclick = rebuildBook;
  $("mFilter").value = mind.filter;
  $("mFilter").onchange = (e) => {
    mind.filter = e.target.value;
    drawSymbols();
  };
  const attach = () => {
    $("mTeach").onclick = () => labSwitch("learn");
  };
  all("[data-inspect]").forEach(
    (b) =>
      (b.onclick = () => {
        mind.inspect = Number(b.dataset.inspect);
        all(".m-proto").forEach((p) =>
          p.setAttribute("aria-pressed", p.dataset.inspect === b.dataset.inspect),
        );
        $("mDetail").innerHTML = detailCard(mind.inspect, o.evidence);
        attach();
        if (innerWidth < 870) $("mDetail").scrollIntoView({ block: "nearest" });
      }),
  );
  attach();
}
$("toVM").insertAdjacentHTML("beforebegin", '<button id="toMind">' + icon("network") + "匹配符号</button>");
$("toMind").onclick = () => {
  mind.custom = Array.from(pixels);
  mind.inspect = readObservation().match.id;
  lab.pane = "symbols";
  location.hash = "mind";
};
lab.views.symbols = [
  "符号发现",
  "从图像到符号",
  "选一张手写图，沿着隐藏层、符号和规则追踪网络的选择。",
  drawSymbols,
];
