"use strict";
function lessonScores(evidence, gate) {
  const data = MD.replay;
  let correct = 0,
    wrong = 0,
    defer = 0;
  for (let i = 0; i < data.near.length; i++) {
    const action = Math.min(gate, data.accepted[i] ? evidence[data.near[i]].state : 0);
    if (!action) defer++;
    else if (action === data.target[i]) correct++;
    else wrong++;
  }
  return { correct, wrong, defer, utility: (correct - 2 * wrong) / data.near.length };
}
function lessonDownload() {
  const events = historyEvents();
  saveFile(
    "TritLab-lesson.json",
    JSON.stringify({ format: "TLTE5", book, fingerprint: MD.fingerprint, events }, null, 2),
    "application/json",
  );
}
function restoreLesson(file) {
  if (
    !file ||
    file.format !== "TLTE5" ||
    file.fingerprint !== MD.fingerprint ||
    !file.book ||
    Object.keys(book).some((k) => JSON.stringify(file.book[k]) !== JSON.stringify(book[k])) ||
    !file.events ||
    typeof file.events !== "object" ||
    Array.isArray(file.events)
  )
    throw new Error("请选择匹配 101 号 T3 符号表的 TLTE5 会话");
  const events = Object.entries(file.events);
  for (const [key, pair] of events) {
    if (
      !/^[-.\p{L}\p{N}_]{1,64}$/u.test(key) ||
      !Array.isArray(pair) ||
      pair.length !== 2 ||
      !Number.isInteger(pair[0]) ||
      pair[0] < 0 ||
      pair[0] >= book.vectors.length ||
      ![-1, 1].includes(pair[1])
    )
      throw new Error("事件编号、符号或反馈值不合法");
  }
  function prefix(order) {
    let count = 0;
    for (const n of order) {
      const value = file.events["pool-" + n];
      if (!value || value[0] !== MD.replay.train_idx[n] || value[1] !== MD.replay.feedback[n]) break;
      count++;
    }
    return count;
  }
  const a = prefix(MD.replay.symbol_queue),
    u = prefix(MD.replay.query_order);
  mind.active = a > u;
  mind.budget = Math.max(a, u);
  mind.gate = 1;
  const read = new Set(
    trainingOrder()
      .slice(0, mind.budget)
      .map((n) => "pool-" + n),
  );
  mind.manual = events.filter(([k]) => !read.has(k)).map(([k, [i, v]]) => [i, v, k]);
  drawLesson();
  toast("已载入 " + events.length + " 条反馈。联锁恢复为通过。");
}
function drawLesson() {
  const o = readObservation(),
    ev = o.evidence,
    i = mind.inspect,
    row = ev[i];
  const stats = lessonScores(ev, mind.gate),
    count = ev.filter((r) => r.state).length;
  const last = Object.entries(historyEvents())
    .slice(-7)
    .reverse()
    .map(([key, [id, v]]) => [id, v, /^pool-\d+$/.test(key) ? Number(key.slice(5)) : undefined]);
  const confidence = (row.good + 1) / (row.good + row.bad + 2);
  $("labMain").innerHTML = `
 <div class="m-bar card"><div class="m-ops"><label class="field">选样方式
 <select id="lOrder"><option value="random">均匀随机</option><option value="active">按符号主动选样</option></select></label>
 <label class="field">联锁输入 <select id="lGate"><option value="1">+1 通过</option><option value="0">0 未知</option><option value="-1">−1 否决</option></select></label></div>
 <div class="m-ops"><button class="minor" id="lReset">${icon("reset")} 从零开始</button>
 <button id="lExport" class="minor">${icon("save")} 导出会话</button>
 <button class="primary" id="lNext" ${mind.budget >= 512 ? "disabled" : ""}>${icon("step")} 学习下一条</button></div></div>
 <div class="m-learn-layout">
 <div class="m-stack">
 <article class="card"><div class="card-head"><span class="heading">${icon("history")}回放训练反馈</span><span class="tag">T3 · 种子 101</span></div>
 <div class="m-pad"><div class="m-flex"><div><strong class="m-big">${mind.budget}</strong> / 512 次${mind.manual.length ? `　另有 ${mind.manual.length} 次手动反馈` : ""}</div><span>已生成 <b>${count}</b> 条方向规则</span></div>
 <input type="range" id="lBudget" min="0" max="512" value="${mind.budget}" aria-label="反馈次数">
 <div class="m-budget">${MD.budget.map((b) => `<button class="minor" data-budget="${b}" aria-pressed="${mind.budget === b}">${b}</button>`).join("")}</div>
 <div class="m-about plain">前缀回放只使用训练池结果。每个符号累计 A、B 反馈，后验概率严格超过 2/3 时才生成方向规则。</div>
 <div class="m-chipgrid">${ev.map((r, j) => `<button data-book="${j}" aria-pressed="${i === j}" class="${lState(r.state)}"><span>${sid(j)}</span><b>${symValue(r.state)}</b></button>`).join("")}</div>
 </div></article>
 <article class="card"><div class="card-head"><span class="heading">${icon("chart")}当前策略 · 1,797 张测试图</span><span class="tag">允许暂缓</span></div>
 <div class="m-statgrid">${[
   ["正确", stats.correct],
   ["错误", stats.wrong],
   ["暂缓", stats.defer],
   ["每图净收益", stats.utility.toFixed(3)],
 ]
   .map(([k, v]) => `<div><small>${k}</small><b>${v}</b></div>`)
   .join("")}</div>
 <div class="m-meter"><span style="width:${pct(stats.correct / 1797)}"></span><span style="width:${pct(stats.wrong / 1797)}"></span></div>
 <p class="note">正确 +1，错误 −2，暂缓 0。任务把 ${MD.positive.join("、")} 映射到 A，其余数字映射到 B。网络只得到已查询的二元结果。本页单次回放与多轮实验统计相互独立。</p></article>
 </div>
 <div class="m-stack">
 <article class="card"><div class="card-head"><span class="heading">${tagSymbol(i)} 反馈与修订</span>${lBadge(row.state, actionName(row.state))}</div>
 <div class="m-pad"><div class="m-examples">${exampleImages(i)
   .map((x) => picture(x, 66, false))
   .join("")}</div>
 <div class="m-flex m-caption"><span>选择 A 的概率</span><b>${pct(confidence, 1)}</b></div>
 <div class="m-prob"><i style="left:${pct(confidence)}"></i></div><div class="m-flex m-legend"><span>选择 B</span><span>证据不足</span><span>选择 A</span></div>
 <div class="m-vote"><button id="lB">B 反馈　${row.bad} ＋</button><button id="lA">A 反馈　${row.good} ＋</button></div>
 <div class="m-flex m-caption"><span>仅改动本次会话</span><button class="minor" id="lUndo" ${mind.manual.length ? "" : "disabled"}>撤回最近一次教学</button></div>
 <p class="m-about plain">概率 = (A 次数 + 1) / (总次数 + 2)。决定是否采用该符号还要通过相似度阈值。联锁输入与学习结论取最小值。</p>
 <button class="m-wide" id="lBack">${icon("network")} 查看${mind.custom ? "手写图" : "图像 #" + mind.row}的当前动作</button>
 </div></article>
 <article class="card"><div class="card-head"><span class="heading">最近反馈</span><span class="tag">新 → 旧</span></div>
 <div class="m-ledger">${last.map(([j, y, n]) => `<button data-book="${j}">${n === undefined ? "手动教学" : "训练池 #" + n}<span>${sid(j)}</span>${lBadge(y, symValue(y))}</button>`).join("") || '<p class="note">尚无反馈，点击“学习下一条”开始。</p>'}</div></article>
 </div></div>`;
  $("lOrder").value = mind.active ? "active" : "random";
  $("lGate").value = mind.gate;
  $("lExport").insertAdjacentHTML(
    "beforebegin",
    '<button class="minor" id="lLoad">' +
      icon("folder") +
      ' 导入</button><input type="file" id="lFile" accept=".json" hidden>',
  );
  $("lLoad").onclick = () => $("lFile").click();
  $("lFile").onchange = async (e) => {
    const f = e.target.files[0];
    if (!f) return;
    try {
      if (f.size > 2e6) throw new Error("请用命令行加载超过 2 MB 的会话");
      restoreLesson(JSON.parse(await f.text()));
    } catch (err) {
      labError(err);
    } finally {
      e.target.value = "";
    }
  };
  const set = (b) => {
    mind.budget = b;
    drawLesson();
  };
  $("lOrder").onchange = (e) => {
    mind.active = e.target.value === "active";
    drawLesson();
  };
  $("lGate").onchange = (e) => {
    mind.gate = Number(e.target.value);
    drawLesson();
  };
  $("lNext").onclick = () => {
    mind.inspect = MD.replay.train_idx[trainingOrder()[mind.budget]];
    set(Math.min(512, mind.budget + 1));
  };
  $("lReset").onclick = () => {
    mind.manual = [];
    mind.gate = 1;
    set(0);
  };
  $("lBudget").onchange = (e) => set(Number(e.target.value));
  $("lBudget").oninput = (e) => {
    document.querySelector(".m-big").textContent = e.target.value;
  };
  all("[data-budget]").forEach((b) => (b.onclick = () => set(Number(b.dataset.budget))));
  all("[data-book]").forEach(
    (b) =>
      (b.onclick = () => {
        mind.inspect = Number(b.dataset.book);
        drawLesson();
      }),
  );
  for (const y of [-1, 1])
    $(y === 1 ? "lA" : "lB").onclick = () => {
      let k = mind.manual.length;
      const ids = historyEvents();
      while (Object.hasOwn(ids, "manual-" + k)) k++;
      mind.manual.push([i, y, "manual-" + k]);
      drawLesson();
    };
  $("lUndo").onclick = () => {
    mind.manual.pop();
    drawLesson();
  };
  $("lExport").onclick = lessonDownload;
  $("lBack").onclick = () => {
    mind.inspect = o.match.id;
    labSwitch("symbols");
  };
}
lab.views.learn = [
  "反馈学习",
  "从反馈中学习规则",
  "按训练顺序回放，或手动增加正反例。规则会随证据的积累和撤回而更新。",
  drawLesson,
];
