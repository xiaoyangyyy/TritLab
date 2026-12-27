"use strict";
const panel = { kind: "t3", metric: 0, head: "symbols", right: "fp32", other: "symbols", subset: "held" };
const kit = { fp32: "FP32", b1: "B1", tw: "TW", t3: "T3" };
const headNames = {
  head: "线性头",
  mlp: "非线性头",
  finetune: "全网微调",
  knn: "5 近邻",
  static: "冻结旧符号",
  symbols: "扩充符号",
  joint: "等量重聚类",
  equal24: "固定 24 组",
  guarded: "相似度门控",
  query_symbols: "主动符号",
  query_head: "主动线性头",
  shared_knn: "同主动队列 · 近邻",
  shared_head: "同主动队列 · 线性头",
  frozen_symbols: "停止更新 · 符号",
  frozen_head: "停止更新 · 线性头",
};
const metricNames = [
  "全覆盖准确率",
  "新类准确率",
  "旧类准确率",
  "固定 80% 净收益",
  "自然阈值净收益",
  "自然阈值行动率",
];
const partRows = (k) => MD.runs.filter((r) => r.kind === k);
const avg = (v) => v.reduce((p, x) => p + x, 0) / v.length;
const at = (k, h, i) => partRows(k).map((r) => r.action[h][i]);
const isRate = (i) => ![3, 4].includes(i);
const readScore = (v, i) => (isRate(i) ? pct(v) : v.toFixed(4));
function pairInterval(x, y) {
  const z = x.map((v, i) => v - y[i]),
    m = avg(z),
    sd = Math.sqrt(z.reduce((s, v) => s + (v - m) ** 2, 0) / (z.length - 1));
  const half = (sd * 2.093024054) / Math.sqrt(z.length);
  return {
    m,
    lo: m - half,
    hi: m + half,
    wins: z.filter((v) => v > 0).length,
    ties: z.filter((v) => !v).length,
  };
}
function choices(object, selected) {
  return Object.entries(object)
    .map(
      ([key, label]) =>
        `<option value="${key}" ${String(selected) === key ? "selected" : ""}>${label}</option>`,
    )
    .join("");
}
function curveChart() {
  const sets = [
    ["fp32", "symbols", "#2d70bd"],
    ["t3", "symbols", "#008671"],
    ["t3", "query_symbols", "#8d56c2"],
    ["fp32", "knn", "#d4832b"],
    ["fp32", "head", "#798794"],
  ];
  const x = (i) => 48 + i * 83,
    y = (v) => 17 + (1 - v) * 401;
  const axes = [0.5, 0.6, 0.7, 0.8, 0.9, 1]
    .map(
      (v) =>
        `<line x1="46" x2="638" y1="${y(v)}" y2="${y(v)}" stroke="#e0e7ed"/><text x="37" text-anchor="end" y="${y(v) + 4}">${pct(v, 0)}</text>`,
    )
    .join("");
  const values = MD.budget
    .map((b, i) => `<text x="${x(i)}" text-anchor="middle" y="246">${b}</text>`)
    .join("");
  const lines = sets
    .map(([k, h, color]) => {
      const arr = MD.curve[k][h];
      return `<polyline points="${arr.map((v, i) => [x(i), y(v)].join(",")).join(" ")}" stroke="${color}" stroke-width="2.4" stroke-linejoin="round" fill="none" ${h === "query_symbols" ? 'stroke-dasharray="6,3"' : ""}/>${arr.map((v, i) => `<circle cx="${x(i)}" cy="${y(v)}" r="3.7" fill="${color}" stroke="white" stroke-width="1"><title>${kit[k]} · ${headNames[h]} · ${MD.budget[i]} 次 · ${pct(v)}</title></circle>`).join("")}`;
    })
    .join("");
  return `<div class="m-linelegend">${sets.map(([k, h, c]) => `<span><i style="background:${c}"></i>${kit[k]} ${headNames[h]}</span>`).join("")}</div>
 <svg class="m-curve" viewBox="0 0 660 260" role="img" aria-label="各方法随反馈预算变化的准确率">${axes}${values}${lines}</svg>`;
}
function drawStudy() {
  const p = panel,
    i = p.metric;
  const available = (k) =>
    Object.fromEntries(Object.entries(headNames).filter(([h]) => partRows(k)[0].action[h]));
  if (!available(p.kind)[p.head]) p.head = "symbols";
  if (!available(p.right)[p.other]) p.other = "symbols";
  const a = at(p.kind, p.head, i),
    b = at(p.right, p.other, i);
  const diff = pairInterval(a, b);
  const format = (v) => {
    const z = v * (isRate(i) ? 100 : 1);
    return (z > 0 ? "+" : "") + z.toFixed(isRate(i) ? 2 : 4);
  };
  const logic = {
    hidden_nn: "隐藏向量 + MLP",
    bits_nn: "谓词和有效位 + MLP",
    closed: "未知当假",
    rules: "显式三值规则",
    bits: "有效位 + 布尔规则",
  };
  const n = ["seen", "held", "all"].indexOf(p.subset);
  const logicValue = (k, h) => avg(partRows(k).map((r) => r.logic[h][n]));
  const columns = ["fp32", "b1", "tw", "t3"];
  const max = Math.max(...a.map((v, j) => Math.abs(v - b[j])), 0.00001);
  const newRate = (k) => avg(partRows("t3").map((r) => r.discovery[k]));
  $("labMain").innerHTML = `
 <div class="m-studytop">
 <article class="card"><div class="card-head"><span class="heading">${icon("chart")}反馈效率</span><span class="tag">准确率 · 均值</span></div>
 <div class="m-pad">${curveChart()}</div><p class="note">横轴为反馈次数，按检查点等距排列。所有方法使用相同的感知训练划分。虚线表示主动选样，其他曲线使用统一随机顺序。</p></article>
 <article class="card"><div class="card-head"><span class="heading">${icon("shuffle")}配对比较 · 128 次反馈</span></div>
 <div class="m-pad">
 <select id="stMetric" aria-label="比较指标" class="m-wide">${choices(metricNames, i)}</select>
 <div class="m-combo"><select id="stLeft" aria-label="左编码器">${choices(kit, p.kind)}</select><select id="stHead" aria-label="左学习方法">${choices(available(p.kind), p.head)}</select><b>${readScore(avg(a), i)}</b></div>
 <div class="m-combo"><select id="stRight" aria-label="右编码器">${choices(kit, p.right)}</select><select id="stOther" aria-label="右学习方法">${choices(available(p.right), p.other)}</select><b>${readScore(avg(b), i)}</b></div>
 <div class="m-diff"><div><span>上组减下组</span><b>${format(diff.m)} ${isRate(i) ? "个百分点" : ""}</b></div>
 <div><span>约 95% 配对区间</span><strong>[${format(diff.lo)}, ${format(diff.hi)}]</strong></div></div>
 <div class="m-deltas">${a.map((v, j) => `<div title="种子 ${101 + j} · 差值 ${format(v - b[j])}"><i style="height:${((Math.abs(v - b[j]) / max) * 47).toFixed(2)}%;${v > b[j] ? "bottom:50%" : "top:50%;background:var(--neg)"}"></i></div>`).join("")}</div>
 <div class="m-flex m-caption"><span>每条对应一对种子</span><span>上组 ${diff.wins} 胜 · ${diff.ties} 平 · ${20 - diff.wins - diff.ties} 负</span></div>
 </div></article></div>
 <article class="card m-top"><div class="card-head"><span class="heading">各组学习结果 · 128 次反馈</span>
 <select id="stTable" aria-label="学习表指标">${choices(metricNames, i)}</select></div>
 <div class="scroll-x"><table class="m-table"><thead><tr><th>学习方法</th>${columns.map((k) => `<th>${kit[k]}</th>`).join("")}</tr></thead><tbody>
 ${Object.entries(headNames)
   .map(
     ([h, label]) =>
       `<tr class="${h === p.head ? "mark" : ""}"><td>${label}</td>${columns.map((k) => `<td>${available(k)[h] ? readScore(avg(at(k, h, i)), i) : "—"}</td>`).join("")}</tr>`,
   )
   .join("")}</tbody></table></div>
 <p class="note">FP32 为普通浮点网络，B1 只有权重二值化，TW 只有权重三值化，T3 使用三值权重与多级整数激活。得分为零且必须作答时固定选 A。预算固定时每轮选择置信度最高的 1,438 张。自然阈值要求得分绝对值大于 1/3。净收益按每张测试图计算，正确 +1、错误 −2、暂缓 0。</p>
 </article>
 <div class="m-studytop m-top"><article class="card"><div class="card-head"><span class="heading">组合推理准确率</span><select id="stSubset" aria-label="组合范围">${choices({ held: "6 种未见组合", seen: "21 种已见组合", all: "全部 27 种" }, p.subset)}</select></div>
 <div class="scroll-x"><table class="m-table"><thead><tr><th>方法</th>${columns.map((k) => `<th>${kit[k]}</th>`).join("")}</tr></thead><tbody>
 ${Object.entries(logic)
   .map(
     ([h, label]) =>
       `<tr><td>${label}</td>${columns.map((k) => `<td>${pct(logicValue(k, h))}</td>`).join("")}</tr>`,
   )
   .join("")}
 ${p.subset === "held" ? `<tr><td>限定结构的规则搜索</td>${columns.map((k) => `<td>${pct(avg(partRows(k).map((r) => r.induced)))}</td>`).join("")}</tr>` : ""}</tbody></table></div>
 <p class="note">每种组合重复抽样 200 次。三值规则和布尔规则在 432,000 个情景上逐项相同，差异来自感知错误。神经头从样本拟合，显式规则提前知道公式。规则搜索限定在含正确答案的 96 个候选中。</p>
 <div class="m-pad"><button class="minor" id="stRule">检查模型 101 归纳的规则 ${icon("right")}</button></div></article>
 <article class="card"><div class="card-head"><span class="heading">新符号带来了什么</span><span class="tag">T3</span></div>
 <div class="m-pad">${[
   ["新类拒识率", "new_reject", "new_reject_after"],
   ["旧类拒识率", "old_reject", "old_reject_after"],
 ]
   .map(
     ([label, x, y]) =>
       `<div class="m-pair"><span>${label}</span><b>${pct(newRate(x))} → ${pct(newRate(y))}</b></div>`,
   )
   .join("")}
 <div class="m-pair"><span>旧类聚类一致性 ARI</span><b>${newRate("old_ari_before").toFixed(3)} → ${newRate("old_ari_after").toFixed(3)}</b></div>
 <div class="m-pair"><span>新类行动判断准确率</span><b>${pct(avg(at("t3", "static", 1)))} → ${pct(avg(at("t3", "symbols", 1)))}</b></div>
 <p class="m-about plain">扩充前后保留了原型方向和编号，但部分旧图被分给新符号。拒识减少并不保证类别边界更清楚。</p></div></article></div>
 <article class="card m-top"><div class="card-head"><span class="heading">复核单条部署链路</span><button class="minor" id="stVerify">本机自检</button></div>
 <p class="note" id="stStatus" aria-live="polite">对 1,797 张图检查 101 号 T3 模型、符号归属、接纳标志和动作。使用原始 128 次均匀反馈，忽略手动教学。</p></article>
 <p class="note">20 个配对种子，共 80 个编码器。区间只度量同一数据集上的种子与任务变动，未校正多重比较。非线性头、全网微调、旧表冻结、等量重聚类、共用主动队列和规则搜索均属补充探索。手写数字实验无法代表真实机器人或原生芯片。</p>`;
  for (const [el, key] of Object.entries({
    stMetric: "metric",
    stTable: "metric",
    stLeft: "kind",
    stRight: "right",
    stHead: "head",
    stOther: "other",
    stSubset: "subset",
  })) {
    $(el).onchange = (e) => {
      p[key] = key === "metric" ? Number(e.target.value) : e.target.value;
      drawStudy();
    };
  }
  $("stRule").onclick = () =>
    rememberKB({
      format: "TLKB4",
      goal: "release",
      inputs: ["credential", "seal", "override"],
      rules: [{ id: "induced", head: "release", expr: MD.induced.definition }],
      observations: structuredClone(DATA.knowledge.parcel.observations),
    });
  $("stVerify").onclick = verifyLab;
}
async function verifyLab() {
  const node = $("stStatus"),
    b = $("stVerify");
  b.disabled = true;
  try {
    const vm = new Trit.Machine(Trit.assemble(MD.asm)),
      d = MD.replay;
    const evidence = sy.evidence(
      book.vectors.length,
      d.query_order.slice(0, 128).map((i) => [d.train_idx[i], d.feedback[i]]),
    );
    for (let i = 0; i < 1797; i++) {
      if (i % 80 === 0) {
        if (!node.isConnected) return;
        node.textContent = "逐图执行中　" + i + " / 1,797";
        await new Promise((r) => setTimeout(r, 1));
      }
      const px = imgRow(i),
        h = infer(MD.model, px).layers[1],
        m = sy.recognize(h, book);
      const v = m.ok ? evidence[m.id].state : 0;
      vm.reset(px).run(1500);
      if (
        m.id !== d.near[i] ||
        m.ok !== d.accepted[i] ||
        String(vm.out) !== String([m.id + 1, Number(m.ok), v]) ||
        vm.sticky ||
        h.some((x, j) => x !== Number(vm.m[6368 + j]))
      )
        throw new Error("样本 #" + i + " 不一致");
    }
    node.textContent = "自检通过。1,797 张测试图、57,504 个隐藏值和 5,391 个输出全部一致。";
  } catch (e) {
    node.textContent = e.message;
  } finally {
    b.disabled = false;
  }
}
lab.views.study = [
  "认知对照",
  "三进制更会学习吗",
  "在同一任务上分别更换编码器、规则和反馈策略。比较结果以配对种子为单位。",
  drawStudy,
];
