"use strict";
const across = { method: "symbols", metric: "accuracy", kind: "t3" };
const six = { fp32: "FP32", int8: "INT8", b1: "B1", tw: "TW", t3: "T3", t3a3: "T3A3" };
const settings = { digits: "手写数字", har: "手机信号 · 原输入", offset: "手机信号 · 零点调整" };
const workNames = {
  symbols: "扩充符号",
  query_symbols: "主动符号",
  mlp: "非线性头",
  head: "线性头",
  knn: "5 近邻",
  guarded: "相似度门控",
};
function drawDomains() {
  const { kind, method, metric } = across;
  const views = MD.cross,
    cols = Object.keys(settings);
  const key = "action." + method + "." + metric;
  const rate = metric !== "fixed.utility";
  const fmt = (v) => (rate ? pct(v) : v.toFixed(4));
  const diff = (v) => (v > 0 ? "+" : "") + (v * (rate ? 100 : 1)).toFixed(rate ? 2 : 4);
  const adjusted = views.offset.stats[kind],
    initial = views.har.stats[kind];
  const get = (task, k, name = key) => views[task].stats[k][name];
  const show = (task, k, name = key) => fmt(get(task, k, name));
  const precision = `<span class="tag">20 个配对种子</span>`;
  const steps = cols
    .map((task, i) => {
      const pair =
        views[task].pairs[task === "offset" ? "t3-fp32:" + key : `t3.${method}-fp32.${method}:${metric}`];
      return `<article class="card m-domain"><div class="card-head"><span class="heading">${settings[task]}</span><span class="tag">${["1,797 张", "2,947 段", "事后诊断"][i]}</span></div>
   <div class="m-pad"><div class="m-scorepair"><div><small>FP32</small><b>${show(task, "fp32")}</b></div><div><small>T3</small><b>${show(task, "t3")}</b></div></div>
   <div class="m-pair"><span>T3 − FP32</span><b>${diff(pair[0])}${rate ? " 个百分点" : ""}</b></div>
   <div class="m-pair"><span>约 95% 区间</span><b>[${diff(pair[1])}, ${diff(pair[2])}]</b></div>
   </div></article>`;
    })
    .join("");
  function bars(label, a, b) {
    return `<div class="m-barline"><b>${label}</b>${[
      [a, "原输入"],
      [b, "调整后"],
    ]
      .map(
        ([v, name], i) =>
          `<div><span>${name}</span><span class="m-rail"><i style="width:${pct(v)};background:${i ? "#008873" : "#89a1b3"}"></i></span><strong>${pct(v)}</strong></div>`,
      )
      .join("")}</div>`;
  }
  $("labMain").innerHTML = `<div class="m-bar card"><div class="m-ops">
 <label class="field">方法<select id="dMethod">${choices(workNames, method)}</select></label>
 <label class="field">指标<select id="dMetric">${choices({ accuracy: "全覆盖准确率", novel: "新类准确率", old: "旧类准确率", "fixed.utility": "固定 80% 净收益" }, metric)}</select></label>
 </div><div class="m-ops">${precision}<span class="tag">每轮 128 次反馈</span></div></div>
 <div class="m-three">${steps}</div>
 <article class="card m-top"><div class="card-head"><span class="heading">${icon("grid")}六种编码器 · ${workNames[method]}</span><span class="tag">${rate ? "准确率" : "每样本净收益"}</span></div>
 <div class="scroll-x"><table class="m-table"><thead><tr><th>编码器</th>${cols.map((task) => `<th>${settings[task]}</th>`).join("")}<th>传感器模型大小</th></tr></thead><tbody>
 ${Object.entries(six)
   .map(
     ([k, label]) =>
       `<tr class="${k === kind ? "mark" : ""}"><td>${label}</td>${cols.map((task) => `<td>${show(task, k)}</td>`).join("")}<td>${get("har", k, "bytes").toLocaleString("en-US")} B</td></tr>`,
   )
   .join("")}
 </tbody></table></div>
 <p class="note">INT8、B1、TW 分别将权重量化为 8 位、两值、三值。T3 的权重取三值，隐藏层取 −16 至 16 的整数。T3A3 的隐藏层也取三值。模型大小为实际 TLN 文件，含感知分类头，不含符号原型、规则或运行内存。</p></article>
 <div class="m-studytop m-top">
 <article class="card"><div class="card-head"><span class="heading">${icon("pulse")}首层为何失去区分能力</span><select id="dKind" aria-label="检查的编码器">${choices(six, kind)}</select></div>
 <div class="m-pad">${bars("首层饱和比例 · 越低表示越少单元卡在上下界", adjusted["before.layer1.saturation"], adjusted["after.layer1.saturation"])}
 ${bars("预训练类别的感知识别率", initial.perception, adjusted.perception)}
 ${bars("扩充符号后的行动判断准确率", initial["action.symbols.accuracy"], adjusted["action.symbols.accuracy"])}
 </div><p class="note">这些诊断量固定比较同一个传感器模型家族。输入零点调整会从每个 0…16 的输入减去 8，六种模型都从头重训。饱和率在首批 480 条旧类信号上计算。</p></article>
 <article class="card"><div class="card-head"><span class="heading">符号有没有帮助</span><span class="tag">${six[kind]} · 传感器</span></div>
 <div class="m-pad">
 <div class="m-pair"><span>平均符号数 · 原输入 → 调整后</span><b>${initial.symbols.toFixed(2)} → ${adjusted.symbols.toFixed(2)}</b></div>
 <div class="m-pair"><span>原输入 · 仅隐藏层去均值</span><b>${pct(initial.center)}</b></div>
 <div class="m-pair"><span>调整后 · 冻结旧符号</span><b>${pct(adjusted["action.static.accuracy"])}</b></div>
 <div class="m-pair"><span>调整后 · 扩充符号</span><b>${pct(adjusted["action.symbols.accuracy"])}</b></div>
 <div class="m-pair"><span>调整后 · 5 近邻</span><b>${pct(adjusted["action.knn.accuracy"])}</b></div>
 <p class="m-about plain">旧类为步行、上楼、坐、躺。下楼和站立未参与预训练。反馈学习阶段只得到所查询样本的 A 或 B 结果。</p></div></article>
 </div>
 <p class="note">每个检查点使用相同的测试参与者。9 名测试者与预训练、验证和反馈学习人群均不重合。手机信号的零点调整和隐藏层去均值都是观察到原输入失败后做的补充分析，未另取新测试集。不同数据集的难度不同，请按列比较。<br>
 数据来自 Reyes-Ortiz、Anguita、Ghio、Oneto 与 Parra（2013），<a href="https://doi.org/10.24432/C54S4K" target="_blank" rel="noopener">UCI Human Activity Recognition Using Smartphones</a>，按 <a href="https://creativecommons.org/licenses/by/4.0/" target="_blank" rel="noopener">CC BY 4.0</a> 抽样、量化和重新编码。本页仅显示汇总结果。</p>`;
  for (const [id, k] of [
    ["dMethod", "method"],
    ["dMetric", "metric"],
    ["dKind", "kind"],
  ])
    $(id).onchange = (e) => {
      across[k] = e.target.value;
      drawDomains();
    };
}
lab.views.domains = [
  "跨任务",
  "换一类数据，结论还成立吗",
  "在手写图像和手机惯性传感器信号上，分别检查数值表示与符号学习的作用。",
  drawDomains,
];
