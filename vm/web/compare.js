function plot(id, a, b, percent) {
  const width = Math.max(300, $(id).clientWidth - 36 || 900),
    height = 190,
    left = 46,
    right = 17,
    top = 12,
    bottom = 30;
  const N = Math.max(1, a.length - 1),
    max = percent ? 1 : Math.max(0.1, Math.ceil(Math.max(...a, ...b) * 10) / 10);
  const x = (i) => left + (i / N) * (width - left - right),
    y = (v) => top + ((max - v) / max) * (height - top - bottom);
  const tick = (i) =>
    '<text x="' +
    (left - 10) +
    '" y="' +
    (y((max * i) / 4) + 4) +
    '" text-anchor="end">' +
    (percent ? 25 * i + "%" : ((max * i) / 4).toFixed(2)) +
    '</text><path d="M' +
    left +
    " " +
    y((max * i) / 4) +
    " H" +
    (width - right) +
    '" stroke="#e6edf0"/>';
  const path = (row, color) =>
    '<polyline points="' +
    row.map((v, i) => x(i) + "," + y(v)).join(" ") +
    '" stroke="' +
    color +
    '" fill="none" stroke-linejoin="round" stroke-width="2.25"/><circle r="3.5" cx="' +
    x(row.length - 1) +
    '" cy="' +
    y(row.at(-1)) +
    '" fill="' +
    color +
    '"/>';
  const ticks = Math.min(N, width < 480 ? 4 : 10);
  const labels = Array.from({ length: ticks + 1 }, (_, j) => Math.round((N * j) / ticks))
    .map((i) => '<text x="' + x(i) + '" y="' + (height - 9) + '" text-anchor="middle">' + i + "</text>")
    .join("");
  $(id).innerHTML =
    '<svg viewBox="0 0 ' +
    width +
    " " +
    height +
    '" role="img" aria-label="按训练轮次变化的双模型曲线"><g fill="#637782" font-size="11" font-family="Consolas,monospace">' +
    [0, 1, 2, 3, 4].map(tick).join("") +
    labels +
    "</g>" +
    path(b, "#3272c3") +
    path(a, "#07947d") +
    "</svg>";
}
const report = DATA.experiment,
  tm = DATA.timing;
function bars(entries, unit, scale = 1) {
  const max = Math.max(...entries.map(([, m]) => m.median_us));
  return entries
    .map(
      ([name, m, highlight]) =>
        '<div class="benchbar ' +
        (highlight ? "teal" : "") +
        '" title="P10 – P90  ' +
        (m.p10_us * scale).toFixed(3) +
        " – " +
        (m.p90_us * scale).toFixed(3) +
        " " +
        unit +
        '"><span>' +
        name +
        '</span><div class="track"><b style="width:' +
        (m.median_us / max) * 100 +
        '%"></b></div><strong>' +
        (m.median_us * scale).toFixed(3) +
        " " +
        unit +
        "</strong></div>",
    )
    .join("");
}
function showComparison() {
  const s = report.summary,
    py = tm.python,
    n = tm.native,
    lat = n.batch_us_sample;
  const findings = [
    [
      "三值整数 · 测试准确率",
      pct(s.t3.accuracy),
      "相对 FP32 " + signed(+(s.t3.delta_fp32 * 100).toFixed(2)) + " 个百分点",
    ],
    ["模型文件压缩比", (s.fp32.bytes / s.t3.bytes).toFixed(2) + " ×", "FP32 26,306 B → 三值整数 1,532 B"],
    [
      "逐层执行差异",
      "0 / " +
        DATA.verification
          .reduce((v, r) => v + r.compared_layer_values_per_engine, 0)
          .toLocaleString("en-US"),
      "两套模型合计 · 每条执行路径",
    ],
  ];
  $("findings").innerHTML = findings
    .map(
      ([k, v, h]) =>
        '<div class="card finding"><h3>' +
        k +
        "</h3><strong>" +
        v +
        '</strong><span class="small muted">' +
        h +
        "</span></div>",
    )
    .join("");
  $("resultsTable").innerHTML =
    "<table><thead><tr>" +
    ["模型", "准确率 ± SD", "相对 FP32", "宏 F1", "模型文件", "NumPy 参数", "训练中位数"]
      .map((t) => "<th>" + t + "</th>")
      .join("") +
    "</tr></thead><tbody>" +
    Object.entries(s)
      .map(
        ([k, v]) =>
          '<tr class="' +
          (k === "t3" ? "selected" : "") +
          '"><td><b>' +
          modelNames[k] +
          "</b></td><td>" +
          pct(v.accuracy) +
          " ± " +
          pct(v.sd) +
          "</td><td>" +
          (k === "fp32" ? "基线" : signed(+(v.delta_fp32 * 100).toFixed(2)) + " 个百分点") +
          "</td><td>" +
          v.macro_f1.toFixed(4) +
          "</td><td>" +
          v.bytes.toLocaleString("en-US") +
          " B</td><td>" +
          py.numpy_parameter_bytes[k].toLocaleString("en-US") +
          " B</td><td>" +
          v.seconds.toFixed(2) +
          " 秒</td></tr>",
      )
      .join("") +
    "</tbody></table>";
  $("latencies").innerHTML =
    "<h3>整批计时，每张图耗时越短越好</h3>" +
    bars(
      [
        ["FP32 浮点", lat.fp32_fp],
        ["三值 · INT16 乘加", lat.t3_i16],
        ["三值 · INT8 乘加", lat.t3_i8],
        ["三值 · 符号加减", lat.t3_sign, true],
        ["三值 · 逐行解包", lat.t3_packed, true],
      ],
      "μs",
    ) +
    '<p class="small muted">后四项执行同一三值整数模型，逐分数一致。计时包含输入转换和前向计算，仅最后一项在计算时解包。符号内核预展开参数为 6,888 B，逐行解包使用 1,718 B 参数和 1,944 B 共享表。</p><p class="small muted">同一程序占用 6,740 个虚拟机数据字，9 trit 紧凑内存为 12,132 B，INT16 为 13,480 B。</p>';
  $("cpuTiming").innerHTML =
    "<h3>Python 虚拟机 · 每条指令</h3>" +
    bars(
      [
        ["二进制 INT16", py.vm_us_step.int16],
        ["三进制 · 快速", py.vm_us_step.fast, true],
        ["三进制 · 逐位", py.vm_us_step.exact, true],
      ],
      "μs",
    ) +
    '<h3 style="margin-top:12px">C++ 定宽回绕加法 · 每次相加</h3>' +
    bars(
      [
        ["二进制 INT16", n.add_us.binary],
        ["三进制 9 trit", n.add_us.ternary, true],
      ],
      "ns",
      1000,
    ) +
    '<p class="small muted">上方是同一无溢出循环。下方使用相同输入，但两种字长的数值范围不同，回绕结果分别用独立参考值核对。</p>';
  const cases = [[], [], [], []];
  DATA.votes.forEach(([label, t, f], i) => cases[(t === label ? 1 : 0) + (f === label ? 2 : 0)].push(i));
  $("failures").innerHTML =
    '<p class="muted small">两者都答对 ' +
    cases[3].length.toLocaleString("en-US") +
    " 张，都答错 " +
    cases[0].length +
    " 张。按钮显示测试编号，可直接查看图像与各层激活。</p>" +
    [1, 2]
      .map(
        (k) =>
          '<div class="casebar"><span>' +
          (k === 1 ? "仅三值整数正确" : "仅 FP32 正确") +
          " · " +
          cases[k].length +
          " 张</span>" +
          cases[k]
            .map(
              (i) =>
                '<button title="标签 ' +
                DATA.votes[i][0] +
                " · 三值 " +
                DATA.votes[i][1] +
                " · FP32 " +
                DATA.votes[i][2] +
                '" data-case="' +
                i +
                '">#' +
                i +
                "</button>",
            )
            .join("") +
          "</div>",
      )
      .join("");
  plot(
    "curvePlot",
    DATA.curves.t3.map((r) => r.acc),
    DATA.curves.fp32.map((r) => r.acc),
    true,
  );
  const ci = s.t3.ci_delta_seeds;
  $("protocol").innerHTML =
    "<h3>如何读这些结果</h3>使用 " +
    escapeText(tm.env.cpu) +
    "，单线程，31 轮随机交错计时取中位数。悬停在耗时条上查看 P10～P90。数据来自本项目实测，不能据此推断三进制芯片速度或功耗。<br>" +
    "固定训练集 3,439 张，验证集 384 张，测试集 1,797 张。每次训练 60 轮，按验证集交叉熵选取权重。三值整数相对 FP32 的配对均值差 95% 区间约为 [" +
    (ci[0] * 100).toFixed(2) +
    ", " +
    (ci[1] * 100).toFixed(2) +
    "] 个百分点。它只反映训练随机性，不包含更换数据集的影响。<br>" +
    '数据来源为 E. Alpaydin 与 C. Kaynak (1998) 的 <a rel="noopener" target="_blank" href="https://doi.org/10.24432/C50P49">UCI Optical Recognition of Handwritten Digits</a>，按 <a rel="noopener" target="_blank" href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a> 使用。本页将测试数据和所用样本转为字节数组。';
}
$("failures").onclick = (e) => {
  const b = e.target.closest("[data-case]");
  if (!b) return;
  activeModel = "t3";
  $("modelName").value = activeModel;
  loadDigit(Number(b.dataset.case));
  location.hash = "digits";
};
$("rawData").onclick = () =>
  saveFile(
    "TritLab-results.json",
    JSON.stringify(
      {
        experiment: report,
        timing: tm,
        verification: DATA.verification,
        core: DATA.core,
        curves: DATA.curves,
      },
      null,
      2,
    ),
    "application/json",
  );
$("liveTest").onclick = async () => {
  const btn = $("liveTest"),
    state = $("liveState");
  btn.disabled = true;
  state.hidden = false;
  state.className = "";
  const wait = () => new Promise((r) => setTimeout(r, 5));
  try {
    state.textContent = "正在核对 19,683 个数值…";
    await wait();
    for (let i = -9841; i <= 9841; i++) {
      if (Trit.literal("0t" + Trit.encode(i, 9)) !== BigInt(i)) throw new Error("编解码错误 " + i);
    }
    let count = 0;
    for (const k of ["t3", "t3a3"]) {
      const model = DATA.models[k],
        asm = lower(model, Array(64).fill(0));
      const machine = new Trit.Machine(Trit.assemble(asm));
      for (let i = 0; i < 1797; i++) {
        if (i % 75 === 0) {
          state.textContent = "正在核对虚拟机与网络输出 · " + count + " / 3,594";
          await wait();
        }
        const px = Array.from(digitBytes.slice(i * 65, i * 65 + 64));
        const ref = infer(model, px);
        machine.reset(px).run(500);
        const val = machine.m;
        for (let j = 0; j < 3; j++) {
          const base = [4224, 6368, 6730][j],
            q = k === "t3" ? 16 : 1;
          for (let t = 0; t < ref.layers[j].length; t++) {
            const expected = ref.layers[j][t],
              got = Number(val[base + t]) * (j === 2 ? 3 / (model.layers[2].d * q) : 1);
            if (Math.abs(expected - got) > 1e-8) throw new Error("第 " + i + " 张图层输出不一致");
          }
        }
        if (machine.out[0] !== BigInt(ref.pred) || machine.sticky)
          throw new Error("第 " + i + " 张图分类不一致");
        count++;
      }
    }
    state.textContent =
      "本机自检通过。19,683 个数值往返无误，两套网络共 " +
      count.toLocaleString("en-US") +
      " 次推理、380,964 个逐层输出全部一致。";
  } catch (e) {
    state.className = "bad";
    state.textContent = e.message;
  }
  btn.disabled = false;
};
function route() {
  const page = ["cpu", "digits", "train", "compare"].find((k) => location.hash === "#" + k) || "mind";
  if (page !== "cpu") pause();
  if (page !== "train") stopTraining();
  all(".view").forEach((node) => (node.hidden = node.id !== page));
  all("nav a").forEach((a) => {
    a.classList.toggle("on", a.hash === "#" + page);
    if (a.hash === "#" + page) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  });
  if (page === "digits") {
    if (!pixels.length) loadDigit(0);
    else drawDigit();
  }
  if (page === "train") {
    if (!toy) resetToy();
    else showToy();
  }
  if (page === "compare") showComparison();
  if (page === "cpu") renderCPU();
  if (page === "mind") drawLab();
  window.scrollTo(0, 0);
}
window.addEventListener("hashchange", route);
window.addEventListener("resize", () => {
  if (!$("compare").hidden) showComparison();
  if (!$("train").hidden && toy) showToy();
});
document.addEventListener("keydown", (e) => {
  if ($("modal").open || $("cpu").hidden || ["INPUT", "TEXTAREA", "SELECT"].includes(e.target.tagName))
    return;
  if (e.key === "F10") {
    e.preventDefault();
    $(e.shiftKey ? "back" : "step").click();
  }
  if (e.ctrlKey && e.key === "Enter") {
    e.preventDefault();
    $("run").click();
  }
});
loadCPU(DATA.samples.sensor, "sensor");
for (let i = 0; i < 10; i++) action();
reason = "示例暂停";
route();
