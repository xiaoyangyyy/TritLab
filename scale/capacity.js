// Analytic byte accounting only. A PPL is shown only for an existing trained configuration.
function bytesAt(d, m) {
  const n = 36 * d * d + 143 * d;
  if (m === "FP32" || m === "FP16") return 24 + (m === "FP32" ? 4 : 2) * n;
  const pack = { T3: 5, INT4: 2, INT8: 1 }[m];
  return 24 + 680 * d + 3 * [3, 1, 4, 4].reduce((s, k) => s + Math.ceil((k * d * d) / pack), 0);
}
function fitAt(bytes, m) {
  let lo = 0,
    hi = 513;
  while (hi - lo > 1) {
    const mid = Math.floor((lo + hi) / 2);
    if (bytesAt(mid * 8, m) <= bytes) lo = mid;
    else hi = mid;
  }
  return lo * 8;
}
function capacityPanel() {
  if (S.kind !== "slot") return "";
  return `<article class="paper">
 <div class="section-head"><h2>换成你的存储预算</h2><span class="sub">按真实文件格式计算 · 仅容量可外推</span></div>
 <div class="capacity-line"><label class="field">容量（KiB）<input id="custom-cap" type="number" step="1" min="64" max="65536" value="${now() / 1024}"></label>
 <input type="range" min="96" max="256" step="1" id="cap-slider" aria-label="按对数调节存储容量">
 <button type="button" id="restore-cap">恢复当前档</button></div>
 <div id="calc-result" aria-live="polite"></div>
 <p class="help">每种格式都限制为同一字节数，逐一寻找最大的合法宽度。宽度取 8 的倍数，保留词嵌入、归一化参数、行缩放及 24 字节文件头。只有训练过的尺寸才显示测试困惑度。该计算无法预测速度或学习效果。</p>
 </article>`;
}
function bindCapacity() {
  const inp = $("#custom-cap"),
    slider = $("#cap-slider"),
    out = $("#calc-result");
  if (!inp) return;
  function calculate() {
    const kib = Number(inp.value);
    if (!Number.isInteger(kib) || kib < 64 || kib > 65536) {
      out.innerHTML = '<p class="warn">请输入 64 到 65,536 之间的整数 KiB。</p>';
      return;
    }
    slider.value = String(Math.round(16 * Math.log2(kib)));
    slider.setAttribute("aria-valuetext", integer(kib) + " KiB");
    const bytes = kib * 1024;
    out.innerHTML = table(
      ["格式", "最大宽度", "参数量", "有效字节", "空余字节", "填充率", "已有实测 PPL"],
      FMT.map((m) => {
        const d = fitAt(bytes, m),
          size = bytesAt(d, m),
          measured = DATA.summary.find((x) => x.d === d && x.mode === m);
        return modelRow(m, [
          integer(d),
          integer(36 * d * d + 143 * d),
          integer(size),
          integer(bytes - size),
          pct(size / bytes),
          measured ? f(measured.ppl, 3) : "—",
        ]);
      }),
      "自定义预算计算器",
    );
  }
  inp.oninput = calculate;
  slider.oninput = () => {
    inp.value = String(Math.round(2 ** (Number(slider.value) / 16)));
    calculate();
  };
  $("#restore-cap").onclick = () => {
    inp.value = String(now() / 1024);
    calculate();
  };
  calculate();
}

// Take only common widths, even if more widths were trained for a particular format.
function smallestModels(budget) {
  const gridRows = DATA.individual.filter((x) => levels.width.includes(x.d));
  const seeds = [...new Set(gridRows.map((x) => x.seed))];
  const limit = Math.log2(budget);
  return FMT.map((mode) => {
    const pool = gridRows.filter((x) => x.mode === mode).sort((a, b) => a.d - b.d);
    const picked = seeds
      .map((s) => pool.find((q) => q.seed === s && q.best_val_bpc <= limit))
      .filter(Boolean);
    const n = picked.length;
    const sizes = new Map();
    for (const q of picked) sizes.set(q.d, (sizes.get(q.d) || 0) + 1);
    const med = (k) => {
      const x = picked.map((p) => p[k]).sort((a, b) => a - b);
      return n ? (x[(n - 1) >> 1] + x[n >> 1]) / 2 : null;
    };
    const ppl = (k) => (n ? 2 ** (picked.reduce((a, p) => a + p[k], 0) / n) : null);
    return {
      mode,
      n: seeds.length,
      hits: n,
      widths: n
        ? [...sizes.keys()]
            .sort((a, b) => a - b)
            .map((d) => d + "×" + sizes.get(d))
            .join(" / ")
        : null,
      bytes: med("bytes"),
      train_mem: med("train_mem"),
      decode_tps: med("decode_tps"),
      val_ppl: ppl("best_val_bpc"),
      ppl: ppl("bpc"),
    };
  });
}
function targetPanel() {
  if (S.kind !== "width" || !levels.width.length) return "";
  return `<article class="paper">
  <div class="section-head"><h2>达到同一预测目标，最小需要多大？</h2><span class="sub">比较全部 ${levels.width.length} 档同参数模型</span></div>
  <div class="capacity-line"><label class="field">验证 PPL ≤ <input type="number" id="goal-ppl" min="4.5" max="9" step="0.01" value="${S.target}"></label>
  <input type="range" id="goal-range" aria-label="调整验证困惑度目标" min="4.5" max="9" step="0.01" value="${S.target}">
  <button id="goal-reset" type="button">恢复 5.50</button></div>
  <div id="goal-table" aria-live="polite"></div>
  <p class="help">每个种子从最窄模型开始，选出第一个达到验证目标的宽度。文件、训练显存与速度取达标者中位数，测试困惑度在选择后读出。达标次数不同，代表可用样本不同。这里复用已训练的模型，实际搜索需要额外训练。</p>
  </article>`;
}
function bindTargets() {
  const box = $("#goal-ppl"),
    slider = $("#goal-range"),
    out = $("#goal-table");
  if (!box) return;
  function evaluate() {
    const value = Number(box.value);
    if (!box.value || !box.validity.valid || !Number.isFinite(value)) {
      out.innerHTML = '<p class="warn">请输入 4.50 至 9.00 之间的数字，最多保留两位小数。</p>';
      return;
    }
    S.target = value;
    slider.value = box.value;
    out.innerHTML = table(
      ["格式", "达标次数", "宽度 × 次数", "文件大小", "训练工作区", "逐字 / 秒", "验证 PPL", "测试 PPL"],
      smallestModels(value).map((r) =>
        modelRow(r.mode, [
          r.hits + " / " + r.n,
          r.widths || "—",
          r.hits ? bstr(r.bytes) : "—",
          r.hits ? bstr(r.train_mem) : "—",
          integer(r.decode_tps),
          f(r.val_ppl, 3),
          f(r.ppl, 3),
        ]),
      ),
      "满足预测目标的最小模型",
    );
  }
  box.oninput = evaluate;
  slider.oninput = () => {
    box.value = slider.value;
    evaluate();
  };
  $("#goal-reset").onclick = () => {
    box.value = "5.50";
    evaluate();
  };
  evaluate();
}
