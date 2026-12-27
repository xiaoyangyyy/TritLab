function chartData() {
  if (S.page === "learning") {
    const key = S.val;
    const series = FMT.filter((m) => !S.hidden.has(m)).map((m) => ({
      name: nameOf(m),
      id: m,
      col: COLOR[m],
      data: DATA.curves
        .filter((q) => q.kind === S.kind && q.level === now() && q.mode === m)
        .map((q) => ({ x: S.clock ? q.steady_s : q.tokens, y: q[key], label: integer(q.step) + " 步" })),
    }));
    return {
      series,
      continuous: true,
      xaxis: S.clock ? (x) => f(x, x < 10 ? 1 : 0) + " s" : (x) => integer(x / 1e4) + " 万",
      fmt: key === "val_acc" ? (x) => pct(x, 2) : (x) => f(x, 4),
      axis: key === "val_acc" ? (x) => pct(x, 1) : (x) => f(x, 2),
      xname: S.clock ? "计算秒数" : "已见字符数",
    };
  }
  const key = S.page === "memory" ? S.phase + "_mem" : S.metric,
    item = M[key];
  const ticks = levels[S.kind].map((l) => ({
    x: Math.log2(S.kind === "width" ? grid(S.kind, l, "T3").params : l),
    value: l,
    label: levelLabel(S.kind, l, true),
  }));
  if (S.relative && S.page === "compare") {
    const diff = item.diff,
      scale = diff === "acc" ? 100 : 1;
    const data = ticks.map((t) => {
      if (diff) {
        const p = pairAt(t.value),
          get = (suffix) => (p[diff + suffix] === null ? null : p[diff + suffix] * scale);
        return { ...t, y: get("_diff"), lo: get("_lo"), hi: get("_hi") };
      }
      const a = grid(S.kind, t.value, "T3")[key],
        b = grid(S.kind, t.value, S.base)[key];
      return { ...t, y: item.down ? b / a : a / b };
    });
    return {
      series: [
        {
          name: diff ? (diff === "acc" ? "命中率差" : "BPC 差") : "三值对 " + S.base,
          id: "T3",
          col: COLOR.T3,
          data,
        },
      ],
      ticks,
      zero: diff ? 0 : 1,
      fmt: diff ? (x) => signed(x, diff === "acc" ? 2 : 4) : (x) => f(x, 3) + " ×",
      axis: diff ? (x) => f(x, 3) : (x) => f(x, 2) + " ×",
    };
  }
  const series = FMT.filter((m) => !S.hidden.has(m)).map((m) => ({
    name: nameOf(m),
    id: m,
    col: COLOR[m],
    data: ticks.map((t) => ({ ...t, y: grid(S.kind, t.value, m)[key] })),
  }));
  return { series, ticks, log: item.log, axis: item.axis, fmt: item.val };
}
function niceTicks(lo, hi, target) {
  const raw = (hi - lo) / target,
    pow = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = ([1, 2, 2.5, 5, 10].find((x) => x * pow >= raw - 1e-12) || 10) * pow;
  const a = Math.floor(lo / step + 1e-9),
    b = Math.ceil(hi / step - 1e-9);
  const out = [];
  for (let i = a; i <= b; i++) out.push(Number((i * step).toPrecision(12)));
  return out;
}
function chartAxis(values, useLog, center) {
  if (center !== undefined) values.push(center);
  let lo = Math.min(...values),
    hi = Math.max(...values);
  if (!(hi > lo)) {
    const v = Math.max(Math.abs(hi) * 0.15, 0.01);
    lo -= v;
    hi += v;
  }
  if (useLog && lo > 0 && hi / lo > 3) {
    const low = Math.log2(lo),
      high = Math.log2(hi),
      step = Math.max(1, Math.ceil((high - low) / 5));
    const ts = [];
    for (let j = Math.floor(low); j < high + step; j += step) {
      ts.push(2 ** j);
      if (j >= high) break;
    }
    return { ticks: ts, log: true, transform: (x) => Math.log2(x) };
  }
  const pad = (hi - lo) * 0.036;
  const ts = niceTicks(lo >= 0 ? Math.max(0, lo - pad) : lo - pad, hi + pad, 5.5);
  return { ticks: ts, log: false, transform: (x) => x };
}
function paintChart() {
  const box = $("#chart");
  if (!box || S.page === "try") return;
  const cfg = chartData(),
    series = cfg.series;
  if (!series.length || !series[0].data.length) {
    box.textContent = "没有可显示的实测点。";
    return;
  }
  const width = Math.max(box.clientWidth, 238);
  const narrow = width < 490;
  const height = narrow ? 232 : width < 680 ? 252 : 288;
  const values = series.flatMap((s) => s.data.flatMap((p) => [p.y, p.lo, p.hi].filter(Number.isFinite)));
  const scale = chartAxis(values, cfg.log, cfg.zero),
    ys = scale.ticks;
  const maxChars = Math.max(...ys.map((x) => cfg.axis(x).length));
  const L = Math.ceil(Math.min(90, Math.max(40, maxChars * (narrow ? 5.8 : 6.35) + 14))),
    R = narrow ? 23 : 31,
    top = 18,
    bottom = height - 37;
  const x0 = cfg.continuous ? 0 : cfg.ticks[0].x;
  const x1 = cfg.continuous ? Math.max(...series.map((q) => q.data.at(-1).x)) : cfg.ticks.at(-1).x;
  const X = (v) => (x1 === x0 ? (L + width - R) / 2 : L + ((width - R - L) * (v - x0)) / (x1 - x0));
  const Y = (v) =>
    bottom -
    ((bottom - top) * (scale.transform(v) - scale.transform(ys[0]))) /
      (scale.transform(ys.at(-1)) - scale.transform(ys[0]));
  let ticks = cfg.ticks;
  if (cfg.continuous) {
    const count = narrow ? 3 : 5;
    ticks = Array.from({ length: count + 1 }, (_, i) => ({
      x: (x1 * i) / count,
      label: cfg.xaxis((x1 * i) / count),
    }));
  }
  let gridlines = "",
    labels = "",
    paths = "",
    mark = "",
    hits = "";
  for (const v of ys)
    gridlines += `<line x1="${L}" y1="${Y(v)}" x2="${width - R}" y2="${Y(v)}" stroke="#dde7ec" stroke-dasharray="${v === ys[0] ? "none" : "3 4"}"/><text text-anchor="end" x="${L - 9}" y="${Y(v) + 4}">${esc(cfg.axis(v))}</text>`;
  if (cfg.zero !== undefined)
    gridlines += `<line x1="${L}" y1="${Y(cfg.zero)}" x2="${width - R}" y2="${Y(cfg.zero)}" stroke="#657986" stroke-width="1.3" stroke-dasharray="5 4"/>`;
  if (!cfg.continuous) {
    const i = ticks.findIndex((t) => t.value === now()),
      x = X(ticks[i].x);
    mark = `<line x1="${x}" x2="${x}" y1="${top - 3}" y2="${bottom + 2}" stroke="#00856e" stroke-width="1.3" opacity=".6" stroke-dasharray="4 3"/>`;
  }
  const usable = width - R - L;
  const capacity = Math.max(2, Math.floor(usable / (narrow ? 59 : 66)) + 1);
  const show = new Set([0, ticks.length - 1]);
  for (let j = 1; j < capacity - 1; j++) show.add(Math.round(((ticks.length - 1) * j) / (capacity - 1)));
  let previous = -1e6;
  ticks.forEach((t, i) => {
    const x = X(t.x),
      selected = t.value === now();
    const anchor = i === ticks.length - 1 ? "end" : i === 0 ? "start" : "middle";
    const left = i === 0 ? x - 4 : i === ticks.length - 1 ? x + 10 : x;
    const r = t.label.length * 3.4 + 5;
    const fits = left - r > previous && left + r < width - R - 40;
    labels += `<line x1="${x}" y1="${bottom + 1}" x2="${x}" y2="${bottom + 6}" stroke="#9fb0bd"/>`;
    if (show.has(i) && (i === 0 || i === ticks.length - 1 || fits)) {
      labels += `<text x="${left}" y="${bottom + 24}" text-anchor="${anchor}" class="${selected ? "marked" : ""}">${esc(t.label)}</text>`;
      previous = left + (i === 0 ? 2 : 1) * r;
    }
    if (!cfg.continuous) {
      const a = i ? (x + X(ticks[i - 1].x)) / 2 : x - 8;
      const b = i + 1 < ticks.length ? (x + X(ticks[i + 1].x)) / 2 : x + 8;
      hits += `<rect role="button" aria-label="选择 ${esc(t.label)}" tabindex="0" class="hit" data-idx="${i}" x="${a}" y="${top - 7}" width="${b - a}" height="${bottom - top + 37}" fill="transparent"/>`;
    }
  });
  for (const s of series) {
    const d = s.data,
      active = s.id === "T3",
      ref = s.id === S.base;
    if (d.every((x) => Number.isFinite(x.hi) && Number.isFinite(x.lo))) {
      const polygon = d
        .map((p) => [X(p.x), Y(p.hi)])
        .concat([...d].reverse().map((p) => [X(p.x), Y(p.lo)]));
      paths += `<polygon points="${polygon.map((p) => p.join(",")).join(" ")}" fill="#007e68" fill-opacity=".12"/>`;
    }
    const line = d.map((v, i) => `${i ? "L" : "M"}${X(v.x).toFixed(2)} ${Y(v.y).toFixed(2)}`).join(" ");
    paths += `<path d="${line}" stroke="${s.col}" fill="none" stroke-width="${active ? 3.1 : ref ? 2.45 : 1.85}" stroke-linecap="round" stroke-linejoin="round" opacity="${active || ref ? 1 : 0.83}"/>`;
    d.forEach((v, i) => {
      const x = X(v.x),
        y = Y(v.y);
      if (active && v.value === now())
        paths += `<circle cx="${x}" cy="${y}" r="9" fill="${s.col}" opacity=".19"/>`;
      paths += `<circle cx="${x}" cy="${y}" r="${active ? 3.8 : ref ? 3.2 : 2.6}" fill="${active ? s.col : "#fff"}" stroke="${active ? "white" : s.col}" stroke-width="${active ? 1.4 : 1.7}"/>`;
    });
  }
  const xlabel = cfg.continuous
    ? cfg.xname
    : S.kind === "width"
      ? "参数量 · 对数刻度"
      : "存储上限 · 对数刻度";
  box.innerHTML = `<svg viewBox="0 0 ${width} ${height}" role="group" aria-label="${esc(xlabel)}"><title>${esc(xlabel)}</title>${gridlines}${mark}${labels}${paths}<line id="cross" y1="${top}" y2="${bottom}" stroke="#486576" stroke-width="1" opacity=".5" visibility="hidden"/>${hits}</svg><div class="tip" hidden></div>`;
  box.parentElement.querySelector(".axis-foot")?.remove();
  const units = document.createElement("div");
  units.className = "axis-foot";
  const desc = document.createElement("span");
  desc.textContent = "横轴为" + xlabel + (scale.log ? "，纵轴为对数刻度" : "");
  const action = document.createElement("span");
  action.textContent = cfg.continuous ? "移到曲线上查看检查点" : "点选档位 · 点击图例隐藏或显示曲线";
  units.append(desc, action);
  box.after(units);
  const svg = box.querySelector("svg"),
    tip = box.querySelector(".tip"),
    cross = box.querySelector("#cross");
  const nearest = (arr, x) => arr.reduce((a, b) => (Math.abs(X(a.x) - x) <= Math.abs(X(b.x) - x) ? a : b));
  function showTip(clientX) {
    const rect = svg.getBoundingClientRect(),
      x = ((clientX - rect.left) * width) / rect.width;
    const closest = cfg.continuous
      ? nearest(
          series.flatMap((s) => s.data),
          x,
        )
      : nearest(ticks, x);
    const px = X(closest.x);
    cross.setAttribute("visibility", "visible");
    cross.setAttribute("x1", px);
    cross.setAttribute("x2", px);
    const lines = series.map((s) => {
      const p = nearest(s.data, px);
      const time = cfg.continuous && S.clock ? ` · ${f(p.x, 1)} s` : "";
      return `<div class="spaced"><b>${dot(s.id)}${s.name}${time}</b><span>${esc(cfg.fmt(p.y))}</span></div>`;
    });
    let head = cfg.continuous
      ? S.clock
        ? "各曲线最近检查点"
        : closest.label
      : levelLabel(S.kind, closest.value);
    tip.innerHTML = `<strong>${esc(head)}</strong>${lines.join("")}`;
    tip.hidden = false;
    tip.style.top = Math.max(0, (box.clientHeight - tip.offsetHeight) / 2) + "px";
    const left = px + 16 + tip.offsetWidth > width ? px - tip.offsetWidth - 12 : px + 12;
    tip.style.left = Math.max(0, Math.min(left, box.clientWidth - tip.offsetWidth)) + "px";
  }
  function hide() {
    tip.hidden = true;
    cross.setAttribute("visibility", "hidden");
  }
  svg.onpointermove = (e) => showTip(e.clientX);
  svg.onpointerleave = hide;
  svg.querySelectorAll(".hit").forEach((r) => {
    const i = Number(r.dataset.idx);
    r.onclick = () => setLevel(ticks[i].value);
    r.onkeydown = (e) => {
      if (["Enter", " "].includes(e.key)) {
        e.preventDefault();
        setLevel(ticks[i].value, `.hit[data-idx="${i}"]`);
      }
    };
    r.onfocus = () => {
      const rect = r.getBoundingClientRect();
      showTip(rect.left + rect.width / 2);
    };
    r.onblur = hide;
  });
}
