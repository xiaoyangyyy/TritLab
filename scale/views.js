function comparisonTable() {
  const group = points();
  const best = (k, l) => group.reduce((a, b) => (l ? Math.min(a, b[k]) : Math.max(a, b[k])), group[0][k]);
  const cols = [
    ["params", cnt],
    ["bytes", bstr],
    ["ppl", (x) => f(x, 3), true],
    ["ood_ppl", (x) => f(x, 3), true],
    ["acc", (x) => pct(x, 2), false],
    ["train_tps", integer, false],
    ["prefill_tps", integer, false],
    ["decode_tps", integer, false],
    ["decode_mem", bstr, true],
  ];
  const head = [
    "模型",
    "参数量",
    "权重文件",
    "测试 PPL ↓",
    "跨作者 PPL ↓",
    "命中率 ↑",
    "训练 ↑",
    "整段推理 ↑",
    "逐字推理 ↑",
    "解码显存 ↓",
  ];
  const rows = group.map((q) =>
    modelRow(
      q.mode,
      cols.map(([k, fmt]) => {
        let u = fmt(q[k]);
        if (k === "bytes" && q.occupancy != null) u += `<small>使用 ${pct(q.occupancy, 1)}</small>`;
        if (k === "params") u += `<small>d = ${q.d}</small>`;
        return u;
      }),
      cols.map(([k, fmt, good]) => (good !== undefined && q[k] === best(k, good) ? "best" : "")),
    ),
  );
  const r = current("T3");
  return `<article class="paper"><div class="section-head"><h2>五种格式的实测结果</h2>
 <span class="pill">${tierLabel()}　·　每组 ${r.n} 次</span></div>
 ${table(head, rows, "所选档位的五种模型")}
 <div class="linkline help"><span>下划线为该列最优。速度单位为字符 / 秒。PPL 越低越好，显存列显示解码工作区。</span><a href="#memory">逐项核对显存 →</a></div>
 ${rawSeeds()}${uncertainty()}${pairedSpeedPanel()}</article>`;
}
function rawSeeds() {
  const ids = points();
  const wanted = DATA.individual
    .filter((q) => ids.some((x) => x.mode === q.mode && x.d === q.d))
    .sort((a, b) => a.seed - b.seed || FMT.indexOf(a.mode) - FMT.indexOf(b.mode));
  const head = [
    "模型",
    "种子",
    "最佳步数",
    "测试 PPL",
    "训练字符 / 秒",
    "整段字符 / 秒",
    "逐字字符 / 秒",
    "训练时间",
    "散热暂停",
    "梯度裁剪率",
  ];
  return `<details><summary>查看本档逐次记录与耗时</summary>${table(
    head,
    wanted.map((q) =>
      modelRow(q.mode, [
        q.seed,
        integer(q.best_step),
        f(q.ppl, 4),
        integer(q.train_tps),
        integer(q.prefill_tps),
        integer(q.decode_tps),
        f(q.train_s, 1) + " s",
        f(q.thermal_pause_s, 1) + " s",
        pct(q.clip),
      ]),
    ),
    "逐次记录",
  )}<p class="help">完整训练时间含初始化、验证、选模和训练内部的散热暂停，未含部署计分。吞吐按稳定计算段统计。</p></details>`;
}
function trendPanel() {
  const rows = ["bpc", "ood_bpc", "train_tps", "prefill_tps", "decode_tps", "decode_mem"]
    .map(slopeOf)
    .filter(Boolean);
  if (!rows.length) return "";
  const names = {
    bpc: "测试 BPC 差",
    ood_bpc: "跨作者 BPC 差",
    train_tps: "训练吞吐比",
    prefill_tps: "整段吞吐比",
    decode_tps: "逐字吞吐比",
    decode_mem: "逐字显存节省倍数",
  };
  const tr = rows.map((x) => {
    const simple = x.units === "difference",
      fmt = simple ? (v) => signed(v, 4) : (v) => f(2 ** v, 2) + " ×";
    const cls = simple ? x.slope < 0 : x.slope > 0;
    return `<tr><td>${names[x.metric]}</td><td>${fmt(x.start)}</td><td>${fmt(x.end)}</td><td class="${cls ? "positive" : ""}">${signed(x.slope, 4)}</td><td>${range(x.slope_low, x.slope_high, 4)}</td><td>${x.favorable_steps} / ${x.levels - 1}</td><td>${x.favorable_seeds} / ${x.n}</td></tr>`;
  });
  const a = levels[S.kind];
  return `<article class="paper">
 <div class="section-head"><h2>扩得越大，三值越占优吗？</h2><span class="sub">三值 T3 对 ${S.base}　·　${a.length} 档规模</span></div>
 ${table(["比较项", levelLabel(S.kind, a[0], true), levelLabel(S.kind, a.at(-1), true), "每翻倍斜率", "95% 配对区间", "有利变化次数", "有利斜率种子"], tr, "规模趋势")}
 <p class="help">BPC 差为三值减参照，斜率为负时差距向三值有利的方向变化。吞吐比和节省倍数取 log₂ 后拟合，正斜率有利。斜率衡量变化方向，能否胜过参照还要看各档实测值。有利变化次数按相邻两档均值计算。</p>
 </article>`;
}
function boundedPanel() {
  const matches = (DATA.bounded || []).filter((x) => x.cap === now());
  if (S.kind !== "slot" || !matches.length) return "";
  const n = matches[0].options;
  return `<article class="paper"><div class="section-head"><h2>如果允许留出一部分空间</h2><span class="pill">每种格式搜索 ${n} 档</span></div>
 ${table(
   [
     "模型",
     "候选中选中的宽度 × 次数",
     "选满本档",
     "文件中位数",
     "最宽 PPL",
     "选宽后 PPL",
     "跨作者 PPL",
     "逐字字符 / 秒",
   ],
   matches.map((q) =>
     modelRow(q.mode, [
       q.widths,
       q.full_count + " / " + q.seeds,
       bstr(q.median_bytes),
       f(q.widest_ppl, 3),
       f(q.ppl, 3),
       f(q.ood_ppl, 3),
       integer(q.decode_tps),
     ]),
   ),
   "验证集选择宽度",
 )}
 <p class="help">每种格式可在本档及所有更小的预设上限中，按验证集损失选一次宽度。最多需要原来 ${n} 倍的训练量。这里只复用已完成的训练结果，主比较仍以每档最宽模型为准。</p></article>`;
}
function comparePage() {
  const m = M[S.metric];
  const relative = S.relative;
  const quality = Boolean(m.diff);
  const select = `<select id="metric" aria-label="比较指标">${Object.entries(M)
    .map(([k, obj]) => `<option value="${k}" ${sel(S.metric, k)}>${obj.label}</option>`)
    .join("")}</select>`;
  const toggle = segment("relative", [
    [false, "实测值"],
    [true, quality ? "看差值" : "看倍数"],
  ]);
  const heading = relative
    ? quality
      ? `三值减 ${S.base} · ${m.diff === "acc" ? "百分点" : "BPC"}`
      : `三值对 ${S.base} · 倍数`
    : m.title;
  let note = relative
    ? quality
      ? (m.diff === "acc" ? "正值有利于三值。" : "负值有利于三值。") + "阴影为按种子配对的 95% 区间。"
      : "大于 1 表示三值在此指标上占优。"
    : m.hint;
  if (S.metric === "params" && relative) note = "三值参数量除以参照参数量。更多参数本身无法保证学习质量。";
  const key = relative
    ? `<div class="legend"><span class="key act" style="--c:${COLOR.T3}"><i></i>三值 T3 对 ${S.base}</span><span class="sub">虚线为持平</span></div>`
    : legend();
  return `<div class="pair">${panel(heading, select + toggle, key, note)}${compareReadout()}</div>${comparisonTable()}${boundedPanel()}${trendPanel()}${arithmeticPanel()}${capacityPanel()}`;
}
function learningPage() {
  const a = current("T3"),
    b = current(S.base),
    g = points();
  const hits = g.map((x) =>
    modelRow(
      x.mode,
      [8, 7, 6.5].flatMap((p) => {
        const n = p * 10,
          ct = x["hits" + n];
        return [ct + " / " + x.n, ct ? integer(x["steps" + n]) : "—", ct ? f(x["seconds" + n], 2) : "—"];
      }),
    ),
  );
  const valselect = `<select aria-label="曲线指标" id="val"><option value="val_bpc" ${sel(S.val, "val_bpc")}>验证 BPC</option><option value="train_bpc" ${sel(S.val, "train_bpc")}>训练 BPC</option><option value="val_acc" ${sel(S.val, "val_acc")}>验证命中率</option></select>`;
  const main = panel(
    "学习过程",
    valselect +
      segment("clock", [
        [false, "已见字符"],
        [true, "计算秒数"],
      ]),
    legend(),
    S.clock
      ? "横轴累计稳定训练时间，不含初始 10 步、验证、选模和散热暂停。"
      : "训练损失取每 200 步的均值。验证分数取检查点时的完整验证段。",
  );
  const reached = a.hits70,
    focus = stat(
      "三值 · 验证集 PPL ≤ 7",
      reached ? integer(a.steps70) + "<small>步</small>" : "未达到",
      reached ? `${reached} / ${a.n} 次达到，显示达标者中位数` : "完整预算内没有检查点达标",
      reached ? "" : "neutral",
    );
  const rows =
    [a, b].map((x) => read(cell(x.mode), x.hits70 ? f(x.seconds70, 2) + " s" : "未达到")).join("") +
    read("三值裁剪比例", pct(a.clip)) +
    read("三值零权重比例", pct(a.zero_rate));
  const aside = side(
    focus,
    rows,
    "<strong>时间和样本分开看</strong><p>上方秒数为首次达标时的累计稳定计算时间。每 200 步检查一次，实际跨越阈值可能更早。</p>",
  );
  const tbl = table(
    ["模型", "≤ 8 次数", "步数", "秒", "≤ 7 次数", "步数", "秒", "≤ 6.5 次数", "步数", "秒"],
    hits,
    "验证集阈值",
  );
  return `<div class="pair">${main}${aside}</div>
 <article class="paper"><div class="section-head"><h2>达到相同困惑度，需要多少训练？</h2><span class="pill">每步 1,024 个目标字符</span></div>${tbl}
 <p class="help">首次在验证集达标后记录步数和秒数。只汇总达标运行，未达标以横线表示。达标次数不同时，不宜直接比较达标者的中位时间。</p></article>
 ${efficiencyPanel()}${targetPanel()}${sensitivityPanel()}
 <article class="paper"><div class="section-head"><h2>训练段到未见文本的变化</h2></div>
 ${table(
   ["模型", "末段训练 BPC", "末次验证 BPC", "最佳验证 BPC", "测试 BPC", "跨作者 BPC", "被裁剪步数占比"],
   g.map((q) =>
     modelRow(q.mode, [
       ...["final_train_bpc", "final_val_bpc", "best_val_bpc", "bpc", "ood_bpc"].map((k) => f(q[k], 4)),
       pct(q.clip),
     ]),
   ),
   "学习和迁移",
 )}
 <p class="help">末段训练损失包含 dropout，验证损失在评测模式计算。测试集与跨作者段使用验证集选中的部署模型。</p></article>`;
}
function sensitivityPanel() {
  if (!DATA.lr?.length) return "";
  const use = points().map((x) => DATA.lr.filter((q) => q.d === x.d && q.mode === x.mode));
  if (use.some((one) => one.length !== 4)) {
    return `<article class="paper"><h2>学习率对照</h2><p class="help">补充实验覆盖同参数宽度 192、512、1024、2048 和同容量 1、8 MiB。切到这些档位即可查看原峰值、半峰值与四分之一峰值的结果。</p></article>`;
  }
  const contrast = DATA.lr_pairs.find(
    (x) => x.kind === S.kind && x.level === now() && x.baseline === S.base && x.rate === "validation",
  );
  const comparison = contrast
    ? `<p class="help"><strong>各自按验证集选择后</strong>　T3 减 ${S.base} 的测试 BPC 为 ${signed(contrast.bpc_diff, 4)}，95% 配对区间 ${range(contrast.bpc_lo, contrast.bpc_hi, 4)}。三值在 ${contrast.bpc_wins} / ${contrast.n} 个种子中更低。</p>`
    : "";
  return `<article class="paper"><div class="section-head"><h2>换一个学习率，结论会变吗？</h2><span class="pill">探索性复测 · 测试困惑度</span></div>
 ${table(
   ["模型", "原峰值", "1/2 峰值", "1/4 峰值", "按验证集选择", "选原值 / 一半 / 四分之一", "选后裁剪比例"],
   use.map((arr) => {
     const z = arr.at(-1);
     return modelRow(z.mode, [
       ...arr.map((q) => f(q.ppl, 3)),
       [z.count_base, z.count_half, z.count_quarter].join(" / "),
       pct(z.clip),
     ]);
   }),
   "峰值学习率扫描",
 )}
 ${comparison}<p class="help">三种峰值都跑满固定步数。每个种子按验证损失选择峰值，再汇总测试结果。这个选择过程用了三倍训练预算。各候选的独立结果均保留。</p></article>`;
}
const PHASE = { train: "训练", prefill: "整段推理", decode: "逐字解码" };
const proc = (row, p = S.phase) => memoryMap.get([row.d, row.mode, p].join(":"));
function memoryPage() {
  const k = S.phase + "_mem",
    a = current("T3"),
    b = current(S.base),
    g = points();
  const t = S.phase === "train";
  const head = `<select id="phase" aria-label="显存阶段">${Object.entries(PHASE)
    .map(([k, n]) => `<option value="${k}" ${sel(S.phase, k)}>${n}</option>`)
    .join("")}</select>`;
  const title = PHASE[S.phase] + " · 工作区";
  const factor = b[k] / a[k],
    opp = proc(a) && proc(b) ? proc(b).dedicated_peak / proc(a).dedicated_peak : null;
  const aside = side(
    stat(
      "参照工作区 ÷ 三值工作区",
      f(factor, 2) + "<small>×</small>",
      factor >= 1 ? "三值工作区减少 " + pct(1 - 1 / factor) : "三值工作区增加 " + pct(1 / factor - 1),
      factor >= 1 ? "" : "neutral",
    ),
    [a, b].map((x) => read(cell(x.mode), bstr(x[k]))).join("") +
      read("文件大小比", f(b.bytes / a.bytes, 2) + " ×") +
      read("进程显存比", opp === null ? "—" : f(opp, 2) + " ×"),
    t
      ? "<strong>低位权重仍有训练成本</strong><p>主权重、梯度和两个 AdamW 矩均为 FP32，部分路径还保留半精度计算副本。</p>"
      : "<strong>实际工作区还包含缓冲</strong><p>逐字路径直接读压缩权重。整段路径另有分层解包缓冲、批量激活和库工作区。</p>",
  );
  const panelA = panel(
    title,
    head,
    legend(),
    "纵轴为显存工作区，使用对数刻度。点击曲线位置可以切换横向比较的档位。",
  );
  const top = Math.max(...g.map((x) => Math.max(proc(x)?.dedicated_peak || 0, x[k])));
  const permanent = (x) => (t ? 16 * x.params : x.resident);
  const sections = g
    .map((x) => {
      const w = permanent(x),
        b = x[k] - w,
        e = Math.max(0, (proc(x)?.dedicated_peak || 0) - x[k]);
      return `<div class="mem-row">${cell(x.mode)}<div class="track"><i class="w" style="width:${(100 * w) / top}%"></i><i style="width:${(100 * b) / top}%"></i><i class="extra" style="width:${(100 * e) / top}%"></i></div><span class="right">${bstr(x[k] + e)}</span></div>`;
    })
    .join("");
  return `<div class="pair">${panelA}${aside}</div>
 <article class="paper"><div class="section-head"><h2>显存都用在哪里？</h2><span class="pill">${tierLabel()}　·　${PHASE[S.phase]}</span></div>
 <div class="legend"><span class="key" style="--c:#00846f"><i></i>${t ? "参数、梯度与优化器" : "常驻权重"}</span><span class="key" style="--c:#90b7c7"><i></i>其他工作区</span><span class="key" style="--c:#c2d1da"><i></i>进程额外开销</span></div>
 <div class="bars">${sections}</div>
 <p class="help">进程额外开销按独立显存采样峰值减去工作区估计。显存以 1 MiB = 1,048,576 字节换算。共享系统内存单列，不与独立显存相加。</p></article>
 <article class="paper"><div class="section-head"><h2>从文件到整个进程</h2></div>
 ${table(
   [
     "模型",
     "文件大小",
     t ? "参数、梯度与优化器" : "常驻权重",
     "其他工作区",
     "工作区合计",
     "独立显存峰值",
     "共享内存峰值",
   ],
   g.map((x) => {
     const p = proc(x);
     return modelRow(x.mode, [
       bstr(x.bytes),
       bstr(permanent(x)),
       bstr(x[k] - permanent(x)),
       bstr(x[k]),
       p ? bstr(p.dedicated_peak) : "—",
       p ? bstr(p.shared_peak) : "—",
     ]);
   }),
   "工作区与进程采样",
 )}
 <p class="help">每个阶段由新进程重放。训练使用真实优化更新。推理保留的模型读取已选权重，其他模型使用同尺寸、同编码的初始化权重，只用于测量分配量。采样峰值包含上下文和驱动开销，未用它替代正式实验中的精度和速度。</p></article>`;
}
