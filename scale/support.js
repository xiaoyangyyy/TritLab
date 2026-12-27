function efficiencyPanel() {
  const group = DATA.efficiency.filter((x) => x.kind === S.kind && x.level === now());
  if (!group.length) return "";
  const rows = group.map((r) =>
    modelRow(r.mode, [
      r.reached + " / " + r.n,
      integer(r.last_step),
      integer(r.chosen_step),
      f(r.val_ppl, 3),
      signed(r.time_diff, 4),
      f(r.trajectory_ppl, 3),
      f(r.active_s, 2) + " s",
    ]),
  );
  return `<article class="paper"><div class="section-head"><h2>给所有模型相同的训练时间</h2><span class="pill">本档上限 ${f(group[0].time_cap_s, 3)} 秒</span></div>
 ${table(["模型", "可评分次数", "末次步数", "选中步数", "限时验证 PPL", "三值减本行 BPC", "全程验证 PPL¹", "完成全程用时"], rows, "同样的训练时间")}
 <p class="help">本档所有运行中最先完成 2,400 步的用时为上限。每次只看时限内已完成的验证点，取最佳验证分数。步数与用时取中位数，如果有种子来不及完成第一个验证点，该格式限时分数留空。这里计入初始 10 步、图构建与训练段同步墙钟，排除验证、导出和散热暂停。</p>
 <p class="help">¹ 全程分数把等间隔的 12 个验证点与各个种子的 BPC 平均，再换算为 PPL。这个分数可观察整个学习过程，受前期学习速度影响。以上两列只依据验证段。</p></article>`;
}
function pairedSpeedPanel() {
  if (!pairAt() || !Number.isFinite(pairAt().train_tps_paired_lo)) return "";
  const rows = [];
  for (const m of FMT.slice(0, -1)) {
    const r = pairAt(now(), m);
    for (const [key, title] of [
      ["train_tps", "训练"],
      ["prefill_tps", "整段"],
      ["decode_tps", "逐字"],
    ]) {
      const a = current(m),
        t = current("T3");
      const spread = (x) => integer(x[key + "_min"]) + " – " + integer(x[key + "_max"]);
      rows.push(
        modelRow(m, [
          title,
          spread(a),
          spread(t),
          f(r[key + "_ratio"], 3) + " ×",
          f(r[key + "_paired_geomean"], 3) + " ×",
          "[" + f(r[key + "_paired_lo"], 3) + ", " + f(r[key + "_paired_hi"], 3) + "]",
          r[key + "_wins"] + " / " + r.n,
        ]),
      );
    }
  }
  return `<details id="paired-speed"><summary>三值的提速在各次训练中稳定吗？</summary>
  ${table(["参照", "阶段", "参照字符 / 秒", "三值字符 / 秒", "中位数比", "配对几何均值", "配对 95% 区间", "三值更快"], rows, "吞吐量比与观测范围")}
  <p class="help">前两组速度为跨种子的最小至最大值。主图采用两组吞吐中位数之比。这里额外把同种子三值吞吐除以参照吞吐，取 log₂ 后计算均值和 t 区间，再换回倍数。区间跨过 1 时，测量仍容许相反的速度排序。计时还受温度、频率和其他任务影响。</p></details>`;
}
function uncertainty() {
  if (!(DATA.resample_1024?.length && DATA.resample_4096?.length)) return "";
  const rows = [];
  for (const m of FMT.slice(0, -1)) {
    const pair = pairAt(now(), m);
    for (const split of ["test", "dickens"]) {
      const metric = split === "test" ? "bpc" : "ood_bpc";
      const blocks = [1024, 4096].map((span) => {
        const z = DATA["resample_" + span].find(
          (q) => q.kind === S.kind && q.level === now() && q.baseline === m && q.split === split,
        );
        return z ? range(z.low, z.high, 4) : "—";
      });
      rows.push(
        modelRow(m, [
          split === "test" ? "测试段" : "跨作者",
          signed(pair[metric + "_diff"], 4),
          range(pair[metric + "_lo"], pair[metric + "_hi"], 4),
          ...blocks,
        ]),
      );
    }
  }
  return `<details id="intervals"><summary>换一批训练种子和测试段落，差异还稳吗？</summary>
 ${table(["参照", "语料", "三值 BPC 差", "仅训练种子", "1,024 字符窗口", "4,096 字符窗口"], rows, "配对差的不确定性")}
 <p class="help">负值有利于三值。第一组 95% 区间只考虑六个种子的波动。后两组保留模型间的配对，同时重抽训练种子和连续文本窗口，各重复 4,096 次，取中间 95%。区间跨过 0 时，当前样本仍容许相反方向的差异。窗口均来自同一段文字。</p></details>`;
}
const arithmeticTiers = {
  p345k: "34.6 万参数",
  d64: "15.7 万参数 · 仅 T3",
  d192: "135 万参数 · 仅 T3",
  d384: "536 万参数 · 仅 T3",
  d768: "2,134 万参数 · 仅 T3",
  d1024: "3,790 万参数",
  d2048: "1.51 亿参数",
  oneMiB: "1 MiB 同上限",
  largeSlot: "32 MiB 同上限",
};
function arithmeticPanel() {
  if (!DATA.integer_paths?.length) return "";
  const first =
    S.kind === "slot"
      ? now() >= 32 * 1048576
        ? "largeSlot"
        : "oneMiB"
      : now() === 96
        ? "p345k"
        : "d" + now();
  const choices = Object.keys(arithmeticTiers).filter((k) => DATA.integer_paths.some((r) => r.tier === k));
  const sortTier = (k) => ({ oneMiB: 9998, largeSlot: 9999, p345k: 96 })[k] ?? Number(k.slice(1));
  choices.sort((a, b) => sortTier(a) - sortTier(b));
  const selected = choices.includes(first) ? first : choices.includes("d2048") ? "d2048" : choices[0];
  return `<article class="paper">
 <div class="section-head"><h2>换用整数乘法，会更快吗？</h2>
 <select id="int-tier" aria-label="独立的推理算子实验档位">${choices.map((k) => `<option value="${k}" ${sel(selected, k)}>${arithmeticTiers[k]}</option>`).join("")}</select></div>
 <p class="help">独立补测 · 固定种子 101 的同一组权重，只替换推理算子。每轮重复测量七组，共四轮。倍数均相对本表同一模型的主路径，超过 1 表示更快。</p>
 <div id="int-result" aria-live="polite"></div>
 <details><summary>整数算子和主实验的差别</summary>
 <p class="help">主实验整段推理将量化投影按层展开为半精度。逐字解码直接读取打包权重。A8 路径将激活动态量化到 8 位，整段执行 INT8 矩阵乘法，逐字用 DP4A 指令。T3 仍只有三种权重码。A4 用 4 位激活和 4 位矩阵指令。这些路径都在 32 位整数中累加投影，再乘缩放因子。词嵌入、归一化与注意力保留原有精度。BLAS 只改用 cuBLAS 执行浮点逐字投影。</p>
 <p class="help">PPL 来自整段评测。新的激活精度未单独训练或校准。这里衡量本机在指定批量和输入长度下的实现，不能推算原生三进制硬件性能。</p>
 </details></article>`;
}
function bindArithmetic() {
  const select = $("#int-tier");
  if (!select) return;
  function change() {
    const entries = DATA.integer_paths.filter((x) => x.tier === select.value);
    const labels = { main: "主路径", A8: "激活 INT8", A4: "激活 INT4", BLAS: "cuBLAS" };
    const rows = entries.map((x) =>
      modelRow(x.mode, [
        labels[x.variant],
        f(x.ppl, 3),
        signed(100 * x.ppl_change, 2) + "%",
        integer(x.prefill_tps),
        f(x.prefill_ratio, 2) + " ×",
        integer(x.decode_tps),
        f(x.decode_ratio, 2) + " ×",
        bstr(x.decode_memory),
      ]),
    );
    $("#int-result").innerHTML =
      table(
        [
          "模型",
          "算子",
          "测试 PPL",
          "PPL 变化",
          "整段 / 秒",
          "整段倍数",
          "逐字 / 秒",
          "逐字倍数",
          "逐字工作区",
        ],
        rows,
        "激活精度与实际整数乘法",
      ) +
      (entries.some((x) => !x.matched_hash)
        ? '<p class="help">有重训模型未逐字节复现初次权重，算子之间仍使用同一份文件。详见导出数据。</p>'
        : "");
  }
  select.onchange = change;
  change();
}
