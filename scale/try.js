let runner = null,
  bank = null,
  trialId = 0,
  loaded = "",
  inputText = "KING:\nWhat ";
function cancelDemo() {
  if (runner) {
    runner.terminate();
    runner = null;
  }
  loaded = "";
  trialId++;
}
function showChar(a) {
  return a === " " ? "␣" : a === "\n" ? "↵" : esc(a);
}
function demo() {
  cancelDemo();
  if (!bank) bank = JSON.parse($("#weights").textContent);
  const keys = Object.keys(bank);
  if (!keys.length) {
    $("#stage").innerHTML = '<div class="paper">实验权重尚未载入。</div>';
    return;
  }
  if (!keys.includes(S.src)) S.src = keys[0];
  $("#stage").innerHTML = `<article class="paper promptbox">
 <div class="section-head"><h2>输入一段英文</h2>
 <div class="metric-pick"><select id="trialset" aria-label="权重组合">${keys.map((k) => `<option value="${k}" ${sel(S.src, k)}>${k === "width" ? "同参数量 · 345,504 参数" : "同存储上限 · 1 MiB"}</option>`).join("")}</select><span class="pill">训练种子 101</span></div></div>
 <textarea id="prompt" spellcheck="false" maxlength="64" aria-label="英文前缀" rows="3"></textarea>
 <div class="row"><button data-example="0" type="button">人物对白</button><button data-example="1" type="button">一句叙述</button><button data-example="2" type="button">新的开头</button>
 <span class="sub" id="count"></span><button id="predict" class="primary" type="button">预测下一个字符</button></div>
 <p class="sub" id="worker-status" role="status"></p>
 </article>
 <div id="predictions" class="demo-grid"></div>
 <article class="paper">
 <div class="section-head"><h2>同一段输入，比较五种分布</h2></div>
 <p class="detail">点击下方字符可把它加到共同前缀，再看五个模型的下一步预测。␣ 表示空格，↵ 表示换行。较高的单次预测概率不代表测试集更准。浏览器按文件解包权重，使用本地 JavaScript 和逐字 KV 缓存，浮点舍入与 GPU 路径可能略有差别。</p>
 <div id="choices" class="row"></div>
 <details><summary>显示词表与文件说明</summary><p class="detail">允许以下字符，另包含换行和空格。</p><code style="word-break:break-all">${esc(DATA.vocab.trim())}</code>
 <p class="detail">测试用部署模型来自各自验证集上的最佳检查点。每个文件启动时会核验 TDL1 头、长度和 CRC32。输入上限 64 个字符，达到上限时请缩短输入。</p></details>
 </article>`;
  $("#prompt").value = inputText;
  $("#trialset").onchange = (e) => {
    inputText = $("#prompt").value;
    S.src = e.target.value;
    demo();
  };
  $("#prompt").oninput = () => {
    inputText = $("#prompt").value;
    updateCount();
    trialId++;
    $("#predict").disabled = false;
    $("#worker-status").textContent = "输入已改变。点击预测按钮更新结果。";
    $("#predictions").replaceChildren();
    $("#choices").replaceChildren();
  };
  $$(".promptbox [data-example]").forEach(
    (b) =>
      (b.onclick = () => {
        inputText = ["KING:\nWhat ", "I remember the ", "When the moon was "][Number(b.dataset.example)];
        $("#prompt").value = inputText;
        predict();
      }),
  );
  $("#predict").onclick = predict;
  updateCount();
  predict();
}
function updateCount() {
  $("#count").textContent = `${$("#prompt").value.length} / 64 字符`;
}
function predict() {
  inputText = $("#prompt").value;
  updateCount();
  const status = $("#worker-status"),
    submit = $("#predict");
  const seq = Array.from(inputText, (ch) => DATA.vocab.indexOf(ch));
  $("#predictions").replaceChildren();
  $("#choices").replaceChildren();
  if (!seq.length || seq.length > 64) {
    status.textContent = "请输入 1 到 64 个字符。";
    return;
  }
  if (seq.includes(-1)) {
    status.textContent =
      "词表不包含「" +
      Array.from(inputText)[seq.indexOf(-1)] +
      "」。请改用英文、空格、换行或词表内的标点。";
    return;
  }
  try {
    if (!runner) {
      const url = URL.createObjectURL(new Blob([$("#engine").textContent], { type: "text/javascript" }));
      runner = new Worker(url);
      URL.revokeObjectURL(url);
      runner.onerror = (e) => {
        status.textContent = "浏览器无法运行本地预测线程。";
        submit.disabled = false;
        cancelDemo();
      };
      runner.onmessage = (e) => {
        const { answers, error, id } = e.data;
        if (id !== trialId || S.page !== "try") return;
        submit.disabled = false;
        if (error) {
          status.textContent = error;
          cancelDemo();
          return;
        }
        status.textContent = "已完成本地预测。各列显示概率最高的五个字符。";
        const picks = new Set();
        $("#predictions").innerHTML = FMT.map((m) => {
          const result = answers[m];
          const sorted = result.probs
            .map((p, i) => [DATA.vocab[i], p])
            .sort((a, b) => b[1] - a[1])
            .slice(0, 5);
          sorted.slice(0, 3).forEach(([v]) => picks.add(v));
          return `<article class="paper" data-model="${m}">
       <h3>${dot(m)}${nameOf(m)}</h3>
       <div class="caption">d = ${result.d} · ${cnt(36 * result.d ** 2 + 143 * result.d)} 参数</div>
       <div class="next-char"><strong>${showChar(sorted[0][0])}</strong><small>${pct(sorted[0][1])}</small></div>
       <div class="probs">${sorted.map(([c, p]) => `<div class="barrow"><span>${showChar(c)}</span><div class="track"><i style="width:${100 * p}%;background:${COLOR[m]}"></i></div><span class="right">${pct(p)}</span></div>`).join("")}</div>
       </article>`;
        }).join("");
        for (const c of picks) {
          const b = document.createElement("button");
          b.innerHTML = showChar(c);
          b.type = "button";
          b.disabled = inputText.length >= 64;
          b.setAttribute("aria-label", "追加" + (c === " " ? "空格" : c === "\n" ? "换行" : c));
          b.onclick = () => {
            $("#prompt").value = inputText + c;
            predict();
          };
          $("#choices").append(b);
        }
      };
    }
    submit.disabled = true;
    status.textContent = "正在本地计算五个模型的预测…";
    runner.postMessage({ id: ++trialId, weights: loaded === S.src ? null : bank[S.src], seq });
    loaded = S.src;
  } catch (e) {
    status.textContent = "本地预测未能启动。" + e.message;
    submit.disabled = false;
    cancelDemo();
  }
}
configure();
