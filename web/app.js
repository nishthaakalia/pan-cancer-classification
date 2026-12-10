/* Pan-Cancer study: results explorer. Data in web/data.js is built from the real data and quickstart results. */
const BLUE = "#3E6FD8", PERI = "#8FA8F0", NAVY = "#1E3A6E", COLORS = ["#3E6FD8", "#E58AA8", "#4FB0A0", "#F0A15A", "#7B6FD8"];
const Q = DATA.quickstart, pct = v => (100 * v).toFixed(2) + "%";

(function stats() {
  $("#stats").innerHTML = [
    [Q.n_samples, `tumours, ${Q.classes.length} cancer types`],
    [Q.n_genes.toLocaleString(), "genes with non-zero variance (quickstart)"],
    [pct(Q.baseline_cv.accuracy), "5-fold CV accuracy, in-fold gene selection (quickstart)"],
    [Q.baseline_cv.ece.toFixed(4), "expected calibration error (quickstart)"],
  ].map(([v, t]) => `<div class="card"><div class="stat">${v}<small>${t}</small></div></div>`).join("");
})();

// Key findings quoted from the paper / docs/results.md (study-level numbers), shown beside quickstart values
table($("#findings"), ["Question", "Study finding (paper, docs/results.md)"], [
  ["Does leaky gene selection inflate accuracy on real labels?", "Barely: at most <b>0.29 point</b> (≥ 20 genes). Softmax, 100 genes: <b>99.50%</b> leaky vs <b>99.48%</b> in-fold."],
  ["When is the leak visible?", "With permuted labels and small samples: <b>68.2% vs 19.9%</b> at n = 60."],
  ["Do the seven classifiers differ?", "No pair differs significantly (smallest Holm-adjusted p = <b>0.66</b>); equivalence within ±1 point for <b>10 of 15</b> non-naive-Bayes pairs."],
  ["Calibration", "Softmax pooled ECE <b>0.47%</b> (95% CI 0.25–0.83); random forest under-confident (ECE <b>2.7%</b>)."],
  ["Conformal coverage (softmax)", "<b>89.6 / 94.7 / 99.4%</b> at 90 / 95 / 99% nominal."],
  ["Data efficiency", "Linear models reach <b>99.4%</b> macro-F1 (±0.2) with <b>10</b> training tumours per class."],
], 99);

(function qs() {
  const lr = Q.leakage_real_labels, lp = Q.leakage_permuted_labels, cf = Q.conformal;
  table($("#qsTable"), ["Check", "Setting", "Quickstart result"], [
    ["Baseline", "5-fold CV, 100 ANOVA genes + logistic regression", `accuracy ${pct(Q.baseline_cv.accuracy)}, macro-F1 ${Q.baseline_cv.macro_f1.toFixed(4)}`],
    ["Leakage, real labels", "100 genes: leaky vs in-fold", `${pct(lr["100"].leaky_acc)} vs ${pct(lr["100"].infold_acc)}`],
    ["Leakage, permuted labels", "100 genes: leaky vs in-fold", `${pct(lp["100"].leaky_acc)} vs ${pct(lp["100"].infold_acc)} (majority class ${pct(Q.majority_class_rate)})`],
    ["Conformal coverage", "90 / 95 / 99% nominal", `${pct(cf["90"].coverage)} / ${pct(cf["95"].coverage)} / ${pct(cf["99"].coverage)}`],
  ], 99);
})();

const panel = $("#panel");
const views = [
  function efficiency() {
    panel.innerHTML = `<h3>Data efficiency: how many tumours per class do you need?</h3><p>Drag the slider to choose the number of training tumours per cancer type (quickstart, mean of repeated runs on a fixed held-out set).</p>
      <div class="controls"><label>Training tumours per class: <b id="nv"></b> <input id="n" type="range" min="0" max="0" value="0"></label></div><div id="chart"></div><div id="txt"></div>`;
    const de = Q.data_efficiency, ks = Object.keys(de).map(Number).sort((a, b) => a - b);
    $("#n").max = ks.length - 1; $("#n").value = 2;
    const draw = () => {
      const k = ks[+$("#n").value]; $("#nv").textContent = k;
      lineChart($("#chart"), [{ name: "macro-F1 (held-out)", color: BLUE, mark: k, points: ks.map(n => [n, de[n].macro_f1_mean]) }], { xlog: true, ymin: 0.9, ymax: 1, xlabel: "training tumours per class", ylabel: "macro-F1", yd: 3 });
      $("#txt").innerHTML = `With <b>${k}</b> tumours per class: macro-F1 = <b>${de[k].macro_f1_mean.toFixed(4)}</b> ± ${de[k].macro_f1_sd.toFixed(4)}.`;
    };
    $("#n").oninput = draw; draw();
  },
  function leakage() {
    panel.innerHTML = `<h3>Leaky vs in-fold gene selection</h3><p>Selecting genes on all samples before cross-validation lets test samples influence the model. With permuted (meaningless) labels there is nothing to learn, so any advantage of the leaky pipeline over the in-fold pipeline is bias.</p>
      <div class="controls"><label>Labels <select id="lab"><option value="leakage_real_labels">real labels</option><option value="leakage_permuted_labels">permuted labels</option></select></label></div><div id="chart"></div><div id="txt"></div>`;
    const draw = () => {
      const d = Q[$("#lab").value];
      hbars($("#chart"), Object.keys(d).map(k => ({ label: `${k} genes`, bars: [
        { name: "leaky selection", value: d[k].leaky_acc, color: BLUE, text: pct(d[k].leaky_acc) },
        { name: "in-fold selection", value: d[k].infold_acc, color: PERI, text: pct(d[k].infold_acc) }] })), 1);
      $("#txt").innerHTML = $("#lab").value.includes("perm") ? `Majority-class rate: <b>${pct(Q.majority_class_rate)}</b>. At 100 genes the leaky pipeline scores <b>${(100 * (Q.leakage_permuted_labels["100"].leaky_acc - Q.leakage_permuted_labels["100"].infold_acc)).toFixed(1)} points</b> higher than the in-fold pipeline although the labels carry no signal.` : "With real labels the gap is small once enough genes are used.";
    };
    $("#lab").onchange = draw; draw();
  },
  function conformal() {
    panel.innerHTML = `<h3>Split-conformal prediction</h3><p>Choose a nominal coverage; the table shows the empirical coverage reached in the quickstart (mean of repeated splits) and the average prediction-set size.</p>
      <div class="controls"><label>Nominal coverage <select id="nom"><option>90</option><option selected>95</option><option>99</option></select> %</label></div><div id="chart"></div>`;
    const draw = () => {
      const c = Q.conformal[$("#nom").value];
      $("#chart").innerHTML = `<div class="grid"><div class="card"><div class="stat">${pct(c.coverage)}<small>empirical coverage at ${$("#nom").value}% nominal</small></div></div><div class="card"><div class="stat">${c.mean_set_size.toFixed(3)}<small>mean prediction-set size (labels)</small></div></div></div>`;
    };
    $("#nom").onchange = draw; draw();
  },
  function map() {
    const P = DATA.pca, M = DATA.markers;
    panel.innerHTML = `<h3>Tumour map (PCA of 2,000 most variable genes)</h3><p>Each dot is one of the ${P.points.length} tumours. Pick a cancer type below to highlight it and see its strongest marker genes.</p>
      <div class="controls"><label>Highlight <select id="cls"><option value="-1">all</option>${P.classes.map((c, i) => `<option value="${i}">${c}</option>`).join("")}</select></label></div><div id="chart"></div><div id="mk"></div>`;
    const draw = () => {
      const hi = +$("#cls").value, W = 720, H = 380, m = 30;
      const xs = P.points.map(p => p[0]), ys = P.points.map(p => p[1]);
      const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
      const X = v => m + (v - x0) / (x1 - x0) * (W - 2 * m), Y = v => H - m - (v - y0) / (y1 - y0) * (H - 2 * m);
      let s = `<svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="PCA map of tumours coloured by cancer type"><rect x="0" y="0" width="${W}" height="${H}" fill="#f7faff" rx="12"/>`;
      P.points.forEach(p => { const on = hi < 0 || hi === p[2]; s += `<circle cx="${X(p[0])}" cy="${Y(p[1])}" r="${on ? 4 : 2.5}" fill="${COLORS[p[2]]}" opacity="${on ? .85 : .18}"><title>${P.classes[p[2]]}</title></circle>`; });
      s += `<text x="${W / 2}" y="${H - 8}" text-anchor="middle" font-size="12" fill="#1E3A6E">PC1 (${(100 * P.explained[0]).toFixed(1)}% of variance)</text><text transform="translate(12 ${H / 2}) rotate(-90)" text-anchor="middle" font-size="12" fill="#1E3A6E">PC2 (${(100 * P.explained[1]).toFixed(1)}%)</text></svg>`;
      s += `<div class="legend">${P.classes.map((c, i) => `<span><i style="background:${COLORS[i]}"></i>${c} (n = ${M.n[c]})</span>`).join("")}</div>`;
      $("#chart").innerHTML = s;
      if (hi >= 0) {
        const c = P.classes[hi];
        $("#mk").innerHTML = `<h4>Top marker genes for ${c} (standardised difference vs all other tumours)</h4>`;
        const d = el("div"); $("#mk").appendChild(d);
        table(d, ["Gene (anonymised index)", "Effect size", ...P.classes.map(k => `mean ${k}`)], M.by_class[c].map(g => [g.gene, g.effect.toFixed(2), ...g.means.map(v => v.toFixed(2))]));
      } else $("#mk").innerHTML = "";
    };
    $("#cls").onchange = draw; draw();
  },
];
tabs($("#tabs"), ["Data efficiency", "Leakage audit", "Conformal prediction", "Tumour map"], i => views[i]());
