/* Small dependency-free helpers: tables, grouped horizontal bars, SVG line charts. */
const $ = (s, r = document) => r.querySelector(s);
const el = (tag, attrs = {}, html = "") => { const e = document.createElement(tag); Object.entries(attrs).forEach(([k, v]) => e.setAttribute(k, v)); e.innerHTML = html; return e; };
const fmt = (v, d = 3) => (v === null || v === undefined || isNaN(v)) ? "–" : Number(v).toFixed(d);

function table(target, headers, rows, numFrom = 1) {
  const t = el("table");
  t.innerHTML = "<thead><tr>" + headers.map((h, i) => `<th class="${i >= numFrom ? "num" : ""}">${h}</th>`).join("") + "</tr></thead><tbody>" +
    rows.map(r => "<tr>" + r.map((c, i) => `<td class="${i >= numFrom ? "num" : ""}">${c}</td>`).join("") + "</tr>").join("") + "</tbody>";
  target.innerHTML = ""; const w = el("div", { class: "tablewrap" }); w.appendChild(t); target.appendChild(w);
}

/* groups: [{label, bars:[{name,value,color,text}]}], max: axis max */
function hbars(target, groups, max = 1) {
  const names = []; groups.forEach(g => g.bars.forEach(b => { if (!names.find(n => n.name === b.name)) names.push({ name: b.name, color: b.color }); }));
  let h = '<div class="legend">' + names.map(n => `<span><i style="background:${n.color}"></i>${n.name}</span>`).join("") + "</div><div class=\"hbar\">";
  groups.forEach(g => {
    h += `<div><b>${g.label}</b></div><div>` + g.bars.map(b => `<div class="track"><div class="fill" style="width:${Math.max(2, 100 * b.value / max)}%;background:${b.color}">${b.text ?? fmt(b.value)}</div></div>`).join("") + "</div>";
  });
  target.innerHTML = h + "</div>";
}

/* series: [{name,color,points:[[x,y],...]}] */
function lineChart(target, series, o = {}) {
  const W = 720, H = 340, m = { l: 58, r: 20, t: 16, b: 52 };
  const xs = series.flatMap(s => s.points.map(p => p[0])), ys = series.flatMap(s => s.points.map(p => p[1]));
  const log = !!o.xlog, tx = x => log ? Math.log10(x) : x;
  const x0 = tx(Math.min(...xs)), x1 = tx(Math.max(...xs));
  const y0 = o.ymin ?? Math.min(...ys), y1 = o.ymax ?? Math.max(...ys);
  const X = x => m.l + (tx(x) - x0) / (x1 - x0 || 1) * (W - m.l - m.r);
  const Y = y => H - m.b - (y - y0) / (y1 - y0 || 1) * (H - m.t - m.b);
  let s = `<svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="${o.title || "chart"}">`;
  for (let i = 0; i <= 5; i++) { const v = y0 + (y1 - y0) * i / 5, y = Y(v); s += `<line x1="${m.l}" x2="${W - m.r}" y1="${y}" y2="${y}" stroke="#E9DFC6"/><text x="${m.l - 8}" y="${y + 4}" text-anchor="end" font-size="12" fill="#5a6580">${fmt(v, o.yd ?? 2)}</text>`; }
  [...new Set(xs)].forEach(x => { s += `<text x="${X(x)}" y="${H - m.b + 18}" text-anchor="middle" font-size="12" fill="#5a6580">${x}</text>`; });
  s += `<text x="${(W + m.l) / 2}" y="${H - 10}" text-anchor="middle" font-size="13" fill="#0F1B3D">${o.xlabel || ""}</text>`;
  s += `<text transform="translate(14 ${H / 2}) rotate(-90)" text-anchor="middle" font-size="13" fill="#0F1B3D">${o.ylabel || ""}</text>`;
  series.forEach(se => {
    s += `<polyline fill="none" stroke="${se.color}" stroke-width="3" stroke-linejoin="round" points="${se.points.map(p => X(p[0]) + "," + Y(p[1])).join(" ")}"/>`;
    se.points.forEach(p => { s += `<circle cx="${X(p[0])}" cy="${Y(p[1])}" r="4.5" fill="#fff" stroke="${se.color}" stroke-width="2.5"><title>${se.name}: x=${p[0]}, y=${fmt(p[1], 3)}</title></circle>`; });
    if (se.mark) { const p = se.points.find(q => q[0] === se.mark); if (p) s += `<circle cx="${X(p[0])}" cy="${Y(p[1])}" r="9" fill="none" stroke="${se.color}" stroke-width="3"/>`; }
  });
  s += "</svg><div class=\"legend\">" + series.map(se => `<span><i style="background:${se.color}"></i>${se.name}</span>`).join("") + "</div>";
  target.innerHTML = s;
}

function tabs(target, names, onSelect, first = 0) {
  target.innerHTML = ""; target.classList.add("tabs");
  names.forEach((n, i) => { const b = el("button", {}, n); b.onclick = () => { [...target.children].forEach(c => c.classList.remove("on")); b.classList.add("on"); onSelect(i); }; target.appendChild(b); if (i === first) b.classList.add("on"); });
  onSelect(first);
}
