/* Reads window.DATA (written by src/visualization/export.py). No build step, no network. */
(() => {
  const D = window.DATA, $ = (id) => document.getElementById(id);
  if (!D) { document.body.textContent = "No data found. Run: python -m src.visualization.export"; return; }

  const NLON = 360 / D.deg, NLAT = 180 / D.deg;
  // Lower edge of each class (probability) and its colour: one hue, brighter = higher.
  const CLASSES = [[0.01, "#1757ac"], [0.02, "#1b64be"], [0.05, "#257de0"], [0.1, "#338ced"], [0.2, "#6aabf1"], [0.4, "#9dc8f7"], [0.7, "#cce3fd"]];
  const EVENT = "#e76624";
  const pct = (p) => p < 0.001 ? "under 0.1%" : (p * 100).toFixed(p < 0.1 ? 1 : 0) + "%";
  const cellAt = (lat, lon) => Math.min(NLAT - 1, Math.floor((lat + 90) / D.deg)) * NLON + Math.floor(((lon + 180) % 360) / D.deg) % NLON;
  const centre = (c) => [-90 + (Math.floor(c / NLON) + 0.5) * D.deg, -180 + (c % NLON + 0.5) * D.deg];
  const coord = (c) => { const [a, o] = centre(c); return `${Math.abs(a)}°${a < 0 ? "S" : "N"} ${Math.abs(o)}°${o < 0 ? "W" : "E"}`; };
  const esc = (s) => String(s).replace(/[&<>"]/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[ch]));
  const place = (c) => D.places[c] || coord(c);
  const prob = (c) => D.p[S.year][c] / 1e4;
  const next = D.years[D.years.length - 1];

  const S = { year: next, minp: 0.01, from: D.lastYear, to: D.lastYear, minm: D.minMag, events: true, cell: null };

  // ---- globe -------------------------------------------------------------
  const canvas = document.createElement("canvas");
  canvas.width = 4096; canvas.height = 2048;
  const g2 = canvas.getContext("2d");
  const X = (lon) => (lon + 180) / 360 * canvas.width, Y = (lat) => (90 - lat) / 180 * canvas.height;

  const globe = Globe()($("globe")).backgroundColor("rgba(0,0,0,0)").showAtmosphere(false)
    .pointLat((d) => d[1]).pointLng((d) => d[2]).pointAltitude(0.004)
    .pointRadius((d) => 0.12 + 0.13 * Math.pow(1.75, d[3] - 5.5)).pointColor(() => EVENT).pointResolution(10)
    .pointsMerge(true).pointsTransitionDuration(0)
    .pathPoints((d) => d).pathPointLat((p) => p[0]).pathPointLng((p) => p[1]).pathPointAlt(0.006)
    .pathColor(() => "#ffffff").pathStroke(1.5).pathTransitionDuration(0);
  globe.pointOfView({ lat: 5, lng: 135, altitude: 2.3 });
  const ctl = globe.controls();
  ctl.autoRotateSpeed = 0.5;

  function paint() {
    g2.fillStyle = "#101418"; g2.fillRect(0, 0, canvas.width, canvas.height);
    g2.fillStyle = "#24282d"; land("fill");
    const p = D.p[S.year];
    for (let c = 0; c < p.length; c++) {
      const v = p[c] / 1e4;
      if (v < S.minp) continue;
      let k = 0;
      while (k + 1 < CLASSES.length && v >= CLASSES[k + 1][0]) k++;
      const r = Math.floor(c / NLON), q = c % NLON, w = canvas.width / NLON, h = canvas.height / NLAT;
      g2.fillStyle = CLASSES[k][1];
      g2.fillRect(q * w, canvas.height - (r + 1) * h, w + 0.5, h + 0.5);
    }
    g2.strokeStyle = "rgba(239,239,239,.55)"; g2.lineWidth = 1.5; land("stroke");
    globe.globeImageUrl(canvas.toDataURL("image/png"));
  }
  function land(op) {
    for (const ring of D.land) {
      g2.beginPath();
      for (let i = 0; i < ring.length; i += 2) g2[i ? "lineTo" : "moveTo"](X(ring[i] / 10), Y(ring[i + 1] / 10));
      g2[op]();
    }
  }
  function drawEvents() {
    const ev = S.events ? D.events.filter((e) => e[0] >= S.from && e[0] <= S.to && e[3] >= S.minm) : [];
    globe.pointsData(ev);
    $("evNote").textContent = S.events ? `${ev.length.toLocaleString("en")} recorded earthquakes shown.` : "Hidden.";
  }
  function outline() {
    if (S.cell === null) { globe.pathsData([]); return; }
    const [a, o] = centre(S.cell), h = D.deg / 2;
    globe.pathsData([[[a - h, o - h], [a - h, o + h], [a + h, o + h], [a + h, o - h], [a - h, o - h]]]);
  }

  // ---- panels ------------------------------------------------------------
  function bars(counts) {
    const n = D.lastYear - D.firstYear + 1, W = 340, H = 90, bw = W / n, max = Math.max(1, ...counts.map((c) => c[1]));
    const rect = counts.map(([i, v]) => `<rect x="${(i * bw + 0.5).toFixed(1)}" y="${(H - 18 - v / max * (H - 34)).toFixed(1)}" width="${(bw - 1).toFixed(1)}" height="${(v / max * (H - 34)).toFixed(1)}" fill="${EVENT}"><title>${D.firstYear + i}: ${v}</title></rect>`).join("");
    return `<svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="Earthquakes per year in this cell"><line x1="0" x2="${W}" y1="${H - 18}" y2="${H - 18}" stroke="#474747"/>${rect}<text x="0" y="${H - 4}">${D.firstYear}</text><text x="${W}" y="${H - 4}" text-anchor="end">${D.lastYear}</text><text x="0" y="10">most in a year: ${counts.length ? max : 0}</text></svg>`;
  }
  function showCell() {
    const c = S.cell, el = $("cell");
    if (c === null) { el.innerHTML = "<h2>Cell details</h2><p class='muted'>Select a cell on the globe or in the table below.</p>"; return; }
    const p = prob(c), rank = D.p[S.year].reduce((n, v) => n + (v > D.p[S.year][c]), 0), h = D.hist[c] || [];
    const total = h.reduce((s, x) => s + x[1], 0), last = h.length ? D.firstYear + h[h.length - 1][0] : null;
    const range = S.year === next ? `<p class="muted">Range across refitted models: ${pct(D.lo[c] / 1e4)} to ${pct(D.hi[c] / 1e4)}. It covers model fitting only, not every source of error.</p>` : "";
    const seen = h.find((x) => D.firstYear + x[0] === S.year);
    const outcome = S.year <= D.lastYear ? `<p>Recorded in ${S.year}${S.year === D.lastYear ? " so far" : ""}: ${seen ? seen[1] : "none"}.</p>` : "";
    el.innerHTML = `<h2>${esc(place(c))}</h2><p class="muted">${coord(c)}, ${D.deg}° cell</p>
      <div class="big">${pct(p)}</div><p>estimated chance of at least one M${D.minMag}+ earthquake in ${S.year}</p>${range}
      <p>From its past frequency alone: ${pct(D.base[S.year][c] / 1e4)}. Rank ${(rank + 1).toLocaleString("en")} of ${D.p[S.year].length.toLocaleString("en")} cells.</p>${outcome}
      <p>${total ? `${total} recorded M${D.minMag}+ since ${D.firstYear}, most recently in ${last}.` : `No recorded M${D.minMag}+ since ${D.firstYear}.`}</p>${bars(h)}`;
  }
  function showTop() {
    const p = D.p[S.year];
    const idx = Array.from(p.keys()).sort((a, b) => p[b] - p[a]).slice(0, 12);
    $("top").tBodies[0].innerHTML = idx.map((c) => `<tr data-cell="${c}"><td><button>${esc(place(c))}</button><br><small>${coord(c)}</small></td><td>${pct(p[c] / 1e4)}</td><td>${pct(D.base[S.year][c] / 1e4)}</td></tr>`).join("");
  }
  function titles() {
    $("title").textContent = S.year === next ? `Chance of an M${D.minMag}+ earthquake in ${next}` : `Forecast for ${S.year}, made with data to ${S.year - 1}`;
    $("subtitle").textContent = `Probability per ${D.deg}° cell over 12 months. A statistical estimate from past activity, not a prediction of any earthquake.`;
    $("yearNote").textContent = S.year === next ? `Uses the catalog to ${D.catalogEnd}. The outcome is not known.`
      : `A past forecast. The model saw nothing from ${S.year} or later, so you can compare it with what was recorded.`;
  }
  function pick(c, fly) {
    S.cell = c; outline(); showCell();
    if (fly) { const [lat, lng] = centre(c); globe.pointOfView({ lat, lng, altitude: 1.6 }, matchMedia("(prefers-reduced-motion: reduce)").matches ? 0 : 700); }
  }
  function refreshYear() { paint(); titles(); showTop(); showCell(); }

  // ---- controls ----------------------------------------------------------
  const fill = (id, items, value) => { $(id).innerHTML = items.map(([v, t]) => `<option value="${v}">${t}</option>`).join(""); $(id).value = value; };
  fill("year", [...D.years].reverse().map((y) => [y, y === next ? `${y} (next 12 months)` : y]), S.year);
  fill("minp", CLASSES.map(([v]) => [v, `${v * 100}% and higher`]), S.minp);
  const ys = Array.from({ length: D.lastYear - D.firstYear + 1 }, (_, i) => [D.lastYear - i, D.lastYear - i]);
  fill("from", ys, S.from); fill("to", ys, S.to);
  fill("minm", [5.5, 6, 6.5, 7, 7.5, 8].map((m) => [m, `M${m.toFixed(1)}`]), S.minm);

  $("year").onchange = (e) => {
    S.year = +e.target.value;
    S.from = S.to = Math.min(S.year, D.lastYear); $("from").value = $("to").value = S.from;
    refreshYear(); drawEvents();
  };
  $("minp").onchange = (e) => { S.minp = +e.target.value; paint(); legend(); };
  $("minm").onchange = (e) => { S.minm = +e.target.value; drawEvents(); };
  $("from").onchange = (e) => { S.from = +e.target.value; if (S.to < S.from) $("to").value = S.to = S.from; drawEvents(); };
  $("to").onchange = (e) => { S.to = +e.target.value; if (S.from > S.to) $("from").value = S.from = S.to; drawEvents(); };
  $("showEv").onchange = (e) => { S.events = e.target.checked; drawEvents(); };
  $("spin").onchange = (e) => { ctl.autoRotate = e.target.checked; };
  $("top").onclick = (e) => { const tr = e.target.closest("tr[data-cell]"); if (tr) pick(+tr.dataset.cell, true); };

  const stage = $("stage"), tip = $("tip");
  // Own click test: also works when a marker covers the cell, and ignores the end of a drag.
  let down = null;
  stage.addEventListener("pointerdown", (e) => { down = [e.clientX, e.clientY]; }, true);
  stage.addEventListener("click", (e) => {
    if (e.target.tagName !== "CANVAS" || !down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 5) return;
    const r = $("globe").getBoundingClientRect(), at = globe.toGlobeCoords(e.clientX - r.left, e.clientY - r.top);
    if (at) pick(cellAt(at.lat, at.lng), false);
  }, true);
  stage.addEventListener("mousemove", (e) => {
    const r = $("globe").getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
    const at = e.target.tagName === "CANVAS" && globe.toGlobeCoords(x, y);
    if (!at) { tip.style.display = "none"; return; }
    const c = cellAt(at.lat, at.lng);
    tip.innerHTML = `${esc(place(c))}<br>${pct(prob(c))} in ${S.year}`;
    tip.style.display = "block";
    tip.style.left = Math.max(0, Math.min(x + 14, r.width - 270)) + "px"; tip.style.top = $("globe").offsetTop + Math.min(y + 14, r.height - 60) + "px";
  });
  stage.addEventListener("mouseleave", () => { tip.style.display = "none"; });

  const legend = () => $("legend").innerHTML = `Forecast probability in 12 months<div class="ramp">${CLASSES.map(([v, col]) => `<div><i style="background:${col}"></i>${v * 100}%+</div>`).join("")}</div>
    <small>Unshaded: below ${S.minp * 100}%, not zero.</small><br>
    Recorded earthquakes${[5.5, 6.5, 7.5].map((m, i) => `<span class="dot" style="width:${5 + i * 4}px;height:${5 + i * 4}px"></span>M${m}`).join("")}`;

  $("verdict").textContent = D.verdict;
  $("scores").innerHTML = `<thead><tr><th>${esc(D.scores.head[0])}</th>${D.scores.head.slice(1).map((h) => `<th>${esc(h)}</th>`).join("")}</tr></thead><tbody>${D.scores.rows.map((r) => `<tr>${r.map((v) => `<td>${esc(v)}</td>`).join("")}</tr>`).join("")}</tbody>`;
  $("scoreNote").textContent = D.scores.note;

  const size = () => globe.width($("globe").clientWidth).height($("globe").clientHeight);
  addEventListener("resize", size); size();
  legend(); refreshYear(); drawEvents();
})();
