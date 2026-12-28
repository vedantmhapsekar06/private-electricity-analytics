"use strict";
const $ = (s) => document.querySelector(s), $$ = (s) => [...document.querySelectorAll(s)];
const EPS = [0.5, 1, 2, 4, 8];
const RAW = "var(--raw)", PRIV = "var(--priv)", THIRD = "var(--third)";
const num = (x, d = 0) => x.toLocaleString("en-IN", { maximumFractionDigits: d, minimumFractionDigits: d });
const pct = (x, d = 1) => num(x * 100, d) + "%";
const hours = [...Array(24).keys()].map((h) => `${String(h).padStart(2, "0")}:00`);
const longDate = (s) => new Date(s + "T00:00").toLocaleDateString("en-IN", { weekday: "long", day: "numeric", month: "long", year: "numeric" });

function make(ns, tag, attrs, kids) {
  const n = ns ? document.createElementNS(ns, tag) : document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  n.append(...kids.filter((k) => k !== null && k !== undefined));
  return n;
}
const el = (tag, attrs = {}, ...kids) => make(null, tag, attrs, kids);
const svg = (tag, attrs = {}, ...kids) => make("http://www.w3.org/2000/svg", tag, attrs, kids);

async function api(path, params = {}) {
  const r = await fetch(`/api/${path}?${new URLSearchParams(params)}`);
  if (!r.ok) throw new Error(typeof (await r.clone().json()).detail === "string" ? (await r.json()).detail : "The server could not answer that request");
  return r.json();
}
function tiles(target, list) {
  $(target).replaceChildren(...list.map(([label, value, sub]) => el("div", { class: "tile" },
    el("div", { class: "label" }, label), el("div", { class: "value" }, value), sub ? el("div", { class: "sub" }, sub) : null)));
}
function table(target, head, rows, text = 1) {
  const cell = (tag, v, i) => el(tag, i >= text ? { class: "n" } : {}, v);
  $(target).replaceChildren(el("thead", {}, el("tr", {}, ...head.map((h, i) => cell("th", h, i)))),
    el("tbody", {}, ...rows.map((r) => el("tr", {}, ...r.map((v, i) => cell("td", v, i))))));
}

/* Line chart: hover or arrow keys read values; a table underneath holds the same numbers.
   opts: labels, series [{name, values, color, dash}], band {name, low, high}, unit, ticks, tracks [{name, on}], digits, zero */
function lines(target, opts) {
  const tracks = opts.tracks || [], W = 1000, L = tracks.length ? 118 : 52, R = 16, T = 10, H = 280, n = opts.labels.length;
  const all = [...opts.series.flatMap((s) => s.values), ...(opts.band ? opts.band.high : [])];
  const raw = Math.max(...all, 1e-6), low = Math.min(0, ...all);
  const mag = 10 ** Math.floor(Math.log10((raw - low) / 4)), step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => (raw - low) / s <= 5);
  const top = Math.ceil(raw / step) * step, bot = Math.floor(low / step) * step;
  const x = (i) => L + (i / (n - 1)) * (W - L - R), y = (v) => T + (1 - (v - bot) / (top - bot)) * (H - T);
  const total = H + 26 + tracks.length * 26;
  const s = svg("svg", { viewBox: `0 0 ${W} ${total}`, role: "img", "aria-label": opts.alt, tabindex: 0 });
  for (let v = bot; v <= top + step / 2; v += step) {
    s.append(svg("line", { x1: L, x2: W - R, y1: y(v), y2: y(v), stroke: Math.abs(v) < step / 1e6 ? "#aab4c0" : "#e8ecf1" }),
      svg("text", { x: L - 8, y: y(v) + 4, "text-anchor": "end" }, num(v, step < 1 ? (step < 0.1 ? 2 : 1) : 0)));
  }
  opts.labels.forEach((t, i) => { if (i % (opts.every || 3) === 0) s.append(svg("text", { x: x(i), y: H + 18, "text-anchor": "middle" }, t)); });
  if (opts.band) s.append(svg("path", { fill: "#dfe5ec", d: "M" + opts.band.high.map((v, i) => `${x(i)},${y(v)}`).join("L") + "L" + opts.band.low.map((v, i) => `${x(i)},${y(v)}`).reverse().join("L") + "Z" }));
  for (const q of opts.series) s.append(svg("path", { fill: "none", stroke: q.color, "stroke-width": 2.5, "stroke-linejoin": "round", ...(q.dash ? { "stroke-dasharray": "7 5" } : {}), d: "M" + q.values.map((v, i) => `${x(i)},${y(v)}`).join("L") }));
  tracks.forEach((t, k) => {
    const yy = H + 34 + k * 26, w = (W - L - R) / (n - 1);
    s.append(svg("rect", { x: L, y: yy, width: W - L - R, height: 16, fill: "#f0f3f7", rx: 3 }), svg("text", { x: L - 8, y: yy + 12, "text-anchor": "end" }, t.name));
    for (let i = 0; i < n; i++) if (t.on[i]) {
      let j = i; while (j + 1 < n && t.on[j + 1]) j++;
      s.append(svg("rect", { x: Math.max(L, x(i) - w / 2), y: yy, width: Math.min(W - R, x(j) + w / 2) - Math.max(L, x(i) - w / 2), height: 16, fill: "#5a6675", rx: 3 }));
      i = j;
    }
  });
  const cross = svg("line", { y1: T, y2: total - 8, stroke: "#5a6675", visibility: "hidden" });
  s.append(cross);
  const fmt = (v) => `${num(v, opts.digits ?? 2)} ${opts.unit}`.trim();
  const tip = $("#tip"); let at = 0;
  const show = (i) => {
    at = Math.max(0, Math.min(n - 1, i));
    const box = s.getBoundingClientRect(), k = box.width / W;
    cross.setAttribute("x1", x(at)); cross.setAttribute("x2", x(at)); cross.setAttribute("visibility", "visible");
    tip.replaceChildren(el("strong", {}, opts.tipLabel ? opts.tipLabel(opts.labels[at]) : opts.labels[at]), ...opts.series.map((q) => el("div", {}, `${q.name}: ${fmt(q.values[at])}`)),
      ...(opts.band ? [el("div", {}, `${opts.band.name}: ${num(opts.band.low[at], 2)} to ${fmt(opts.band.high[at])}`)] : []),
      ...tracks.filter((t) => t.on[at]).map((t) => el("div", {}, `${t.name}: running`)));
    tip.hidden = false;
    const left = box.left + x(at) * k + 14;
    tip.style.left = Math.min(left, innerWidth - tip.offsetWidth - 8) + "px";
    tip.style.top = Math.max(8, box.top + 10) + "px";
  };
  const hide = () => { tip.hidden = true; cross.setAttribute("visibility", "hidden"); };
  s.addEventListener("pointermove", (e) => { const b = s.getBoundingClientRect(); show(Math.round((((e.clientX - b.left) / b.width) * W - L) / (W - L - R) * (n - 1))); });
  s.addEventListener("pointerleave", hide); s.addEventListener("blur", hide);
  s.addEventListener("keydown", (e) => { if (e.key === "ArrowRight" || e.key === "ArrowLeft") { e.preventDefault(); show(at + (e.key === "ArrowRight" ? 1 : -1)); } });
  const key = (name, css, cls = "") => { const i = el("i", { class: cls }); if (css) i.style.borderColor = css; return el("span", {}, i, name); };
  const legend = el("div", { class: "legend" }, ...opts.series.map((q) => key(q.name, q.color, q.dash ? "dash" : "")), opts.band ? key(opts.band.name, "", "band") : null);
  const t = el("table");
  const parts = [legend, s];
  if (!opts.noTable) parts.push(el("details", {}, el("summary", { class: "muted" }, "Show as table"), el("div", { class: "scroll" }, t)));
  $(target).replaceChildren(...parts);
  if (!opts.noTable) {
    t.id = target.slice(1) + "-table";
    table("#" + t.id, [opts.axis || "Time", ...opts.series.map((q) => `${q.name} (${opts.unit})`), ...tracks.map((q) => q.name)],
      opts.labels.map((l, i) => [l, ...opts.series.map((q) => num(q.values[i], opts.digits ?? 2)), ...tracks.map((q) => (q.on[i] ? "running" : ""))]));
  }
}

let META, R;
const val = (s) => $(s).value, eps = (id) => EPS[+val(`#${id}-eps`)];

async function drawReveal() {
  const date = val("#reveal-date"), d = await api("reveal", { date });
  $("#reveal-title").textContent = `${longDate(date)}: ${num(d.kwh, 1)} kWh`;
  lines("#reveal-chart", {
    labels: d.power.map((_, i) => `${String(Math.floor(i / 6)).padStart(2, "0")}:${i % 6}0`), every: 18, unit: "kW",
    series: [{ name: "Meter reading", values: d.power, color: RAW }], alt: "Power through one day with appliance activity",
    tracks: [{ name: "kitchen", on: d.runs.kitchen }, { name: "laundry room", on: d.runs.laundry }, { name: "water heater / AC", on: d.runs.heater_ac }],
  });
}
async function drawShare() {
  const e = eps("share"), d = await api("share", { date: val("#share-date"), home: val("#share-home"), eps: e });
  $("#share-eps-out").textContent = e;
  const card = (title, note, text) => el("div", { class: "card" }, el("h3", {}, title), el("p", { class: "payload" }, text), el("p", { class: "muted" }, note));
  $("#payloads").replaceChildren(
    card("Raw readings (kWh)", "Anyone holding this can read the household's routine.", d.raw.map((v) => num(v, 2)).join("  ")),
    card("Masked upload", "Looks random alone. The masks cancel only when every home is added up.", d.masked.slice(0, 12).join("  ") + "  …"),
    card("Local DP report (kWh)", `${d.local_sent.filter(Boolean).length} randomly chosen hour(s), heavily randomised. A dot means not sent.`, d.local.map((v, i) => (d.local_sent[i] ? num(v, 1) : "·")).join("  ")));
  lines("#share-chart", { labels: hours, unit: "kWh", digits: 1, alt: "True and recovered area totals by hour",
    series: [{ name: "True total", values: d.total, color: RAW }, { name: "From masked uploads", values: d.total_masked, color: PRIV }, { name: "From local DP", values: d.total_local, color: THIRD, dash: true }] });
  const err = (a) => a.reduce((s, v, i) => s + Math.abs(v - d.total[i]), 0) / d.total.reduce((s, v) => s + v, 0);
  tiles("#share-tiles", [["Error, masked uploads", pct(err(d.total_masked)), "of this day's total demand"], ["Error, local DP", pct(err(d.total_local)), "of this day's total demand"],
    ["Attacker's best guess", pct(d.member_accuracy, 0), "correct on whether this home is in the masked total, knowing all others; 50% is a coin toss"]]);
}
async function drawForecast() {
  const e = eps("fc"), date = val("#fc-date");
  $("#fc-eps-out").textContent = e;
  const d = await api("forecast", { date, method: val("#fc-method"), eps: e });
  $("#fc-title").textContent = longDate(date);
  lines("#fc-chart", { labels: hours, unit: "kWh", digits: 1, alt: "Actual demand and two forecasts by hour",
    series: [{ name: "Actual demand", values: d.actual, color: RAW }, { name: "Forecast from protected totals", values: d.private, color: PRIV }, { name: "Forecast from exact totals", values: d.raw, color: THIRD, dash: true }] });
  tiles("#fc-tiles", [["Year error, protected", pct(d.year_error_private), "average over the whole test year"], ["Year error, exact totals", pct(d.year_error_raw), "the cost of privacy is the gap"],
    ["This day, protected", pct(d.day_error_private)], ["This day, exact totals", pct(d.day_error_raw)]]);
}
async function drawUnusual() {
  const e = eps("un"), date = val("#un-date"), kind = +val("#un-kind");
  $("#un-eps-out").textContent = e;
  const d = await api("unusual", { date, home: val("#un-home"), kind, eps: e });
  $("#un-title").textContent = `Home ${+val("#un-home") + 1}, ${longDate(date)}${kind >= 0 ? ", test event added" : ""}`;
  lines("#un-chart", { labels: hours, unit: "kWh", alt: "This day against the home's usual range",
    series: [{ name: "This day", values: d.day, color: PRIV }, { name: "Usual (8-week median)", values: d.usual, color: RAW, dash: true }], band: { name: "Middle 80% of days", low: d.low, high: d.high } });
  tiles("#un-tiles", [["Household sees", d.flag ? "⚠ Unusual day" : "✓ Normal day", `${num(d.score, 1)} times the usual spread; alert above ${num(d.limit, 1)}`],
    ["Utility receives", d.sent ? "Yes" : "No", `${d.sent === d.flag ? "the true answer this time" : "flipped on purpose this time"}; answers are true ${pct(d.truth_probability, 0)} of the time`], ["Readings sent", "0", "the check runs on the meter"]]);
}
function drawResults() {
  const f = R.forecast, a = R.attacks, c = R.compress, u = R.anomaly;
  const pm = (v) => `${pct(v.mean)} ± ${num(v.sd * 100, 1)}`;
  lines("#res-chart", { labels: f.rows.map((r) => String(r.eps)), every: 1, unit: "%", digits: 1, noTable: true, tipLabel: (l) => `ε = ${l}`, alt: "Forecast error against epsilon",
    series: [{ name: "Local DP", values: f.rows.map((r) => r.local.mean * 100), color: THIRD }, { name: "Masked upload + DP", values: f.rows.map((r) => r.central.mean * 100), color: PRIV }, { name: "Exact totals", values: f.rows.map(() => f.raw * 100), color: RAW, dash: true }] });
  table("#res-forecast", ["ε per home per day", "Masked upload + DP", "Local DP", "Exact totals"], f.rows.map((r) => [String(r.eps), pm(r.central), pm(r.local), pct(f.raw)]));
  table("#res-link", ["What is released", "Homes correctly identified"], [
    ["Names removed, readings unchanged", pct(a.raw[4].mean)], ...a.k_anon.map((k) => [`Groups of at least ${k.k} homes (k-anonymity)`, pct(k.linked.mean)]),
    ...a.local_28_days.filter((r) => [1, 2, 8].includes(r.eps_per_day)).map((r) => [`Local DP reports, ε = ${r.eps_per_day} a day for 28 days`, pct(r.linked.mean)]), ["Random guess", pct(a.guess)]]);
  table("#res-comp", ["What the meter sends", "Numbers per hour", "Useful: next hour high?", "Attack: laundry", "Attack: water heater / AC"],
    c.rows.filter((r) => r.numbers === 60 || r.numbers === 1).map((r) => [r.sent, String(r.numbers), num(r.useful, 3), num(r.attack_laundry, 3), num(r.attack_heater_ac, 3)]));
  const q = u.detector;
  table("#res-anom", ["Measure", "In the home (this system)", "At the utility, seeing all raw data"], [["Added events found", pct(q.recall.mean), pct(u.central.recall.mean)], ...META.kinds.map((k) => [`Found: ${k}`, pct(q[`recall_${k}`].mean), ""]),
    ["Ordinary days flagged", pct(q.false_alarm.mean), pct(u.central.false_alarm.mean)], ["Alerts that were added events", pct(q.precision.mean), ""], ["ROC AUC", num(q.auc.mean, 3), num(u.central.auc.mean, 3)]]);
  table("#modules", ["Module", "Role in this project", "Where to see it"], [
    ["1. Privacy considerations in ML", "Threat model and working attacks: appliance inference, re-identification, membership", "What raw data reveals; Results"],
    ["2. Differential privacy for ML", "Gaussian mechanism on area totals, calibrated per home per day; forecasting model trained only on the noisy totals", "Demand forecast"],
    ["3. Local differential privacy", "Piecewise Mechanism on readings and randomised response on alerts, both applied before data leaves the home", "What leaves the home; Unusual usage"],
    ["4. Privacy-preserving data mining", "k-anonymous usage profiles by microaggregation; output restricted to totals and one-bit alerts", "Results, re-identification table"],
    ["5. Compressive privacy", "Discriminant projection that keeps demand information and suppresses appliance information", "Results, compression table"]], 3);
}

const DRAW = { reveal: drawReveal, share: drawShare, forecast: drawForecast, unusual: drawUnusual, results: async () => drawResults() };
async function run(name) {
  try { await DRAW[name](); $("#message").hidden = true; } catch (e) { $("#message").textContent = e.message; $("#message").hidden = false; }
}
const tabs = $$("[role=tab]");
function openTab(tab) {
  for (const t of tabs) {
    const on = t === tab;
    t.setAttribute("aria-selected", on); t.tabIndex = on ? 0 : -1;
    $("#" + t.getAttribute("aria-controls")).hidden = !on;
  }
  run(tab.getAttribute("aria-controls"));
}
tabs.forEach((t, i) => {
  t.addEventListener("click", () => { history.replaceState(null, "", "#" + t.getAttribute("aria-controls")); openTab(t); });
  t.addEventListener("keydown", (e) => {
    if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
    const next = tabs[(i + (e.key === "ArrowRight" ? 1 : tabs.length - 1)) % tabs.length];
    next.focus(); openTab(next);
  });
});

(async () => {
  try { META = await api("meta"); } catch { $("#message").textContent = "The demo server is not answering. Start it with: python server.py"; $("#message").hidden = false; return; }
  R = META.results;
  for (const id of ["share", "un"]) $(`#${id}-home`).append(...Array.from({ length: META.homes }, (_, i) => el("option", { value: i }, `Home ${i + 1}`)));
  $("#un-kind").append(el("option", { value: -1 }, "None"), ...META.kinds.map((k, i) => el("option", { value: i }, k[0].toUpperCase() + k.slice(1))));
  for (const id of ["share", "fc", "un"]) Object.assign($(`#${id}-date`), { min: META.first, max: META.last, value: "2012-08-08" });
  const days = META.home1_days;
  Object.assign($("#reveal-date"), { min: days[0], max: days.at(-1), value: META.busy_day });
  $("#busy-day").onclick = () => { $("#reveal-date").value = META.busy_day; run("reveal"); };
  $("#quiet-day").onclick = () => { $("#reveal-date").value = META.quiet_day; run("reveal"); };
  const raw = R.compress.rows[0];
  tiles("#attack-tiles", [["Laundry room running?", num(raw.attack_laundry, 2), "ROC AUC from the main meter alone; 0.5 is guessing"], ["Water heater or AC running?", num(raw.attack_heater_ac, 2), "ROC AUC from the main meter alone"],
    ["Homes re-identified", pct(R.attacks.raw[4].mean, 0), `of ${R.attacks.homes} homes, from data with names removed; guessing gets ${pct(R.attacks.guess)}`]]);
  for (const [name, ids] of Object.entries({ reveal: ["reveal-date"], share: ["share-home", "share-date", "share-eps"], forecast: ["fc-method", "fc-date", "fc-eps"], unusual: ["un-home", "un-date", "un-kind", "un-eps"] }))
    for (const id of ids) $("#" + id).addEventListener("change", () => run(name));
  for (const id of ["share", "fc", "un"]) $(`#${id}-eps`).addEventListener("input", () => { $(`#${id}-eps-out`).textContent = eps(id); });
  // Links such as #forecast or #unusual&un-home=2&un-kind=2 open a tab with its controls set.
  const [name, ...set] = location.hash.slice(1).split("&");
  for (const [id, v] of new URLSearchParams(set.join("&"))) { const c = document.getElementById(id); if (c && "value" in c) c.value = v; }
  openTab(tabs.find((t) => t.getAttribute("aria-controls") === name) || tabs[0]);
})();
