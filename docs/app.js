"use strict";

const ALPHA = 0.0125;
const DEFAULT_RHO = 0.75;
const DEFAULT_DELTA = 0.0139;

function logComb(n, k) {
  let sum = 0;
  for (let i = 1; i <= Math.min(k, n - k); i++) sum += Math.log((n + 1 - i) / i);
  return sum;
}

// Sum each inclusive tail directly so very small probabilities survive rounding.
function testArm(values, rho, delta) {
  const n = values.length;
  const k = values.filter(w => w > delta).length;
  let sup = 0, ref = 0;
  for (let i = 0; i <= n; i++) {
    const mass = Math.exp(logComb(n, i) + i * Math.log(rho) + (n - i) * Math.log1p(-rho));
    if (i >= k) sup += mass;
    if (i <= k) ref += mass;
  }
  return {
    k, sup: Math.min(1, sup), ref: Math.min(1, ref),
    verdict: sup <= ALPHA ? "Supported" : ref <= ALPHA ? "Refuted" : "Inconclusive",
    mean: values.reduce((sum, w) => sum + w, 0) / n,
    min: Math.min(...values), max: Math.max(...values)
  };
}

function evaluate(entry, rho = DEFAULT_RHO, delta = DEFAULT_DELTA) {
  const covered = testArm(entry.w_covered, rho, delta);
  const filled = testArm(entry.w_filled, rho, delta);
  return {covered, filled, verdict: covered.verdict === filled.verdict ? covered.verdict : "Inconclusive"};
}

const $ = id => document.getElementById(id);
const all = selector => Array.from(document.querySelectorAll(selector));
const fields = ["group", "model", "screen", "authority"];
let entries = [], current, rho = DEFAULT_RHO, delta = DEFAULT_DELTA;
let category = "All";

function element(name, text, className) {
  const node = document.createElement(name);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function badge(verdict) {
  const sign = {Supported: "+", Refuted: "−", Inconclusive: "?"};
  return element("span", verdict + " " + sign[verdict], "badge " + verdict.toLowerCase());
}

function mark(buttons, condition) {
  buttons.forEach(button => button.setAttribute("aria-pressed", String(condition(button))));
}

function armSummary(label, arm) {
  const section = element("div", undefined, "arm " + arm.verdict.toLowerCase());
  const heading = element("div", undefined, "row");
  heading.append(element("span", label + "  " + arm.k + "/" + current.R), badge(arm.verdict));
  const track = element("div", undefined, "track");
  const bar = element("span");
  bar.style.width = (100 * arm.k / current.R) + "%";
  track.append(bar);
  const metrics = element("dl", undefined, "metrics");
  for (const [key, value] of [["p_sup", arm.sup], ["p_ref", arm.ref], ["Mean Wᵣ", arm.mean],
    ["Min Wᵣ", arm.min], ["Max Wᵣ", arm.max]]) {
    const pair = element("div");
    const dd = element("dd", key.startsWith("p_") ? value.toExponential(4) : value.toFixed(5));
    dd.title = String(value);
    pair.append(element("dt", key), dd);
    metrics.append(pair);
  }
  section.append(heading, track, metrics);
  return section;
}

function refresh() {
  $("prob").textContent = rho.toFixed(rho === 0.355 ? 3 : 2);
  $("rho").setAttribute("aria-valuetext", $("prob").textContent);
  mark(all("#quick button"), button => Number(button.textContent) === rho);
  const {covered, filled, verdict} = evaluate(current, rho, delta);
  const decision = badge(verdict);
  decision.id = "decision";
  $("decision").replaceWith(decision);
  $("arms").replaceChildren(armSummary("Covered", covered), armSummary("Control-filled", filled));
  const minimum = 1 - ALPHA ** (1 / current.R);
  $("bound").textContent = "For K = 0 and R = " + current.R + ", the minimum ρ for refutation is 1 − 0.0125^(1/R) ≈ " +
    minimum.toFixed(6) + ". Both arms must agree at α = 0.0125.";
  for (const button of $("peers").children) {
    const peer = entries.find(e => e.id === button.dataset.id);
    const result = evaluate(peer, rho, delta);
    const counts = [result.covered, result.filled].map(a => a.k + "/" + peer.R).join(", ");
    button.className = result.verdict.toLowerCase();
    button.lastElementChild.replaceChildren(element("span", counts), badge(result.verdict));
  }
}

// Derive options only from the rows surviving the preceding choices.
function selectEntry(entry, reset = false) {
  current = entry;
  if (reset) {
    rho = DEFAULT_RHO;
    delta = DEFAULT_DELTA;
    $("rho").value = rho;
    all('input[name="delta"]').forEach(input => { input.checked = Number(input.value) === delta; });
  }
  let candidates = entries;
  for (const field of fields) {
    const options = [...new Set(candidates.map(e => e[field]))];
    $(field).replaceChildren(...options.map(value => new Option(value, value)));
    $(field).value = entry[field];
    candidates = candidates.filter(e => e[field] === entry[field]);
  }
  mark(all("#presets button"), button => button.dataset.id === entry.id);
  $("selection").textContent = [entry.model, entry.screen, entry.authority].join(", ");
  const peers = entries.filter(e => e.model === entry.model && e.screen === entry.screen);
  $("peers").replaceChildren(...peers.map(peer => {
    const button = element("button", peer.authority);
    button.dataset.id = peer.id;
    button.setAttribute("aria-pressed", String(entry === peer));
    button.append(element("span", undefined, "row"));
    button.onclick = () => {
      selectEntry(peer);
      $("peers").children[peers.indexOf(peer)].focus({preventScroll: true});
    };
    return button;
  }));
  refresh();
  drawChart();
}

fields.forEach((field, index) => {
  $(field).onchange = () => {
    const candidates = entries.filter(e => fields.slice(0, index + 1).every(key => e[key] === $(key).value));
    selectEntry(candidates.find(e => e.authority_key === current.authority_key) || candidates[0]);
  };
});
all("#presets button").forEach(button => {
  button.onclick = () => selectEntry(entries.find(e => e.id === button.dataset.id), true);
});
$("rho").oninput = event => {
  rho = Number(event.target.value);
  refresh();
};
all("#quick button").forEach(button => {
  button.onclick = () => {
    // Keep the exact off-grid chip value separate from the hundredth-step slider.
    rho = Number(button.textContent);
    $("rho").value = rho;
    refresh();
  };
});
all('input[name="delta"]').forEach(input => {
  input.onchange = () => {
    delta = Number(input.value);
    refresh();
    drawChart();
  };
});

function svgNode(parent, name, attrs, text) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", name);
  for (const [attr, value] of Object.entries(attrs)) node.setAttribute(attr, value);
  if (text !== undefined) node.textContent = text;
  parent.append(node);
  return node;
}

function drawChart() {
  if (!current) return;
  const chart = $("chart"), tip = $("tip");
  const {w_covered: covered, w_filled: filled, R} = current;
  const width = Math.max(240, $("plot").clientWidth);
  const pitch = Math.max(13, Math.min(32, 260 / R));
  const base = 20 + R * pitch;
  const lo = Math.min(0, ...covered, ...filled);
  const hi = Math.max(0.0346, ...covered, ...filled);
  const x = w => 48 + (width - 76) * (w - lo) / (hi - lo);
  const color = current.authority_key.startsWith("A3") ? "var(--purple)" :
    current.authority_key === "A2" ? "var(--pink)" : "var(--blue)";
  tip.hidden = true;
  $("threshold").textContent = "δ = " + delta.toFixed(4);
  chart.replaceChildren();
  chart.setAttribute("viewBox", [0, 0, width, base + 35].join(" "));
  const line = (x1, y1, x2, y2, stroke, extra = {}) =>
    svgNode(chart, "line", {x1, y1, x2, y2, stroke, ...extra});
  line(34, base, width - 12, base, "#475569");
  line(x(0), 10, x(0), base, "#94a3b8");
  line(x(delta), 10, x(delta), base, "var(--orange)", {"stroke-dasharray": "5 4", "stroke-width": 2});
  svgNode(chart, "text", {x: 5, y: 11}, "r");
  const rawStep = (hi - lo) / Math.max(2, Math.floor((width - 76) / 65));
  const unit = 10 ** Math.floor(Math.log10(rawStep));
  const step = [1, 2, 2.5, 5, 10].find(n => n * unit >= rawStep) * unit;
  for (let i = Math.ceil(lo / step); i <= Math.floor(hi / step); i++) {
    const pos = x(i * step);
    line(pos, base, pos, base + 5, "#475569");
    svgNode(chart, "text", {x: pos, y: base + 21, "text-anchor": "middle"}, Number((i * step).toFixed(5)));
  }
  covered.forEach((w, i) => {
    const y = 20 + (i + 0.5) * pitch;
    const distinct = w !== filled[i];
    const description = "r = " + (i + 1) + "\nCovered Wᵣ = " + w + "\nFilled Wᵣ = " + filled[i];
    const g = svgNode(chart, "g", {tabindex: 0, role: "img", "aria-label": description});
    svgNode(g, "rect", {x: 0, y: y - pitch / 2, width, height: pitch, class: "hit"});
    svgNode(g, "text", {x: 23, y: y + 4, "text-anchor": "end"}, i + 1);
    svgNode(g, "circle", {cx: x(w), cy: y - (distinct ? 3 : 0), r: 2.95, fill: color});
    if (distinct) svgNode(g, "circle", {cx: x(filled[i]), cy: y + 3, r: 2.6,
      fill: "white", stroke: color, "stroke-width": 1.45});
    const show = () => {
      tip.textContent = description;
      tip.hidden = false;
      tip.style.left = Math.max(0, Math.min(x(w) - 20, width - tip.offsetWidth)) + "px";
      tip.style.top = (y - tip.offsetHeight - 9) + "px";
    };
    const hide = () => { tip.hidden = true; };
    g.onpointerenter = g.onfocus = g.onclick = show;
    g.onpointerleave = g.onblur = hide;
    g.onkeydown = event => { if (event.key === "Escape") hide(); };
  });
}
if ("ResizeObserver" in window) {
  new ResizeObserver(drawChart).observe($("plot"));
} else {
  window.addEventListener("resize", drawChart);
}

function renderTable() {
  const query = $("search").value.trim().toLowerCase();
  const matches = entries.filter(e => (category === "All" || e.group.startsWith(category)) &&
    fields.map(field => e[field]).join(" ").toLowerCase().includes(query));
  $("count").textContent = matches.length + " of " + entries.length + " comparisons";
  $("rows").replaceChildren(...matches.map(entry => {
    const {covered, filled, verdict} = evaluate(entry);
    const row = element("tr");
    const model = element("td"), outcome = element("td");
    const open = element("button", entry.model);
    open.setAttribute("aria-label", "Explore " + [entry.model, entry.screen, entry.authority].join(", "));
    model.append(open);
    outcome.append(badge(verdict));
    row.append(model, element("td", entry.screen), element("td", entry.authority),
      element("td", covered.k + "/" + entry.R), element("td", filled.k + "/" + entry.R), outcome);
    row.onclick = () => {
      selectEntry(entry, true);
      $("explorer").focus({preventScroll: true});
      $("explorer").scrollIntoView();
    };
    return row;
  }));
}
$("search").oninput = renderTable;
all("#categories button").forEach(button => {
  button.onclick = () => {
    category = button.textContent;
    mark(all("#categories button"), other => other === button);
    renderTable();
  };
});

function loadData(data) {
  const rows = data.entries;
  if (!Array.isArray(rows) || rows.length !== 94 ||
    !all("#presets button").every(button => rows.some(e => e.id === button.dataset.id)) ||
    !rows.every(e => [...fields, "id", "authority_key"].every(key => typeof e[key] === "string") &&
      Number.isInteger(e.R) && e.R > 0 && [e.w_covered, e.w_filled].every(values =>
        Array.isArray(values) && values.length === e.R && values.every(Number.isFinite)))) {
    throw new Error("Invalid comparison data");
  }
  entries = rows;
  $("interactive").hidden = $("matrix").hidden = false;
  selectEntry(entries.find(e => e.id === "Linear_K562_full_A2"), true);
  renderTable();
  $("loading").hidden = $("fallback").hidden = $("data-link").hidden = true;
}
$("local").onchange = async event => {
  const file = event.target.files[0];
  if (!file) return;
  try {
    loadData(JSON.parse(await file.text()));
  } catch {
    $("file-error").textContent = "Choose the supplied falsifyvc_explorer.json with all 94 comparisons.";
  }
};
async function start() {
  try {
    const response = await fetch("data/falsifyvc_explorer.json");
    if (!response.ok) throw new Error(response.statusText);
    loadData(await response.json());
  } catch {
    $("loading").hidden = true;
    $("fallback").hidden = false;
  }
}
start();

const preview = $("preview");
const motion = window.matchMedia("(prefers-reduced-motion: reduce)");
function syncPreview() {
  $("pause").textContent = preview.paused ? "Play preview" : "Pause preview";
}
function respectMotion() {
  preview.autoplay = !motion.matches;
  if (motion.matches) preview.pause();
  syncPreview();
}
preview.onplay = preview.onpause = syncPreview;
$("pause").onclick = () => preview.paused ? preview.play().catch(syncPreview) : preview.pause();
motion.addEventListener("change", respectMotion);
respectMotion();

const video = $("overview");
const chapters = all(".chapters button");
function bindChapters() {
  chapters.forEach(button => {
    const frac = Number(button.dataset.frac);
    button.disabled = false;
    button.onclick = () => {
      const seekAndPlay = () => {
        if (Number.isFinite(video.duration) && video.duration > 0) {
          video.currentTime = video.duration * frac;
        }
        video.play().catch(() => video.focus());
      };
      if (Number.isFinite(video.duration) && video.duration > 0) {
        seekAndPlay();
      } else {
        video.addEventListener("loadedmetadata", seekAndPlay, { once: true });
        video.load();
      }
    };
  });
}
function updateChapters() {
  if (!Number.isFinite(video.duration) || video.duration <= 0) return;
  chapters.forEach(button => {
    const start = video.duration * Number(button.dataset.frac);
    const seconds = Math.round(start);
    const time = Math.floor(seconds / 60) + ":" + String(seconds % 60).padStart(2, "0");
    const label = button.querySelector("span") || element("span");
    label.textContent = time;
    button.append(label);
    button.disabled = false;
  });
  highlightChapter();
}
function highlightChapter() {
  if (!Number.isFinite(video.duration) || video.duration <= 0) return;
  const progress = video.currentTime / video.duration;
  chapters.forEach((button, index) => {
    const next = chapters[index + 1];
    button.setAttribute("aria-current", String(progress >= Number(button.dataset.frac) &&
      (!next || progress < Number(next.dataset.frac))));
  });
}
bindChapters();
video.onloadedmetadata = video.ondurationchange = updateChapters;
video.ontimeupdate = highlightChapter;
updateChapters();

const lightbox = $("lightbox");
all(".gallery button").forEach(button => {
  button.onclick = () => {
    const image = button.querySelector("img");
    $("large").src = image.src;
    $("large").alt = image.alt;
    lightbox.showModal();
  };
});
lightbox.onclick = event => {
  if (event.target === lightbox) lightbox.close();
};

let copyTimer;
$("copy-btn").onclick = async () => {
  const label = $("copy-btn").querySelector("span");
  let copied = false;
  try {
    await navigator.clipboard.writeText($("bib").textContent);
    copied = true;
  } catch {
    const selection = window.getSelection();
    selection.selectAllChildren($("bib"));
    try { copied = document.execCommand("copy"); } catch { /* Leave text selected for manual copying. */ }
    if (copied) selection.removeAllRanges();
  }
  label.textContent = copied ? "Copied!" : "Text selected. Press Ctrl/Cmd+C";
  clearTimeout(copyTimer);
  copyTimer = setTimeout(() => { label.textContent = "Copy BibTeX"; }, 2800);
};
