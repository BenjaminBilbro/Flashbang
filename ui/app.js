// Flashbang UI: batched telemetry over /ws; timeline and expert misses up to 30 Hz, KV/streams 10 Hz, load 2 Hz, status 4 Hz, Memory 1 Hz.
import { st, setHello, clearStyle, FAMILIES, fmtBytes, fmtNum, nowT } from "./state.js";
import { timeline, firstFrom } from "./timeline.js";
import { strip, accumulate, pruneLoad, resetLoad } from "./strip.js";
import { heatmap } from "./heatmap.js";
import { kvmap } from "./kvmap.js";
import { streams } from "./streams.js";
import { settings } from "./settings.js";
import { brand } from "./brand.js";
import { memory } from "./memory.js";
import { gpuOf, layerSplit } from "./memory-plan.js";
import { tensorView } from "./tensors.js";
import { modelsView } from "./models.js";
import { lorasView } from "./loras.js";
import { speedTest } from "./speed.js";
import { chatView } from "./chat.js";
import { dreams as minds } from "./dream.js";

const F_HELLO = 1, F_EVENTS = 2, F_STATS = 3, F_MEM = 4, F_STEP = 5, F_SEQ = 6, F_CONFIG = 7, F_HEAP = 16, F_SYS = 20, F_SYNC = 21, F_TEXT = 22, F_DRAW = 23, F_LORAS = 24;
const $ = (id) => document.getElementById(id), tipOf = (cv) => cv.parentElement.querySelector(".tip");

const el = (tag, cls, text) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
};

brand($("brand"));
const tl = timeline($("tl"), tipOf($("tl")), () => layout());
const sp = strip($("strip"), tipOf($("strip")), $("strip-legend"), $("strip-sub"));
const hm = heatmap($("heat"), tipOf($("heat")));
const km = kvmap($("pt"), tipOf($("pt")));
const sv = streams($("streams"), $("streams-sub"), $("stream-modes"),
  (id) => fetch("/settings", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ dream_pin: String(id) }) }));
const mem = memory();
const model = tensorView($("tensor-view"));
const models = modelsView($("language-section"), $("image-section"));
const loras = lorasView($("loras"));
const speed = speedTest();
const chat = chatView($("chat-view"));
const mindPanel = el("div"), dreams = minds(mindPanel, $("mind-card"), { words: sv.words, followed: sv.followed });
const sets = settings();
const legend = () => $("legend").replaceChildren(...FAMILIES.filter((f) => f.id !== "image" || st.hello?.image).map((f) => {   // again after a hello: the model names a family
  const s = el("span"), i = el("i");
  i.style.background = `var(${f.color})`;
  s.append(i, f.name);
  return s;
}));
legend();

// ---- frames ----
const dec = new TextDecoder(), hist = [];   // the last 2 s of stats frames (one per 250 ms)
const mean = (a) => (a.length ? a.reduce((x, y) => x + y, 0) / a.length : 0);
const avg = (k) => mean(hist.map((s) => s[k] || 0));

// the big number: tokens generated / s over the last second, or half of it when the rate just changed, so it rises and falls
// at once; and the highest it has shown (kept in this browser until Reset)
const recent = [];
let rate = 0, best = JSON.parse(localStorage.getItem("fb.record") || "null");   // best: { rate, model, at }

function clock(v) {
  if (!v && !st.seqs.size) recent.length = 0;   // the last stream ended
  recent.push(v);
  if (recent.length > 4) recent.shift();
  if (Math.abs(mean(recent.slice(-2)) - mean(recent)) > 0.25 * mean(recent) + 4) recent.splice(0, recent.length - 2);
  rate = mean(recent);
  if (recent.length > 1 && rate > (best?.rate || 0)) {
    best = { rate, model: st.sys?.engine?.label || "", at: Date.now() };
    localStorage.setItem("fb.record", JSON.stringify(best));
  }
  showRate();
}

function onFrame(buf, offset) {
  const dv = new DataView(buf, offset), n = dv.getUint32(0, true), type = dv.getUint16(4, true);
  const json = () => JSON.parse(dec.decode(new Uint8Array(buf, offset + 8, n)));
  if (type === F_HELLO) {
    setHello(json());
    st.helloOf = st.sys?.engine?.model;
    legend();
    sp.legend();
    mem.reset();
    model.reset();
    hist.length = recent.length = rate = 0;
    resetLoad();
    sv.reset();
    dreams.hello();
    setPause(false);
    hm.hello();
    heatCard();
    km.reset();
    km.legend($("pt-legend"));
    layout();
  } else if (type === F_STATS) {
    st.stats = json();
    if (st.stats.t) st.latestT = Math.max(st.latestT, st.stats.t / 1e6);
    hist.push(st.stats);
    if (hist.length > 8) hist.shift();
    clock(st.stats.gen_s || 0);
    if (!st.samples.length && st.stats.t) st.offset = st.stats.t / 1e6 - performance.now();   // the clock before any event
  } else if (type === F_MEM) st.mem = json();
  else if (type === F_HEAP) mem.snapshot(json());
  else if (type === 17) model.sampled(json());
  else if (type === F_SYS) {
    st.sys = json();
    st.helloOf ??= st.sys.engine?.model;
    conn();
    looping(!!st.sys.stories);
    sets.engine();
    dreams.engine();
    loras.start();
  } else if (type === F_STEP) onStep(json());
  else if (type === F_SEQ) onSeq(json());
  else if (type === F_SYNC) {
    const j = json();
    j.seqs.forEach((q) => {
      admit(q, performance.now() - 1000);
      if (q.parked) park({ ev: "park", id: q.id, slot: -1, w: q.w });
      Object.assign(st.slots[q.slot] || {}, { kv: q.kv, gen: q.gen });
      Object.assign(st.seqs.get(q.id), { kv: q.kv, gen: q.gen });
      if (q.pages) km.setPages({ id: q.id, w: q.w, pages: q.pages });
    });
    sv.sync(j.tails);
    sv.queued(j.queued);
  } else if (type === F_CONFIG) {
    const j = json();
    policy = j.items.find((s) => s.key === "expert_policy")?.value;
    sets.set(j);
    dreams.config(j.items);
    heatCard();
  } else if (type === F_TEXT) {
    const j = json();
    for (const [id, count] of Object.entries(j.gen || {})) onGenerated(+id, count);
    for (const [id, ps] of Object.entries(j.s))
      sv.text(+id, ps);
    for (const [id, r] of Object.entries(j.end))
      sv.end(+id, r);
    if (j.queued) sv.queued(j.queued);
  } else if (type === F_DRAW) {
    const j = json();
    if (j.dream) dreams.show(j);
    else sv.draw(j);
  } else if (type === F_LORAS) {
    loras.loaded();
    dreams.loras(json());
  }
  else if (type === F_EVENTS && st.rows.length) onEvents(dv, n);
}

function onEvents(dv, n) {
  const now = Number(dv.getBigUint64(8, true)) / 1e6;
  st.latestT = Math.max(st.latestT, now);
  st.samples.push(now - performance.now());
  if (st.samples.length > 64) st.samples.shift();
  st.offset = Math.max(...st.samples);   // least-delayed frame sets the clock offset
  const kStep = st.kinds.indexOf("step");
  for (let o = 16; o + 32 <= 8 + n; o += 32) {
    const r = st.rows[dv.getUint16(o + 24, true)];
    if (!r) continue;
    const e = {
      t0: Number(dv.getBigUint64(o, true)) / 1e6, t1: Number(dv.getBigUint64(o + 8, true)) / 1e6,
      step: dv.getUint32(o + 16, true), aux: dv.getUint32(o + 20, true), kind: dv.getUint8(o + 26),
      wave: dv.getUint8(o + 27), layer: dv.getInt16(o + 28, true), what: dv.getUint16(o + 30, true) >> 8,
    };
    if (dv.getUint16(o + 30, true) & 2) {
      r.open = e;
      continue;
    }   // still running: drawn up to now
    if (r.open && r.open.step === e.step) r.open = null;
    r.ev.push(e);
    accumulate(e, r);
    if (r.name === "experts misses") hm.miss(e);
    if (e.kind === kStep) stepDone(e.step);
  }
}

function onStep(j) {
  const now = performance.now();
  st.steps.set(j.id, { w: j.w, T: j.T, pre: j.pre, seg: j.seg, at: now });
  if (st.steps.size > 4000) st.steps.delete(st.steps.keys().next().value);
  st.waveStep[j.w] = j;
  hm.step(j);
  for (const [slot, rid, nt, p0, prompt] of j.seg) {
    // a prompt's chunks run on whichever waves are idle: the stream keeps its own wave (and its pages their color)
    const s = st.slots[slot], q = st.seqs.get(rid), w = prompt ? {} : { w: j.w };
    if (s && s.id === rid) Object.assign(s, w, { kv: p0 + nt, lit: now + 5000, stepN: nt, stepPrompt: !!prompt, step: j.id });
    if (q) Object.assign(q, w, { kv: p0 + nt, phase: prompt ? "prefill" : "decode", reset: prompt && q.reset });
  }
}

function onGenerated(id, count) {
  const q = st.seqs.get(id);
  if (!q) return;
  if (!q.first) { q.first = performance.now(); q.gen0 = count; }
  q.gen = count;
  const s = st.slots[q.slot];
  if (s && s.id === id) s.gen = count;
}

function stepDone(id) {
  const si = st.steps.get(id), now = performance.now();
  hm.done(id);
  if (!si) return;
  si.done = true;
  for (const [slot] of si.seg) {
    const s = st.slots[slot];
    if (s && s.step === id) s.lit = now;
  }
}

function admit(j, t) {
  if (j.slot >= 0) st.slots[j.slot] = { id: j.id, w: j.w, prompt: j.prompt, max: j.max, kv: 0, gen: 0, admitted: t, released: 0, lit: 0, stepN: 0 };
  st.seqs.set(j.id, { id: j.id, slot: j.slot, w: j.w, prompt: j.prompt, max: j.max, gen: 0, kv: 0, t0: t, phase: "queued", first: 0 });
}

// a stream out of VRAM at a page boundary (its slot let go), or back in a slot
function park(j) {
  const now = performance.now(), q = st.seqs.get(j.id), s = st.slots[j.slot];
  if (j.ev === "park" && s && s.id === j.id) s.released = now;
  if (j.ev === "resume") {
    st.slots[j.slot] = { id: j.id, w: j.w, prompt: q ? q.prompt : 0, max: j.max, kv: q ? q.kv : 0, gen: q ? q.gen : 0, admitted: now, released: 0, lit: 0, stepN: 0 };
  }
  if (q) Object.assign(q, { slot: j.ev === "park" ? -1 : j.slot, w: j.w, phase: j.ev === "park" ? "parked" : "decode" });
}

function onSeq(j) {
  if (j.ev === "kv") return km.kv(j);   // a copy of a slot's state and its pages
  if (j.ev === "pages") return km.setPages(j);
  if (j.ev === "cache") return km.cache(j);   // freed pages that keep their tokens
  if (j.ev === "admit") return admit(j, performance.now());
  if (j.ev === "park" || j.ev === "resume") return park(j);
  if (j.ev === "reset") {   // prefilled again after a settings change: same stream, maybe a new slot
    const q = st.seqs.get(j.id), gen = q ? q.gen : 0;
    st.slots.forEach((s, i) => { if (s && s.id === j.id) st.slots[i] = null; });
    admit(j, performance.now());
    Object.assign(st.seqs.get(j.id), { gen, reset: true, phase: "prefill", t0: q ? q.t0 : performance.now() });
    if (st.slots[j.slot]) st.slots[j.slot].gen = gen;
    return;
  }
  sv.end(j.id, j.reason, j.gen);
  const s = st.slots[j.slot], q = st.seqs.get(j.id);
  if (s && s.id === j.id) s.released = performance.now();
  st.seqs.delete(j.id);
  if (q) {
    st.done.unshift({ ...q, gen: j.gen, reason: j.reason, dur: (performance.now() - q.t0) / 1000 });
    st.done.length = Math.min(st.done.length, 30);
  }
}

// the pill: the browser's link to the front end, and the front end's to the engine (from F_SYS)
let wsOpen = false;

function conn() {
  const p = $("conn"), up = wsOpen && (!st.sys || st.sys.backend !== false);
  p.textContent = !wsOpen ? "reconnecting…" : up ? "live" : "engine offline";
  const engine = st.sys?.engine;
  if (wsOpen && engine) {
    p.textContent = engine.status === "unloaded" ? "no model loaded · choose one on the Model page" :
      engine.status === "loading" ? `loading ${engine.label}${engine.phase ? " · " + engine.phase : ""}…` : engine.status === "error" ? `engine stopped · see the ${engine.model ? "Model" : "Diffusion"} page` : `${engine.label} · live on port ${location.port || 80}`;
    p.title = engine.error || p.textContent;
  }
  p.classList.toggle("live", up);
  p.classList.toggle("down", wsOpen && !up);
  if (!up && st.mem) {
    st.mem = null;
    mem.reset();
    model.reset();
  }
  if (!up && (st.stats || st.seqs.size || st.steps.size)) {
    st.stats = null;
    hist.length = recent.length = rate = 0;
    showRate();
    st.seqs.clear();
    st.steps.clear();
    st.slots.fill(null);
    st.waveStep.length = 0;
    st.rows.forEach((r) => { r.open = null; });
    sv.reset();
    km.reset();
  }   // the engine is gone: no stale throughput
}

let socket, retry;
function connect() {
  if (document.hidden || socket) return;
  const ws = socket = new WebSocket(`ws://${location.host}/ws?batch=1`);
  ws.binaryType = "arraybuffer";
  ws.onopen = () => {
    wsOpen = true;
    conn();
  };
  ws.onmessage = (m) => {
    for (let o = 0; o < m.data.byteLength; o += 8 + new DataView(m.data, o).getUint32(0, true)) onFrame(m.data, o);
    prune();
  };
  ws.onclose = () => {
    socket = null;
    wsOpen = false;
    conn();
    if (!document.hidden) retry = setTimeout(connect, 1000);
  };
}
document.addEventListener("visibilitychange", () => {
  clearTimeout(retry);
  if (document.hidden) socket?.close();
  else { connect(); slow(); layout(); }
});

// ---- layout: pages, sidebars ----
const pages = [...document.querySelectorAll(".page")], links = [...document.querySelectorAll("nav a")];
const page = () => (location.hash || "#dashboard").slice(1);

function route() {
  const p = pages.some((x) => x.dataset.page === page()) ? page() : "dashboard";
  pages.forEach((x) => x.classList.toggle("on", x.dataset.page === p));
  links.forEach((a) => a.classList.toggle("on", a.dataset.page === p));
  if (window.matchMedia("(max-width: 760px)").matches) setSide("nav", false);
  layout();
  slow();
  if (p === "settings" || p === "model" || p === "diffusion") sets.show();
  if (p === "chat") chat.show();
}

function setSide(which, open) {
  document.body.classList.toggle(`${which}-open`, open);
  localStorage.setItem(`fb.${which}`, open ? "1" : "0");
  requestAnimationFrame(layout);
}

const pref = (which, px) => {
  const v = localStorage.getItem(`fb.${which}`);
  return v === null ? window.matchMedia(`(min-width: ${px}px)`).matches : v === "1";
};

document.body.classList.toggle("nav-open", pref("nav", 761));
document.body.classList.toggle("panel-open", pref("panel", 1181));
$("navbtn").onclick = () => setSide("nav", !document.body.classList.contains("nav-open"));
$("panelbtn").onclick = () => setSide("panel", !document.body.classList.contains("panel-open"));

const dash = document.querySelector(".dash");
const side = () => !dash.classList.contains("wide-tl");   // column c beside the timeline, not under it
const open = (id) => !$(id).closest(".card").matches(".folded, [hidden]");   // a card unrolled

function layout() {
  docked();
  if (page() !== "dashboard" && location.hash) return;
  tl.layout();
  tl.draw();
  if (open("strip")) { sp.resize(parseFloat($("tl").style.height) * 4 / 9); sp.draw(); }
  if (open("heat")) {   // beside the load's strip, in a row with it: its card down to where that one ends
    const s = $("strip").closest(".card").getBoundingClientRect(), c = $("heat-card").getBoundingClientRect(), h = $("heat").getBoundingClientRect();
    const beside = open("strip") && Math.abs(s.top - c.top) < 1 && (s.right <= c.left || c.right <= s.left);
    hm.resize(beside ? s.bottom - h.top - (c.bottom - h.bottom) : 0);
    hm.draw();
  }
  if (open("pt")) { km.resize(); km.draw(performance.now()); }
}

// ---- the Dashboard's cards in columns a, b and c, dragged by their headers to another place (this browser only) ----
const docks = [...dash.querySelectorAll(".dock")], mark = el("div", "dock-mark");
let dragged = null, wasFlat = false;
const cards = (d) => [...d.children].filter((c) => c.matches(".card[data-fold]"));

function docked() {   // a column without a card shown gives its room to the others; c without one, the timeline its own
  const docking = !!dragged, [a, b, c] = docks.map((d) => docking || cards(d).some((x) => !x.hidden));
  const flat = docking ? wasFlat : !side() || !c;
  dash.classList.toggle("flat", flat);
  dash.classList.toggle("no-a", !a);
  dash.classList.toggle("no-b", !b);
  dash.classList.toggle("no-c", !c);
  dash.style.setProperty("--docks", String(Math.max(1, a + b + c)));
}

try {   // the saved places; a card not among them stays where the page has it
  const saved = JSON.parse(localStorage.getItem("fb.dock") || "{}");
  for (const d of docks)
    for (const key of saved[d.dataset.dock] || []) {
      const c = dash.querySelector(`.dock > .card[data-fold="${key}"]`);
      if (c) d.append(c);
    }
} catch {}

for (const card of dash.querySelectorAll(".dock > .card[data-fold]")) {
  const h = card.querySelector(".card-h");
  h.draggable = true;
  h.title = "Drag to another place";
  h.addEventListener("dragstart", (e) => {
    const r = card.getBoundingClientRect();
    dragged = card;
    wasFlat = dash.classList.contains("flat");
    e.dataTransfer.effectAllowed = "move";
    e.dataTransfer.setData("text/plain", card.dataset.fold);
    e.dataTransfer.setDragImage(card, e.clientX - r.left, e.clientY - r.top);
    requestAnimationFrame(() => {   // after the browser took its picture
      card.classList.add("dragging");
      dash.classList.add("docking");
      docked();
    });
  });
  h.addEventListener("dragend", () => {
    card.classList.remove("dragging");
    dash.classList.remove("docking");
    mark.remove();
    dragged = null;
    layout();
  });
}

dash.addEventListener("dragover", (e) => {   // the mark where it would go: before the first card whose middle is below
  if (!dragged) return;
  const d = e.target.closest(".dock") || docks.find((x) => {
    const r = x.getBoundingClientRect();
    return r.width && e.clientX >= r.left && e.clientX <= r.right && e.clientY >= r.top;
  });
  if (!d) return;
  e.preventDefault();
  e.dataTransfer.dropEffect = "move";
  const before = cards(d).find((c) => c !== dragged && !c.hidden && e.clientY < c.getBoundingClientRect().top + c.offsetHeight / 2) || null;
  if (mark.parentNode !== d || mark.nextElementSibling !== before) d.insertBefore(mark, before);
});
dash.addEventListener("drop", (e) => {
  if (!dragged || !mark.parentNode) return;
  e.preventDefault();
  mark.replaceWith(dragged);
  localStorage.setItem("fb.dock", JSON.stringify(Object.fromEntries(docks.map((d) => [d.dataset.dock, cards(d).map((c) => c.dataset.fold)]))));
});

// the cards that roll up to their header (this browser only)
document.querySelectorAll(".card[data-fold]").forEach((card) => {
  const key = `fb.fold.${card.dataset.fold}`, b = card.querySelector(".fold");
  const fold = (on) => {
    card.classList.toggle("folded", on);
    b.setAttribute("aria-expanded", String(!on));
  };
  fold((localStorage.getItem(key) ?? (card.classList.contains("folded") ? "1" : "0")) === "1");
  b.onclick = () => {
    fold(!card.classList.contains("folded"));
    localStorage.setItem(key, card.classList.contains("folded") ? "1" : "0");
    layout();
  };
});

// the misses' heatmap: with a mixture of experts whose misses the CPU computes (uploaded ones send no marks); its gain
// (this browser only) from 1 down to 1/256 of the misses a color stands for
let policy;   // the expert_policy setting
const gain = $("heat-gain"), setGain = () => {
  $("heat-gain-v").textContent = +gain.value === 8 ? "max" : `1/${2 ** (8 - gain.value)}`;
  hm.gain(2 ** (gain.value - 8));
};
gain.value = localStorage.getItem("fb.heat.gain") ?? "8";
gain.oninput = () => {
  setGain();
  localStorage.setItem("fb.heat.gain", gain.value);
};
setGain();
$("heat-clear").onclick = () => hm.clear();

function heatCard() {
  const m = st.hello?.memory, was = $("heat-card").hidden;
  $("heat-card").hidden = !m?.expert_bytes || (m.kind === "qfn" && ["upload", "hybrid"].includes(policy));
  if (was !== $("heat-card").hidden) layout();
}

new ResizeObserver(() => layout()).observe($("main"));
window.addEventListener("hashchange", route);

// ---- controls ----
function setPause(p) {
  tl.pause(p);
  sp.pause(p);
  hm.pause(p);
  $("pause").classList.toggle("on", p);
  $("pause").textContent = p ? "▶" : "⏸";
  $("pause").title = p ? "Resume timeline" : "Pause timeline";
  $("pause").setAttribute("aria-label", $("pause").title);
  $("pause").setAttribute("aria-pressed", String(p));
}

$("pause").onclick = () => setPause(!st.paused);
$("tl").ondblclick = () => { if (!st.paused) setPause(true); };
window.addEventListener("keydown", (k) => { if (k.code === "Space" && k.target === document.body) {
  k.preventDefault();
  setPause(!st.paused);
}
});
document.querySelectorAll("[data-win]").forEach((b) => (b.onclick = () => {
  st.win = +b.dataset.win;
  document.querySelectorAll("[data-win]").forEach((x) => x.classList.toggle("on", x === b));
}));
const snapBtn = $("wavesnap");
snapBtn.classList.toggle("on", tl.snapped());
snapBtn.onclick = () => { tl.setSnap(!tl.snapped()); snapBtn.classList.toggle("on", tl.snapped()); };

// the timeline full width, column c under it beside a and b (this browser only)
function setWide(on) {
  dash.classList.toggle("wide-tl", on);
  $("tlwide").classList.toggle("on", on);
  $("tlwide").setAttribute("aria-pressed", String(on));
  localStorage.setItem("fb.tlwide", on ? "1" : "0");
  requestAnimationFrame(layout);
}
setWide(localStorage.getItem("fb.tlwide") === "1");
$("tlwide").onclick = () => setWide(side());
// a test query, prompt or image, run by the front end (each click adds one more)
async function test(what) {
  const r = await fetch("/test", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(what) }).then((x) => x.json()).catch(() => ({ error: { message: "The front end did not answer" } }));
  if (r.error) sets.say(st.sys?.engine?.status === "loading" ? "The model is still loading" : r.error.message);
  return r;
}
$("test").onclick = () => test({});
$("test-prefill").onclick = () => test({ prefill: true });
$("test-image").onclick = () => test({ image: true });
function looping(on) {
  $("loop").classList.toggle("on", on);
  $("loop").setAttribute("aria-pressed", String(on));
}
$("loop").onclick = async () => {
  const r = await test({ stories: !$("loop").classList.contains("on") });
  if (!r.error) looping(r.stories);
};

// the UI font (this browser only), on the Settings page
const FONTS = [["Verdana", "Verdana, sans-serif"], ["System", 'system-ui, -apple-system, "Segoe UI", sans-serif'],
  ["Segoe UI", '"Segoe UI", sans-serif'], ["Arial", "Arial, sans-serif"], ["Tahoma", "Tahoma, sans-serif"],
  ["Trebuchet MS", '"Trebuchet MS", sans-serif'], ["Calibri", "Calibri, sans-serif"], ["Bahnschrift", "Bahnschrift, sans-serif"],
  ["Georgia", "Georgia, serif"], ["Cambria", "Cambria, serif"], ["Consolas", "Consolas, monospace"],
  ["Cascadia Mono", '"Cascadia Mono", Consolas, monospace']];

function setFont(name) {
  const f = FONTS.find((x) => x[0] === name) || FONTS[0];
  document.documentElement.style.setProperty("--font", f[1]);
  clearStyle();
  localStorage.setItem("fb.font", f[0]);
  $("ui-font").value = f[0];
  requestAnimationFrame(layout);
}

$("ui-font").append(...FONTS.map(([name, family]) => {
  const b = el("option", "", name);
  b.value = name;
  b.style.fontFamily = family;
  return b;
}));
$("ui-font").onchange = () => setFont($("ui-font").value);
setFont(localStorage.getItem("fb.font"));

// ---- status panel ----
function meter(k, frac, v, cls = "") {
  const m = el("div", "meter"), t = el("div", "t"), i = el("i", cls);
  i.style.width = `${Math.max(0, Math.min(100, frac * 100)).toFixed(1)}%`;
  t.append(i);
  m.append(el("span", "k", k), t, el("span", "v", v));
  return m;
}

function rows(pairs) {
  const d = el("div", "kv-rows");
  for (const [k, v] of pairs) {
    const r = el("div", "kv");
    r.append(el("span", "k", k), el("span", "v", v));
    d.append(r);
  }
  return d;
}

// the panel's numbers are drawn anew four times a second, its buttons stay: a click on one replaced between the press and the
// release would be lost
const hero = el("div", "hero"), speeds = el("div"), record = el("div", "record"), more = el("div"), machine = el("div"), forget = el("button", "", "Reset");
forget.title = "Forget the speed record";
forget.onclick = () => {
  best = null;
  localStorage.removeItem("fb.record");
  showRate();
};
$("panel").append(el("div", "ph", "Throughput"), hero, el("div", "hero-l", "tokens generated / s"), speeds, record, more, mindPanel, machine, speed.element);
showRate();

function showRate() {
  hero.textContent = fmtNum(rate, 1);
  const r = rows([["speed record", best ? `${fmtNum(best.rate, 1)} / s` : "—"]]);
  if (best) r.title = `${best.model}, ${new Date(best.at).toLocaleString()}`;
  forget.disabled = !best;
  if (record.firstChild) record.firstChild.replaceWith(r);
  else record.append(r, forget);
}

function panel() {
  const s = st.stats || {}, y = st.sys, h = st.hello || {}, out = [];
  speeds.replaceChildren(rows([["tokens processed / s", fmtNum(avg("tok_s"))], ["prefill tokens / s", fmtNum(avg("prefill_s"))],
    ["steps / s", avg("steps_s").toFixed(1)], ["step latency", `${avg("step_ms").toFixed(1)} ms`]]));
  out.push(el("div", "ph", "Streams"));
  out.push(el("div", "hero", String(st.seqs.size)), el("div", "hero-l", "active streams"));
  out.push(rows([["queued", String(s.queued ?? 0)], ["slots", String(s.slots ?? h.slots ?? 0)]]));
  out.push(el("div", "ph", "Engine"));
  const engine = [], caches = s.caches;
  if (h.memory?.expert_bytes) engine.push(["expert cache hits", `${(s.expert_hit || 0).toFixed(1)}%`], ["expert misses / s", fmtNum(avg("miss_s"))],
    ["promotions / s", avg("promo_s").toFixed(1)]);
  if (caches?.expert_full) engine.push(["experts in DRAM", "all preloaded"]);
  if (caches?.ngram_cap && !caches.ngram_full) {
    const n = caches.ngram_hits + caches.ngram_misses;
    engine.push(["n-gram cache hits", n ? `${(100 * caches.ngram_hits / n).toFixed(1)}%` : "—"]);
  }
  engine.push(["MTP drafts", avg("drafts_s") > 0 ? `${avg("drafts_s").toFixed(0)}/s, ${avg("mtp_accept").toFixed(0)}% kept` : "none"],
    ["layer split", layerSplit(h)]);
  out.push(rows(engine));
  // a GPU whose graph cache ran out of VRAM launches kernels one by one: much slower on Windows (a shape the sealed
  // cache was not given at startup, as Inkling's chained prompt chunks of up to `graphs` tokens, launches directly too)
  (s.graphs || []).forEach((g, d) => {
    if (g.blocked) out.push(el("div", "warn", `GPU${gpuOf(h, d)}: no VRAM left for CUDA graphs, ${g.direct} kernel launches without one; slow. Raise its reserve_mib or lower its vram_limit_mib.`));
  });
  more.replaceChildren(...out.splice(0));
  out.push(el("div", "ph", "GPUs"));
  (y ? y.gpus : []).forEach((g, i) => {
    const d = el("div", "dev"), name = el("div", "name");
    name.append(el("b", "", `GPU${i}`), el("span", "", g.name.replace("NVIDIA GeForce ", "")));
    d.append(name);
    d.append(meter("utilization", g.util / 100, `${g.util}%`));
    d.append(meter("VRAM", g.mem_used / g.mem_total, `${(g.mem_used / 2 ** 30).toFixed(1)} G`));
    d.append(meter("power", g.power / g.power_limit, `${Math.round(g.power)} W`));
    d.append(meter("temp", g.temp / 100, `${g.temp} °C`, g.temp >= 87 ? "crit" : g.temp >= 80 ? "warn" : ""));
    out.push(d);
  });
  if (!y) out.push(el("div", "empty", "waiting for machine metrics"));
  out.push(el("div", "ph", "CPU and memory"));
  if (y) {
    const d = el("div", "dev");
    d.append(meter("CPU", y.cpu / 100, `${Math.round(y.cpu)}%`));
    d.append(meter("RAM", y.ram_used / y.ram_total, `${(y.ram_used / 2 ** 30).toFixed(0)} G`));
    out.push(d);
  }
  speed.render();
  machine.replaceChildren(...out);
}

function tables() {
  if (page() === "memory") mem.render();
  if (page() === "tensors") model.render();
  if (page() === "model") models.render();
  if (page() === "diffusion") models.render(), loras.render();
  if (page() === "chat") chat.render();
}

function kvSummary() {
  const h = st.hello;
  if (!h) return;
  const alone = !h.slots;   // an image model without a language model: no KV cache
  $("pt").closest(".card").hidden = alone;
  if (alone) {
    $("navfoot").textContent = `${h.mode} · images on GPU${h.memory?.devices?.[0]?.gpu ?? 0}`;
    return;
  }
  const parked = [...st.seqs.values()].filter((q) => q.phase === "parked").length;
  const kept = km.kept();
  $("pt-sub").textContent = `${km.used()} of ${h.kv_pages} pages in use${kept ? `, ${kept} kept` : ""} · ${h.kv_page_tokens} tokens, ${fmtBytes(h.kv_page_tokens * h.kv_token_bytes)} a page` +
    (km.shown() < h.kv_pages ? ` · showing the first ${km.shown()}` : "") + (parked ? ` · ${parked} stream${parked > 1 ? "s" : ""} parked in host memory` : "");
  $("navfoot").textContent = `${h.mode} · ${h.gpus} GPU${h.gpus > 1 ? "s" : ""} · ${h.slots} slots`;
}

function prune() {
  const keep = performance.now() + st.offset - st.lag - Math.max(15000, st.win * 4);
  for (const r of st.rows) {
    const i = firstFrom(r.ev, keep);
    if (i > 0) r.ev.splice(0, i);
  }
  pruneLoad(performance.now() + st.offset);
}

function slow() {
  if (document.hidden) return;
  if (document.body.classList.contains("panel-open")) panel();
  tables();
  kvSummary();
  sv.update();
}

route();
setInterval(prune, 1000);
setInterval(slow, 250);
connect();
let lastStrip = 0, lastKv = 0;
(function frame() {
  const visible = !document.hidden && (page() === "dashboard" || !location.hash);
  // 30 frames a second while anything is on the timeline (until the last span scrolls off its window), else 2
  const shown = nowT() - st.win;
  const active = visible && (st.seqs.size > 0 || st.rows.some((r) => r.open || r.ev.at(-1)?.t1 > shown) || st.sys?.engine?.status === "loading");
  if (visible) requestAnimationFrame((now) => {
    tl.draw();
    if (open("heat")) hm.draw();
    if (now - lastStrip >= 500 && open("strip")) { sp.draw(); lastStrip = now; }
    if (now - lastKv >= 100) { if (open("pt")) km.draw(now); sv.frame(now); lastKv = now; }
  });
  setTimeout(frame, active ? 1000 / 30 : 500);
})();
