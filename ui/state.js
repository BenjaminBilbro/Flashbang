// Shared state of the UI: what the backend and the front end sent, and the clock mapping.
const palette = new Map();
export const clearStyle = () => palette.clear();
export const css = (v) => {
  if (!palette.has(v)) palette.set(v, getComputedStyle(document.documentElement).getPropertyValue(v).trim());
  return palette.get(v);
};

// job kind -> family (legend order = categorical order), label ink on the fill
export const FAMILIES = [
  { id: "gdn", name: "GDN mixer", kinds: ["gdn"], color: "--k-gdn", ink: "#ffffff" },
  // QFN's QSA mixers; the other models' attention, Inkling's layer visits (the engine names the kind for its model)
  { id: "qsa", name: "QSA mixer", kinds: ["qsa", "attention", "layer"], color: "--k-qsa", ink: "#ffffff" },
  { id: "experts", name: "experts", kinds: ["experts"], color: "--k-experts", ink: "#ffffff" },
  { id: "edge", name: "embed / n-gram / vision", kinds: ["embed", "ngram", "engram", "vision"], color: "--k-edge", ink: "#0b0b0b" },
  { id: "head", name: "head", kinds: ["head"], color: "--k-head", ink: "#0b0b0b" },
  { id: "mtp", name: "MTP drafts", kinds: ["mtp"], color: "--k-mtp", ink: "#ffffff" },
  { id: "image", name: "images", kinds: ["image text", "denoise", "image decode"], color: "--k-image", ink: "#0b0b0b" },   // the image model's
  { id: "copy", name: "copy", kinds: ["copy"], color: "--k-copy", ink: "#ffffff" },
  { id: "glue", name: "route / combine", kinds: ["route", "combine"], color: "--k-glue", ink: "#0b0b0b" },
  { id: "step", name: "plan / step / load", kinds: ["plan", "step", "load"], color: "--k-step", ink: "#ffffff" },
  { id: "kvout", name: "KV store", kinds: ["kv store"], color: "--k-kvout", ink: "#0b0b0b" },
  { id: "kvin", name: "KV load", kinds: ["kv load"], color: "--k-kvin", ink: "#0b0b0b" },
];

// waves: a letter and a color each (--wave-0 ...)
export const waveName = (w) => "ABCDEFGH"[w] || String(w);
export const waveColor = (w) => css(`--wave-${w % 8}`);

export const st = {
  hello: null,             // the backend's hello: telemetry rows, job kinds, slots, context, bounds
  waves: 0,                // waves (from the hello's wave rows)
  rows: [],                // per telemetry row: { name, group, ev (closed spans), open (a running span), gpu, cpu }
  kinds: [],               // job kind names
  copies: [],              // what a copy moves, by a span's `what`
  style: [],               // per kind: { color, ink }
  famOf: [],               // famOf[kind] = family index
  offset: -Infinity,       // backend clock - performance.now(), ms (from the least delayed frame)
  samples: [],             // recent offset samples
  latestT: 0,              // latest received backend timestamp, ms
  lag: 100,                // the view trails received telemetry by this many ms: more than the gaps between batches,
                           // so the clock carried on between them stays behind the newest data
  paused: false,
  tPause: 0,               // the paused view's right edge, ms; moves when panned
  win: 50,                 // the timeline's window, ms
  stats: null,             // the last stats, machine (sys) and memory frames
  sys: null,
  mem: null,
  steps: new Map(),        // step id -> { w, T, pre, seg, t (local ms), done }
  waveStep: [],            // per wave: the last step planned
  seqs: new Map(),         // request id -> sequence in flight
  done: [],                // recently finished sequences
  slots: [],               // per slot: { id, w, prompt, kv, gen, lit (local ms until), admitted, released }
  pictures: false,         // Residual view paints (dream.js)
  onEvent: [],             // listeners (e, row) for each closed span
  onStep: [],              // listeners (step info) for each planned step
};

// backend clock, ms: the latest telemetry's, carried on by the local clock between frames (at most one stats frame's
// 250 ms past it), so the view scrolls smoothly when no events arrive
export const nowT = () => (st.paused ? st.tPause : Math.max(st.latestT, Math.min(performance.now() + st.offset, st.latestT + 250)) - st.lag);
export const fmtDur = (ms) => (ms >= 1 ? `${ms.toFixed(2)} ms` : `${(ms * 1000).toFixed(1)} µs`);
export const fmtBytes = (b) => (b >= 1 << 30 ? `${(b / (1 << 30)).toFixed(2)} GiB` : b >= 1 << 20 ? `${(b / (1 << 20)).toFixed(1)} MiB` : `${(b / 1024).toFixed(1)} KiB`);
export const fmtNum = (v, d = 0) => (v >= 10000 ? `${(v / 1000).toFixed(1)}K` : v.toFixed(d));

// darker step of a hex color, for the CPU part of a load bar
export function darker(hex, f = 0.62) {
  const n = parseInt(hex.slice(1), 16), c = (s) => Math.round(((n >> s) & 255) * f);
  return `rgb(${c(16)}, ${c(8)}, ${c(0)})`;
}

export function setHello(j) {
  st.steps.clear();
  st.seqs.clear();
  st.done.length = st.waveStep.length = st.samples.length = 0;
  st.stats = st.mem = null;
  st.offset = j.now / 1e6 - performance.now();
  st.latestT = j.now / 1e6;
  st.paused = false;
  st.hello = j;
  st.kinds = j.kinds;
  FAMILIES[1].name = j.kinds.includes("layer") ? "layers" : j.kinds.includes("attention") ? "attention" : "QSA mixer";
  st.copies = j.copies || [];
  st.famOf = j.kinds.map((k) => Math.max(0, FAMILIES.findIndex((f) => f.kinds.includes(k))));
  st.style = j.kinds.map((k, i) => {
    const f = FAMILIES[st.famOf[i]];
    return { color: css(f.color), ink: f.ink };
  });
  st.rows = j.rows.map((r) => ({ name: r.name, group: r.group, ev: [], open: null,
    gpu: r.name.endsWith("compute"), cpu: r.group === "CPU" }));
  st.waves = j.rows.filter((r) => r.group === "steps").length;
  const n = j.slots || 0;
  st.slots = Array.from({ length: n }, () => null);
}

// a context menu at (x, y): groups of { title, items: [{ label, on (checked), act }] }; closes on any click or Escape
export function menu(x, y, groups) {
  document.querySelector(".menu")?.remove();
  const m = document.createElement("div");
  m.className = "menu";
  m.setAttribute("role", "menu");
  for (const g of groups) {
    const h = document.createElement("div");
    h.className = "menu-h";
    h.textContent = g.title;
    m.append(h);
    for (const it of g.items) {
      const b = document.createElement("button");
      b.setAttribute("role", "menuitemradio");
      b.setAttribute("aria-checked", String(!!it.on));
      b.className = it.on ? "on" : "";
      b.textContent = it.label;
      b.onclick = () => { close(); it.act(); };
      m.append(b);
    }
  }
  document.body.append(m);
  m.style.left = Math.min(x, window.innerWidth - m.offsetWidth - 4) + "px";
  m.style.top = Math.min(y, window.innerHeight - m.offsetHeight - 4) + "px";
  m.querySelector("button.on, button")?.focus();
  const away = (e) => { if (!m.contains(e.target)) close(); }, key = (e) => { if (e.key === "Escape") close(); };
  function close() {
    m.remove();
    document.removeEventListener("pointerdown", away, true);
    document.removeEventListener("keydown", key, true);
    window.removeEventListener("blur", close);
  }
  document.addEventListener("pointerdown", away, true);
  document.addEventListener("keydown", key, true);
  window.addEventListener("blur", close);
}

// tooltip helper: lines of text, the first one large
export function showTip(tip, x, y, first, lines, host) {
  tip.replaceChildren();
  const v = document.createElement("div");
  v.className = "v";
  v.textContent = first;
  tip.append(v);
  for (const l of lines) {
    const d = document.createElement("div");
    d.className = "s";
    d.textContent = l;
    tip.append(d);
  }
  tip.style.display = "block";
  tip.style.left = Math.max(4, Math.min(x + 14, host.clientWidth - tip.offsetWidth - 4)) + "px";
  tip.style.top = y + 14 + "px";
}
