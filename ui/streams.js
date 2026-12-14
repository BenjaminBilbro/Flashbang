// Stream list (dashboard, full width under the timeline): one row per sequence with a status icon, its wave (a chip in
// the wave's color, lit while a step with the stream runs), its slot, prefill progress, counts, rate and, on a second
// line, a token band; or in console mode a grid of cards, each with a terminal thumbnail (F_TEXT from the front end).
// Finished streams fade out after four seconds; an open terminal popover keeps its final screen and stats until closed.
// An image being made is a row or a card too, with its steps and its picture (F_DRAW: the previews its client asked for,
// then the finished one, which stays a while).
import { st, waveName, waveColor } from "./state.js";
import { Terminal, TerminalRenderer, terminalView } from "./terminal.js";

const KEEP = 90, RECENT = 400, LINGER = 4000, PICTURE = 15000;   // ms a finished stream and a finished picture stay
const REASON = { 1: "stop", 2: "length", 3: "cancelled", 4: "context full", 5: "engine disconnected" };

const el = (tag, cls, text) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
};

const NS = "http://www.w3.org/2000/svg";

const svg = (tag, attrs) => {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs)
    e.setAttribute(k, attrs[k]);
  return e;
};

// status icon: decode (green dot), prefill / reprefill (a ring filling with the progress), queued (hollow), parked
// (pause bars), done (by reason)
function icon(row, state, frac, reason) {
  const key = `${state}:${frac ? Math.round(frac * 40) : 0}:${reason || 0}`;
  if (row.iconKey === key) return;
  row.iconKey = key;
  const s = svg("svg", { width: 16, height: 16, viewBox: "0 0 16 16", "aria-hidden": "true" });

  const ring = (color) => {
    s.append(svg("circle", { cx: 8, cy: 8, r: 6, fill: "none", stroke: "var(--surface-3)", "stroke-width": 2.5 }));
    const c = 2 * Math.PI * 6;
    s.append(svg("circle", { cx: 8, cy: 8, r: 6, fill: "none", stroke: color, "stroke-width": 2.5, "stroke-linecap": "round",
      "stroke-dasharray": `${(c * Math.max(0.04, frac)).toFixed(2)} ${c.toFixed(2)}`, transform: "rotate(-90 8 8)" }));
  };

  if (state === "decode") s.append(svg("circle", { cx: 8, cy: 8, r: 5, fill: "var(--good)" }));
  else if (state === "prefill") ring("var(--cyan)");
  else if (state === "reprefill") ring("var(--k-lens)");
  else if (state === "drawing") ring("var(--k-image)");
  else if (state === "queued") s.append(svg("circle", { cx: 8, cy: 8, r: 5, fill: "none", stroke: "var(--text-muted)", "stroke-width": 1.5 }));
  else if (state === "parked") s.append(svg("path", { d: "M5.5 4.5v7M10.5 4.5v7", stroke: "var(--text-secondary)", "stroke-width": 2.2, "stroke-linecap": "round" }));
  else if (reason === 1) s.append(svg("path", { d: "M3.5 8.5l3 3 6-7", fill: "none", stroke: "var(--good)", "stroke-width": 2, "stroke-linecap": "round", "stroke-linejoin": "round" }));
  else if (reason === 2) s.append(svg("rect", { x: 4, y: 4, width: 8, height: 8, rx: 1.5, fill: "var(--text-secondary)" }));
  else if (reason === 3) s.append(svg("path", { d: "M4.5 4.5l7 7M11.5 4.5l-7 7", stroke: "var(--serious)", "stroke-width": 2, "stroke-linecap": "round" }));
  else s.append(svg("path", { d: "M8 3.5v6M8 12v.5", stroke: "var(--critical)", "stroke-width": 2.2, "stroke-linecap": "round" }));
  row.icon.replaceChildren(s);

  row.icon.title = state === "done" ? `ended: ${REASON[reason] || reason}` : state === "reprefill" ? "prefilling again (after a settings change)"
    : state === "parked" ? "parked in host memory at a page boundary, waiting for its turn" : state;
}

// pin(id): have Residual view's pictures (ui/dream.js) follow stream id (0: as set)
export function streams(host, sub, modes, pin) {
  const rows = new Map();   // request id -> row
  const images = new Map();   // request id -> an image's row
  let waiting = new Map();  // request id -> [id, prompt tokens, max new]: submitted to the front end, no slot yet
  let mode = "tokens", renderer, selected, seen = 0, pinned = 0;
  const observer = new IntersectionObserver((entries) => {
    for (const e of entries) e.target.stream.visible = e.isIntersecting;
  });
  const dialog = el("dialog", "stream-dialog"), heading = el("div", "card-h"), title = el("h2"), close = el("button", "right", "Close"),
    large = el("div", "terminal-large"), screen = terminalView(720), stats = el("div", "readout"), note = el("div", "hint");
  title.id = "stream-dialog-title";
  dialog.setAttribute("aria-labelledby", title.id);
  heading.append(title, close); large.append(screen.host); dialog.append(heading, large, stats, note);
  document.body.append(dialog);
  close.onclick = () => dialog.close();
  dialog.addEventListener("close", () => { selected = null; });
  dialog.addEventListener("click", (e) => {
    const b = dialog.getBoundingClientRect();
    if (e.target === dialog && (e.clientX < b.left || e.clientX > b.right || e.clientY < b.top || e.clientY > b.bottom)) dialog.close();
  });

  // an image's picture over the page, as it comes
  const zoom = el("dialog", "stream-dialog pic-dialog"), zhead = el("div", "card-h"), zname = el("h2"), zclose = el("button", "right", "Close"), zimg = el("img");
  let zoomed = null;
  zname.id = "pic-dialog-title";
  zoom.setAttribute("aria-labelledby", zname.id);
  zhead.append(zname, zclose);
  zoom.append(zhead, zimg);
  document.body.append(zoom);
  zclose.onclick = zimg.onclick = () => zoom.close();
  zoom.addEventListener("close", () => { zoomed = null; });
  zoom.addEventListener("click", (e) => { if (e.target === zoom) zoom.close(); });
  function look(r) {
    zoomed = r;
    zname.textContent = `${r.img.alt} · ${r.size}`;
    zimg.src = r.img.src;
    zimg.alt = r.img.alt;
    if (!zoom.open) zoom.showModal();
  }

  function reset() { dialog.close(); zoom.close(); selected = null; observer.disconnect(); rows.clear(); images.clear(); waiting.clear(); host.replaceChildren(); }

  function details() {
    if (!selected) return;
    const r = selected, q = st.seqs.get(r.id) || r.q || {}, now = r.ended || performance.now();
    title.textContent = `Stream #${r.id}`;
    screen.cursor.hidden = !!r.ended;
    const rate = q.first && q.gen - q.gen0 > 1 ? `${((q.gen - q.gen0) / ((now - q.first) / 1000)).toFixed(1)} tok/s` : "—";
    const items = [["Status", r.ended ? REASON[r.reason] || "ended" : r.phase.textContent || "queued"],
      ["Prompt tokens", q.prompt ?? r.wait?.[1] ?? "—"], ["Generated / limit", `${q.gen ?? 0} / ${q.max ?? r.wait?.[2] ?? "—"}`],
      ["KV tokens", q.kv ?? 0], ["Rate", rate], ["Age", `${((now - (q.t0 || r.started)) / 1000).toFixed(1)} s`],
      ["Slot", q.slot >= 0 ? q.slot : "—"], ["Wave", q.w >= 0 ? waveName(q.w) : "—"]];
    stats.replaceChildren(...items.map(([label, value]) => {
      const d = el("div", "ro"); d.append(el("span", "rok", label), el("span", "rov", value)); return d;
    }));
    note.textContent = "80 × 25 · generated text · ASCII (other characters display as ?)" +
      (r.replayed ? " · Reconnected: starts with the server’s recent token tail." : "");
  }

  function preview(r) {
    if (r.view) return;
    const button = el("button", "terminal-thumb"), view = r.view = terminalView();
    button.setAttribute("aria-label", `Open terminal and stats for stream #${r.id}`);
    button.title = "Open terminal and stream stats";
    button.append(view.host); r.d.append(button);
    button.stream = r; r.preview = button;
    observer.observe(button);
    button.onclick = () => {
      selected = r; screen.version = -1;
      details(); renderer.draw(r.terminal, [screen]); dialog.showModal();
    };
  }

  function setMode(next) {
    if (next === "console") {
      renderer ||= new TerminalRenderer();
      if (!renderer.gl) {
        const button = modes.querySelector('[data-stream-mode="console"]');
        button.disabled = true; button.title = "Console previews require WebGL 2";
        return;
      }
      for (const r of rows.values()) preview(r);
    }
    mode = next;
    host.classList.toggle("console-mode", mode === "console");
    modes.querySelectorAll("button").forEach((b) => {
      b.classList.toggle("on", b.dataset.streamMode === mode);
      b.setAttribute("aria-pressed", String(b.dataset.streamMode === mode));
    });
    localStorage.setItem("fb.streamMode", mode);
    update();
  }
  modes.addEventListener("click", (e) => { if (e.target.dataset.streamMode) setMode(e.target.dataset.streamMode); });
  setMode(localStorage.getItem("fb.streamMode") === "console" ? "console" : "tokens");

  function row(id) {
    let r = rows.get(id);
    if (r) return r;
    const d = el("div", "srow"), ic = el("span", "sicon"), wave = el("span", "swave"), name = el("span", "sid", `#${id}`),
      where = el("span", "swhere"), phase = el("span", "sphase"), bar = el("span", "sbar"), fill = el("i"), counts = el("span", "scount"),
      rate = el("span", "srate"), tail = el("div", "tail"), eye = el("button", "seye");
    bar.append(fill);
    const s = svg("svg", { width: 16, height: 16, viewBox: "0 0 16 16", fill: "none", stroke: "currentColor", "stroke-width": 1.4, "aria-hidden": "true" });
    s.append(svg("path", { d: "M1.5 8S4 3.8 8 3.8 14.5 8 14.5 8 12 12.2 8 12.2 1.5 8 1.5 8z" }), svg("circle", { cx: 8, cy: 8, r: 2 }));
    eye.append(s);
    eye.onclick = () => {
      pin(pinned = pinned === id ? 0 : id);
      eyes();
    };
    const ph = el("span", "sph");
    ph.append(phase, bar);
    d.append(ic, wave, name, where, ph, counts, rate, eye, tail);
    r = { id, d, eye, recent: [], icon: ic, wave, where, phase, bar, fill, counts, rate, tail, n: 0, ended: 0, reason: 0, last: 0, iconKey: "", w: -1, litKey: "",
      terminal: new Terminal(), started: performance.now() };
    rows.set(id, r);
    host.append(d);
    if (mode === "console") preview(r);
    eyes();
    return r;
  }

  // the streams' eyes: lit for the one the pictures are of, framed for the one chosen
  function eyes() {
    for (const r of rows.values()) {
      const on = r.id === seen, held = r.id === pinned;
      r.eye.classList.toggle("on", on);
      r.eye.classList.toggle("pinned", held);
      r.eye.setAttribute("aria-pressed", String(held));
      r.eye.title = held ? "Residual view shows this stream until it ends: click to let it go on" :
        on ? "Residual view shows this stream now: click to keep it here" : "Show this stream in Residual view";
      r.eye.setAttribute("aria-label", r.eye.title);
    }
  }

  function followed(id) {
    if (id === seen) return;
    seen = id;
    eyes();
  }

  // the text of a stream's last n tokens before its token `at`
  function words(id, at, n) {
    const r = rows.get(id), q = st.seqs.get(id) || r?.q;
    if (!r || !q) return "";
    const end = r.recent.length - Math.max(0, q.prompt + q.gen - at);
    return r.recent.slice(Math.max(0, end - n), Math.max(0, end)).join("");
  }

  function text(id, pieces) {
    const r = row(id), now = performance.now();
    for (const p of pieces) {
      r.terminal.write(p);
      r.recent.push(p);
      const t = el("span", `tk${r.n++ & 1 ? " o" : ""} new`);
      t.until = now + 1600;
      if (p === "") {
        t.textContent = "∅";
        t.classList.add("sp");
      } else if (/^\s+$/.test(p) && p.includes("\n")) {
        t.textContent = "↵".repeat(Math.min(3, (p.match(/\n/g) || []).length));
        t.classList.add("sp");
      } else t.textContent = p.replace(/\n/g, "↵").replace(/\t/g, "⇥");
      r.tail.append(t);
    }
    r.recent.splice(0, r.recent.length - RECENT);
    while (r.tail.childElementCount > KEEP)
      r.tail.firstElementChild.remove();
    r.last = now;
  }

  // an image: its size and steps, then each as it comes: steps done, its picture (a small JPEG), its end
  function draw(j) {
    let r = images.get(j.id);
    if (!r) {
      if (!j.w) return;   // over before this page connected
      const d = el("div", "srow"), chip = el("span", "swave"), ph = el("span", "sph"), phase = el("span", "sphase"), bar = el("span", "sbar"),
        fill = el("i"), time = el("span", "srate"), pic = el("div", "spic"), frame = el("div"), img = el("img");
      r = { d, icon: el("span", "sicon"), phase, bar, fill, time, pic, img, size: `${j.w} × ${j.h}`, t0: performance.now(), ended: 0 };
      chip.style.background = "var(--k-image)";
      chip.title = "an image";
      img.alt = `Image #${j.id}`;
      img.title = "Look at it larger";
      img.tabIndex = 0;
      img.setAttribute("role", "button");
      img.onclick = () => look(r);
      img.onkeydown = (k) => { if (k.key === "Enter") look(r); };
      bar.append(fill);
      ph.append(phase, bar);
      frame.append(img);
      pic.append(frame);
      d.append(r.icon, chip, el("span", "sid", `#${j.id}`), el("span", "swhere", "image"), ph, el("span", "scount", r.size), time, pic);
      images.set(j.id, r);
      host.append(d);
    }
    if (j.done >= 0 && r.done === undefined) r.t0 = performance.now();   // its turn
    if (j.end) r.ended = performance.now();
    if (j.jpeg) {
      r.img.src = `data:image/jpeg;base64,${j.jpeg}`;
      if (zoomed === r) zimg.src = r.img.src;
    }
    Object.assign(r, { steps: j.steps ?? r.steps, done: j.done ?? r.done, end: j.end ?? r.end });
    paint(r, performance.now());
  }

  function paint(r, now) {
    const frac = r.end === "done" ? 1 : (r.done || 0) / r.steps, stay = r.end === "done" ? PICTURE : LINGER;
    icon(r, r.ended ? "done" : r.done === undefined ? "queued" : "drawing", frac, r.end === "done" ? 1 : r.end === "cancelled" ? 3 : 5);
    r.phase.textContent = r.end ? { done: "drawn", cancelled: "cancelled", failed: "failed" }[r.end] : r.done === undefined ? "queued" : `step ${r.done} of ${r.steps}`;
    r.bar.style.display = r.ended || r.done === undefined ? "none" : "";
    r.fill.style.width = `${(frac * 100).toFixed(1)}%`;
    r.time.textContent = r.done === undefined ? "" : `${(((r.ended || now) - r.t0) / 1000).toFixed(1)} s`;
    r.pic.classList.toggle("none", !r.img.src);
    r.d.style.opacity = r.ended ? String(Math.max(0.15, Math.min(1, (r.ended + stay - now) / LINGER))) : "";
    return !r.ended || now - r.ended < stay;
  }

  function end(id, reason, gen) {
    const r = row(id);
    r.ended ||= performance.now();
    r.reason = reason;
    const q = st.seqs.get(id);
    if (q) r.q = { ...q, gen: gen ?? q.gen };
  }

  function queued(list) {
    waiting = new Map((list || []).map((q) => [q[0], q]));
    for (const id of waiting.keys())
      row(id);
  }

  function sync(tails) { for (const [id, pieces] of Object.entries(tails || {})) {
    const r = row(+id);
    r.tail.replaceChildren();
    r.recent.length = 0;
    r.terminal.clear();
    r.replayed = true;
    text(+id, pieces);
    r.tail.querySelectorAll(".new").forEach((x) => x.classList.remove("new"));
  }
  }

  // twice a second: the columns, from the sequences the backend reported
  function update() {
    const now = performance.now();
    host.classList.toggle("mind", st.pictures);
    for (const q of st.seqs.values())
      row(q.id);
    let live = 0;
    for (const r of rows.values()) {
      const q = st.seqs.get(r.id), w = waiting.get(r.id);
      if (q) r.q = { ...q };
      if (w) r.wait = w;
      if (!q && w && !r.ended) {   // waiting for a slot
        icon(r, "queued", 0, 0);
        r.where.textContent = "no slot yet";
        r.phase.textContent = st.sys?.engine?.status === "loading" ? "waiting: the model is loading" : "queued";
        r.bar.style.display = "none";
        r.counts.textContent = `${w[1]} prompt · max ${w[2]}`;
        r.rate.textContent = "";
        continue;
      }
      if (!q && !r.ended) r.ended = now, r.reason = r.reason || 1;
      if (r.ended && now - r.ended > LINGER) {
        if (r.preview) observer.unobserve(r.preview);
        r.d.remove();
        rows.delete(r.id);
        if (pinned === r.id) pinned = 0;
        continue;
      }
      const state = r.ended ? "done" : q.phase === "queued" ? "queued" : q.phase === "parked" ? "parked" : q.phase === "decode" ? "decode"
        : q.reset ? "reprefill" : "prefill";
      const frac = q && q.prompt ? Math.min(1, q.kv / q.prompt) : 0;
      icon(r, state, frac, r.reason);
      r.d.classList.toggle("ended", !!r.ended);
      r.d.classList.toggle("re", state === "reprefill");
      r.d.classList.toggle("parked", state === "parked");
      r.d.style.opacity = r.ended ? String(Math.max(0.15, 1 - (now - r.ended) / LINGER)) : "";
      r.d.classList.toggle("hot", !r.ended && now - r.last < 300);
      if (!q) {
        r.phase.textContent = REASON[r.reason] || "ended";
        r.bar.style.display = "none";
        continue;
      }
      live++;
      r.where.textContent = q.slot >= 0 ? `slot ${q.slot}` : "parked";
      const pre = state === "prefill" || state === "reprefill";
      r.phase.textContent = pre ? `${state === "reprefill" ? "re-prefill" : "prefill"} ${Math.round(frac * 100)}%` : state === "decode" ? "decoding"
        : state === "parked" ? "waiting its turn" : state;
      r.bar.style.display = pre ? "" : "none";
      r.fill.style.width = `${(frac * 100).toFixed(1)}%`;
      r.counts.textContent = `${q.kv} ctx · ${q.gen}${q.max ? `/${q.max}` : ""}`;
      r.counts.title = `${q.kv} tokens in its KV cache, ${q.gen} generated of at most ${q.max}`;
      r.rate.textContent = q.first && q.gen - q.gen0 > 1 ? `${((q.gen - q.gen0) / ((now - q.first) / 1000)).toFixed(1)}/s` : "";
    }

    for (const [id, r] of images) {
      if (paint(r, now)) continue;
      r.d.remove();
      images.delete(id);
    }
    const drawing = [...images.values()].filter((r) => !r.ended).length;

    details();
    sub.textContent = (live ? `${live} running` : "no streams") + (waiting.size ? ` · ${waiting.size} queued` : "") +
      (drawing ? ` · ${drawing} image${drawing > 1 ? "s" : ""}` : "") +
      (live ? mode === "console" ? " · click a console to expand" : " · newest token on the right" : "");
  }

  // every frame: the wave chip in its wave's color, and the row tinted with it, lit while a step with the stream runs
  // (150 ms afterglow); a finished stream keeps its last wave, unlit
  function frame(now) {
    for (const r of rows.values()) {
      const views = [];
      if (mode === "console" && r.visible) { r.view.cursor.hidden = !!r.ended; views.push(r.view); }
      if (selected === r) views.push(screen);
      if (views.length) renderer.draw(r.terminal, views);
      for (const t of r.tail.children) if (t.until && now >= t.until) { t.classList.remove("new"); t.until = 0; }
      const q = st.seqs.get(r.id), s = q && st.slots[q.slot];
      if (q) r.w = q.w;
      const lit = s && s.id === r.id && !s.released ? Math.max(0, Math.min(1, 1 + (s.lit - now) / 150)) : 0;
      const key = `${r.w}:${lit.toFixed(1)}`;
      if (key === r.litKey) continue;
      r.litKey = key;
      if (r.w < 0) continue;
      const c = waveColor(r.w);
      r.wave.textContent = waveName(r.w);
      r.wave.style.background = c;
      r.wave.style.opacity = (0.35 + 0.65 * lit).toFixed(2);
      r.wave.style.boxShadow = lit > 0 ? `0 0 ${(10 * lit).toFixed(1)}px ${c}` : "";
      r.d.style.background = lit > 0 ? `color-mix(in srgb, ${c} ${Math.round(8 * lit)}%, transparent)` : "";
    }
    if (selected && !rows.has(selected.id)) renderer.draw(selected.terminal, [screen]);
  }

  return { text, end, sync, queued, draw, update, frame, reset, words, followed };
}
