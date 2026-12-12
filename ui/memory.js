import { st, fmtBytes } from "./state.js";
import { pci } from "./memory-plan.js";

const $ = (id) => document.getElementById(id);
const node = (tag, text, cls) => {
  const e = document.createElement(tag);
  if (text !== undefined) e.textContent = text;
  if (cls) e.className = cls;
  return e;
};
const bytes = (n) => n < 1024 ? `${n} B` : fmtBytes(n);
const colors = ["#5898dc", "#b988d6", "#42b1a2", "#bf9b4b", "#cb788b", "#6b9cb5", "#9ca46b", "#967cba", "#b18465", "#7f8b9e"];
const short = { "Model weights": "Weights", "Expert cache": "Experts", "KV and attention cache": "KV cache", "Sequence state": "State", "Workspaces": "Work", "Vision": "Vision", "Image model": "Images",
  "Expert DRAM cache": "Experts", "N-gram DRAM cache": "N-grams", "Snapshot DRAM cache": "Snapshots", "Preloaded experts": "Experts", "Preloaded n-grams": "N-grams",
  "Transfer buffers": "Buffers", "Runtime and heap": "Runtime", "Frontend": "Frontend", "OS": "OS" };   // in-bar labels
const osFill = "repeating-linear-gradient(135deg, #8b95a7 0 4px, #6b7588 4px 8px)";   // hatched: not the engine's to use
const categories = ["Model weights", "Expert cache", "KV and attention cache", "Sequence state", "Workspaces", "Vision", "Expert DRAM cache", "N-gram DRAM cache", "Snapshot DRAM cache",
  "Preloaded experts", "Preloaded n-grams", "Transfer buffers", "Graphs and driver", "Other reserved memory", "Runtime and heap", "Frontend", "Image model"];
function category(space, label) {
  if (/\bimage\b/.test(space)) return "Image model";
  if (/cache/i.test(space) && /DRAM|snapshot/i.test(space)) return /expert/i.test(space) ? "Expert DRAM cache" : /n-gram/i.test(space) ? "N-gram DRAM cache" : "Snapshot DRAM cache";
  if (/n-gram preload/i.test(space)) return "Preloaded n-grams";
  if (/graph|driver/i.test(space)) return "Graphs and driver";
  if (/vision/i.test(space)) return "Vision";
  if (/expert DRAM/i.test(space)) return "Preloaded experts";
  if (/staging|host/i.test(space)) return "Transfer buffers";
  if (/experts/i.test(space)) return "Expert cache";
  if (/KV|indexer cache/i.test(label)) return "KV and attention cache";
  if (/weights|draft head/i.test(label)) return "Model weights";
  if (/state/i.test(space)) return "Sequence state";
  return "Workspaces";
}
function table(head, rows) {
  const t = node("table"), h = node("tr");
  head.forEach((s) => h.append(node("th", s)));
  const thead = node("thead"), body = node("tbody");
  thead.append(h);
  for (const row of rows) {
    const tr = node("tr");
    row.forEach((s) => tr.append(node("td", s)));
    body.append(tr);
  }
  t.append(thead, body);
  const wrap = node("div", undefined, "scroll");
  wrap.append(t);
  return wrap;
}

// a bar per GPU and one for system RAM, each with its allocation tables below (sections: device or -1 -> details)
function capacity(spaces, sections) {
  const host = $("memory-capacity");
  if (!st.sys) { host.replaceChildren(); return; }
  const components = (xs) => {
    const totals = new Map();
    const add = (name, n) => { if (n > 0) totals.set(name, (totals.get(name) || 0) + n); };
    for (const s of xs) {
      for (const p of s.parts || []) add(category(s.name, p.label), p.bytes);
      add("Other reserved memory", s.cap - (s.parts || []).reduce((n, p) => n + p.bytes, 0));
    }
    return [...totals];
  };
  const bars = [];
  // headroom: what the engine may still allocate (Windows: its WDDM budget less its usage); the rest of the unused memory is the OS's
  function bar(name, total, used, parts, detail, section, labels, headroom) {
    if (!total) return;
    const own = parts.reduce((n, [, b]) => n + b, 0), accounted = Math.max(used, own);
    const unused = Math.max(0, total - accounted), free = headroom === undefined ? unused : Math.min(unused, Math.max(0, headroom));
    const other = Math.max(0, used - own), os = unused - free;
    const card = node("div", undefined, "card"), header = node("div", undefined, "card-h"), track = node("div", undefined, "capacity-bar"), legend = node("div", undefined, "capacity-legend");
    header.append(node("h2", name), node("span", `${bytes(total)} total · ${bytes(free)} free`, "sub"));
    const segment = (label, n, color, cls) => {
      const s = node("div", undefined, cls || ""); s.style.width = `${n / Math.max(total, accounted) * 100}%`; s.style.background = color;
      s.title = `${label}: ${bytes(n)}`; s.setAttribute("aria-label", s.title); if (n > 0) track.append(s);
      if (labels && short[label] && n / Math.max(total, accounted) > 0.03) s.textContent = short[label];
      if (n) { const item = node("span"), swatch = node("i"); swatch.style.background = color; item.append(swatch, `${label} ${bytes(n)}`); legend.append(item); }
    };
    segment("OS", os, osFill, "capacity-os");
    segment("Other usage", other, "#465063", "capacity-other");
    segment("Free", free, "transparent", "capacity-free");
    for (const [label, n] of parts) segment(label, n, colors[categories.indexOf(label) % colors.length]);
    track.title = detail;
    card.append(header, track, legend);
    if (accounted > total) card.append(node("div", "Tracked reservations exceed physical capacity; the bar is normalized to reservations.", "hint"));
    if (section) card.append(section);
    bars.push(card);
  }
  for (const [index, gpu] of (st.sys.gpus || []).entries()) {
    const d = st.hello?.memory?.devices?.findIndex((dev) => pci(dev.pci) === pci(gpu.pci)) ?? -1;
    const w = d < 0 ? null : st.stats?.wddm?.[d];
    bar(`GPU ${index} · ${gpu.name.replace("NVIDIA GeForce ", "")}`, gpu.mem_total, gpu.mem_used,
      components(d < 0 ? [] : spaces.filter((s) => s.device === d)),
      "Other usage is device memory outside tracked Flashbang allocations, including untracked driver memory. OS is unused memory " +
      "Windows keeps out of the engine's video memory budget: the engine cannot allocate it.", sections.get(d), true, w ? w.budget - w.usage : undefined);
  }
  const resident = st.sys.proc_rss || 0, parts = components(spaces.filter((s) => s.device < 0));
  const tracked = parts.reduce((n, [, b]) => n + b, 0);
  if (resident > tracked) parts.push(["Runtime and heap", resident - tracked]);
  parts.push(["Frontend", st.sys.frontend_rss || 0]);
  bar("System RAM", st.sys.ram_total, st.sys.ram_used, parts,
    "Flashbang's host buffers at their full size, the rest of the engine's working set, and the frontend.", sections.get(-1), true);
  if (tracked > resident && st.sys.ram_total) bars.at(-1).insertBefore(node("div", `${bytes(tracked - resident)} of the engine's host buffers are not resident (still loading, or paged out by Windows).`, "hint"), bars.at(-1).querySelector(".memory-details"));
  host.replaceChildren(...bars);
}

export function memory() {
  let last = null, lastCaches = null, lastSys = null, snapshot = null, previous = null, timer = null, drawn = 0;
  const button = $("heap-snapshot"), download = $("heap-download"), status = $("heap-status");
  function done(message) {
    clearTimeout(timer);
    timer = null;
    button.disabled = false;
    status.textContent = message;
  }
  button.onclick = async () => {
    button.disabled = true;
    status.textContent = "Taking snapshot…";
    timer = setTimeout(() => done("No reply from the engine; try again when startup completes."), 15000);
    try {
      const r = await fetch("/heap", { method: "POST" });
      if (!r.ok) throw new Error((await r.json()).error?.message || "Heap snapshot failed");
    } catch (e) { done(e.message); }
  };
  download.onclick = () => {
    if (!snapshot) return;
    const url = URL.createObjectURL(new Blob([JSON.stringify(snapshot, null, 2)], { type: "application/json" }));
    const a = node("a");
    a.href = url;
    a.download = `flashbang-heap-${snapshot.time.replaceAll(":", "-")}.json`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };
  return {
    reset() {
      last = lastCaches = lastSys = snapshot = previous = null;
      drawn = 0;
      done("No snapshot yet");
      download.disabled = true;
      $("heap-results").replaceChildren();
    },
    // at most once a second (the stats come every 250 ms); a new memory report at once
    render() {
      if (last === st.mem && performance.now() - drawn < 1000) return;
      drawn = performance.now();
      $("memory-readout").textContent = st.sys ? `${bytes(st.sys.proc_rss || 0)} engine RAM · ${bytes(st.sys.ram_total - st.sys.ram_used)} free system RAM` : "";
      const caches = st.stats?.caches;
      if (last === st.mem && lastCaches === caches && lastSys === st.sys) return;
      last = st.mem; lastCaches = caches; lastSys = st.sys;
      const spaces = (st.mem || []).slice();
      const cache = (name, used, cap) => { if (cap) spaces.push({ name, device: -2, used, cap: used,
        cache: true, parts: [{ label: `${name} · ${bytes(cap)} limit`, bytes: used, count: 1 }] }); };
      if (caches) {
        if (!caches.expert_full) cache("Expert DRAM cache", caches.expert_used, caches.expert_cap);
        cache(caches.ngram_full ? "n-gram preload" : "N-gram DRAM cache", caches.ngram_used, caches.ngram_cap);
        cache("Snapshot DRAM cache", caches.snapshot_used, caches.snapshot_cap);
      }
      const open = new Set([...$("memory-capacity").querySelectorAll("details[open]")].map((d) => d.dataset.group));
      const groups = new Map();
      for (const s of spaces) {
        if (!s.cap && !s.used && !s.cache) continue;
        const key = s.device >= 0 ? s.device : -1;
        if (!groups.has(key)) groups.set(key, []);
        groups.get(key).push(s);
      }
      const sections = new Map([...groups].map(([device, spaces]) => {
        const card = node("details", undefined, "memory-details"), header = node("summary");
        card.dataset.group = `${device}:all`;
        card.open = open.has(card.dataset.group);
        const total = spaces.reduce((n, s) => n + s.cap, 0);
        header.textContent = `${device >= 0 ? "Allocations" : "Host buffers"} · ${bytes(total)} reserved / observed`;
        const totals = new Map();
        const add = (group, label, n, count) => {
          if (!n && !count) return;
          label = label.replace(/^(MTP )?workspace: .*/i, (_, m) => m ? "MTP workspace" : "Workspace");
          if (!totals.has(group)) totals.set(group, new Map());
          const items = totals.get(group), old = items.get(label) || [0, 0];
          items.set(label, [old[0] + n, old[1] + count]);
        };
        for (const s of spaces) {
          for (const p of s.parts) add(category(s.name, p.label), p.label, p.bytes, p.count || 1);
          const payload = s.parts.reduce((n, p) => n + p.bytes, 0);
          if (s.used > payload) add("Other reserved memory", "Alignment padding", s.used - payload, 0);
          if (s.cap > s.used) add("Other reserved memory", "Unused capacity", s.cap - s.used, 0);
        }
        card.append(header);
        const sum = (items) => [...items.values()].reduce((n, v) => n + v[0], 0);
        for (const [name, items] of [...totals].sort((a, b) => sum(b[1]) - sum(a[1]))) {
          const details = node("details", undefined, "memory-category"), summary = node("summary");
          details.dataset.group = `${device}:${name}`;
          details.open = open.has(details.dataset.group);
          summary.append(node("span", name), node("strong", bytes(sum(items))));
          details.append(summary, table(["Allocation", "Memory", "Buffers"], [...items].sort((a, b) => b[1][0] - a[1][0])
            .map(([label, [n, count]]) => [label, bytes(n), count || "—"])));
          card.append(details);
        }
        return [device, card];
      }));
      capacity(spaces, sections);
    },
    snapshot(data) {
      previous = snapshot;
      snapshot = { ...data, time: new Date().toISOString(), model: st.hello?.model };
      const total = data.categories.reduce((n, c) => n + c.bytes, 0);
      const overhead = data.categories.reduce((n, c) => n + c.overhead, 0);
      const count = data.categories.reduce((n, c) => n + c.count, 0);
      done(`${new Date().toLocaleTimeString()} · ${bytes(total)} live · ${count.toLocaleString()} allocations · ${bytes(overhead)} tracking/alignment overhead`);
      download.disabled = false;
      const rows = [...data.categories].filter((c) => c.bytes || c.peak).sort((a, b) => b.bytes - a.bytes).map((c) => {
        const old = previous?.categories.find((v) => v.name === c.name), delta = old ? c.bytes - old.bytes : null;
        return [c.name, bytes(c.bytes), c.count.toLocaleString(), bytes(c.peak), delta === null ? "—" : `${delta < 0 ? "−" : "+"}${bytes(Math.abs(delta))}`];
      });
      $("heap-results").replaceChildren(table(["Category", "Live memory", "Allocations", "Peak", "Change"], rows));
    },
  };
}
