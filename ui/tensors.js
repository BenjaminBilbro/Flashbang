import { st, fmtBytes } from "./state.js";
import { gpuOf } from "./memory-plan.js";

// colors by bits per weight: 1-8 bit quantizations, then 16- and 32-bit floats
const palette = ["#b56ad7", "#ad6dc4", "#ca739c", "#629edc", "#49bda6", "#b6af60", "#d69a63", "#bbb8c9"];
const bits = (type) => +(type.match(/\d+/)?.[0] || 8);
const color = (type) => bits(type) >= 32 ? "#7b7f95" : bits(type) >= 16 ? "#9aa0b8" : palette[Math.min(8, bits(type)) - 1];
const kind = (type) => bits(type) >= 32 ? "F32" : bits(type) >= 16 ? "F16" : `Q${bits(type)}`;

const node = (tag, cls, text) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
};
const short = (name) => name.replace(/^blk\.\d+\.|^mtp\./, "").replace(/\.weight$/, "");
const pretty = (name) => short(name).replace(/[_.]/g, " ");
const sum = (ts) => ts.reduce((n, t) => n + t.bytes, 0);

// The layer columns in forward-pass order: a tensor goes to the first column whose pattern matches its short name.
// GDN and attention layers share columns where they play the same role (qkv, out).
const COLUMNS = [
  ["attn norm", /^attn_norm$/],
  ["hc attn down", /^hc_attn_down$/],
  ["hc attn up", /^hc_attn_up$/],
  ["hc attn inject", /^hc_attn_inject$/],
  ["qkv", /^attn_(qkv|q|k|v)$/],
  ["gate", /^attn_gate$/],
  ["mixer small", /^(ssm_(?!out)|attn_[qk]_norm|indexer\.|hc_attn_norm)/],
  ["out", /^(ssm_out|attn_output)$/],
  ["ffn norm", /^(post_attention_norm|hc_ffn_norm)$/],
  ["hc ffn down", /^hc_ffn_down$/],
  ["hc ffn up", /^hc_ffn_up$/],
  ["hc ffn inject", /^hc_ffn_inject$/],
  ["router", /^ffn_gate_inp(_shexp)?$/],
  ["ffn gate", /^ffn_gate(_shexp)?$/],
  ["ffn up", /^ffn_up(_shexp)?$/],
  ["ffn down", /^ffn_down(_shexp)?$/],
  ["experts gate", /^ffn_gate_exps$/],
  ["experts up", /^ffn_up_exps$/],
  ["experts down", /^ffn_down_exps$/],
  ["other", /./],
];
const isBank = (column) => column.startsWith("experts");
const columnOf = (t) => COLUMNS.find(([, re]) => re.test(short(t.name)))[0];
const qkvOrder = (t) => ["attn_qkv", "attn_q", "attn_k", "attn_v"].indexOf(short(t.name));

// round tick steps for an axis over [lo, hi]
function ticks(lo, hi, count = 5) {
  const raw = (hi - lo) / count, mag = 10 ** Math.floor(Math.log10(raw)), step = [1, 2, 5, 10].map((m) => m * mag).find((s) => s >= raw);
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) out.push(Math.abs(v) < step * 1e-9 ? 0 : v);
  return { step, out };
}

// the stats an exported histogram carries in its "stats" text chunk
function pngStats(b) {
  const dv = new DataView(b.buffer);
  for (let o = 8; o + 12 <= b.length; o += 12 + dv.getUint32(o)) {
    const text = String.fromCharCode(...b.subarray(o + 4, o + 8)) === "tEXt" && new TextDecoder().decode(b.subarray(o + 8, o + 8 + dv.getUint32(o)));
    if (text && text.startsWith("stats\0")) return JSON.parse(text.slice(6));
  }
  return {};
}

export function tensorView(host) {
  let source = null, chosen = null, timer = null, bankNodes = [], lastData = null;
  const title = node("div", "card-h"), heading = node("h2", "", "Model forward pass"), summary = node("span", "sub");
  const scale = node("select"), zoom = node("select");
  scale.setAttribute("aria-label", "Tensor size scale");
  for (const [value, text] of [["banks", "Separate expert scale"], ["all", "One size scale"]]) {
    const o = node("option", "", text);
    o.value = value;
    scale.append(o);
  }
  zoom.setAttribute("aria-label", "Model zoom");
  for (const n of [1, 2, 4, 8]) {
    const o = node("option", "", `${n}×`);
    o.value = n;
    zoom.append(o);
  }
  title.append(heading, summary, scale, zoom);
  const legend = node("div", "legend"), note = node("div", "hint"), scroll = node("div", "model-scroll"), rows = node("div", "model-rows");
  scroll.append(rows);
  host.append(title, legend, note, scroll);

  // the tensor pop-up: every value, sorted (quantiles), as a step plot
  const dialog = node("dialog", "tensor-dialog"), top = node("div", "card-h"), name = node("h2"), close = node("button", "", "Close");
  const metadata = node("div", "hint"), status = node("p", "hint"), plot = node("canvas"), stats = node("div", "tensor-stats");
  const image = node("img");
  plot.setAttribute("aria-label", "Sorted tensor values");
  image.alt = "Sorted tensor values, drawn when the model was exported";
  top.append(name, close);
  dialog.append(top, metadata, status, plot, image, stats);
  document.body.append(dialog);
  close.onclick = () => dialog.close();
  dialog.addEventListener("close", () => { clearTimeout(timer); chosen = null; lastData = null; });
  new ResizeObserver(() => { if (lastData) draw(lastData); }).observe(plot);

  async function sample(t) {
    clearTimeout(timer);
    chosen = t;
    lastData = null;
    const elements = t.shape.reduce((a, b) => a * b, 1);
    metadata.textContent = `${t.type.toUpperCase()} · ${t.shape.filter((n, i) => n !== 1 || i < 2).join(" × ")} · ${fmtBytes(t.bytes)} · ` +
      `${(8 * t.bytes / elements).toFixed(3)} bits/weight including scales`;
    status.hidden = false;
    status.textContent = `Reading all ${elements.toLocaleString()} values…`;
    plot.hidden = image.hidden = true;
    stats.replaceChildren();
    timer = setTimeout(() => { status.textContent = "No reply received. Click the tensor again to retry."; }, 120000);
    try {
      const r = await fetch("/tensor", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name: t.name }) });
      if (!r.ok) throw new Error((await r.json()).error?.message || "Tensor request failed");
    } catch (e) {
      if (chosen === t) { clearTimeout(timer); status.textContent = e.message; }
    }
  }

  function open(t) {
    name.textContent = t.name;
    if (!dialog.open) dialog.showModal();
    sample(t);
  }

  // one block per tensor (a group of small tensors shares one, its colors in proportion)
  function block(ts, label, width, layer) {
    const b = node("button", "tensor", label);
    b.style.width = `${width}%`;
    b.title = ts.map((t) => `${t.name} · ${t.type.toUpperCase()} · ${fmtBytes(t.bytes)}`).join("\n");
    b.setAttribute("aria-label", b.title);
    b.onclick = () => open(ts[0]);
    let at = 0;
    const total = sum(ts) || 1;
    const stops = ts.map((t) => { const start = at; at += t.bytes / total * 100; return `${color(t.type)} ${start}% ${at}%`; });
    b.style.background = `linear-gradient(90deg, ${stops.join(",")})`;
    if (layer !== undefined) {
      const shade = node("span", "tensor-residency");
      b.prepend(shade);
      bankNodes.push({ shade, b, layer, title: b.title });
    }
    return b;
  }

  // a row that is not a layer: its tensors in order, widths on the given scale
  function flowRow(label, ts, max, cls) {
    const row = node("div", `model-row ${cls || ""}`), track = node("div", "model-track");
    for (const t of ts) track.append(block([t], pretty(t.name), t.bytes / max * 100));
    row.append(node("span", "model-layer", label), track, node("span", "model-bytes", fmtBytes(sum(ts))));
    return row;
  }

  function build() {
    rows.replaceChildren();
    legend.replaceChildren();
    bankNodes = [];
    const tensors = st.hello?.tensors || [];
    if (!tensors.length || !st.sys?.backend) { summary.textContent = "No model loaded"; return; }

    const ts = tensors.map(([name, type, bytes, shape]) => ({ name, type, bytes, shape }));
    const bounds = st.hello.bounds || [];
    const layers = new Map(), globals = [], draft = [], ple = [];
    for (const t of ts) {
      const m = t.name.match(/^blk\.(\d+)\./), layer = m && +m[1];
      if (t.name.startsWith("mtp.") || (m && layer >= bounds.at(-1))) draft.push(t);
      else if (m && /^ple_/.test(short(t.name))) ple.push(t);
      else if (m) {
        if (!layers.has(layer)) layers.set(layer, []);
        layers.get(layer).push(t);
      } else globals.push(t);
    }

    const kinds = new Map();
    for (const t of ts) kinds.set(kind(t.type), t.type);
    for (const [label, type] of [...kinds].sort(([, a], [, b]) => bits(a) - bits(b))) {
      const item = node("span"), dot = node("i");
      dot.style.background = color(type);
      item.append(dot, label);
      legend.append(item);
    }

    // per layer and column: its tensors; per column: its widest cell
    const records = [...layers].sort(([a], [b]) => a - b).map(([layer, lts]) => {
      const cells = new Map();
      for (const t of lts) {
        const c = columnOf(t);
        if (!cells.has(c)) cells.set(c, []);
        cells.get(c).push(t);
      }
      for (const cell of cells.values()) cell.sort((a, b) => qkvOrder(a) - qkvOrder(b) || a.name.localeCompare(b.name));
      return { layer, ts: lts, cells, attention: lts.some((t) => /attn_q\./.test(t.name)) };
    });
    const columns = COLUMNS.map(([c]) => c).filter((c) => records.some((r) => r.cells.has(c)));
    const widest = new Map(columns.map((c) => [c, Math.max(...records.map((r) => sum(r.cells.get(c) || [])))]));
    const separate = scale.value === "banks";
    const mainCols = columns.filter((c) => !separate || !isBank(c)), bankCols = separate ? columns.filter(isBank) : [];
    const template = (cs) => cs.map((c) => `minmax(6px, ${widest.get(c)}fr)`).join(" ");
    const layerMax = sum([...widest].filter(([c]) => !isBank(c)).map(([, w]) => ({ bytes: w }))) || 1;

    summary.textContent = `${layers.size} layers · ${fmtBytes(sum(ts))}`;
    note.textContent = (separate ? "Widths ∝ stored bytes, with separate matrix and expert-bank scales." : "Widths ∝ stored bytes on one scale.") +
      " Expert brightness: GPU / DRAM / disk. Dashed lines: the layer split between GPUs. Click a block to inspect; zoom for small matrices.";
    rows.style.width = `${+zoom.value * 100}%`;

    // the column headings
    const head = node("div", "model-row model-head"), hmain = node("div", "model-grid"), hbank = node("div", "model-grid model-bank");
    hmain.style.gridTemplateColumns = template(mainCols);
    hbank.style.gridTemplateColumns = template(bankCols);
    for (const c of mainCols) hmain.append(node("span", "", c));
    for (const c of bankCols) hbank.append(node("span", "", c));
    hbank.hidden = !bankCols.length;
    head.append(node("span", "model-layer"), hmain, hbank, node("span", "model-bytes"));

    // the rows before the layers: the embedding and the n-gram table on their own scales, PLE on the layers' scale
    for (const t of globals.filter((t) => /token_embd/.test(t.name)))
      rows.append(flowRow(/per_layer/.test(t.name) ? "N-gram" : "Embed", [t], t.bytes, "model-global"));
    if (ple.length) rows.append(flowRow("PLE", ple, layerMax, "model-ple"));
    rows.append(head);

    for (const r of records) {
      const row = node("div", `model-row ${r.attention ? "model-attn" : "model-gdn"}`);
      if (bounds.includes(r.layer) && r.layer > 0) {
        row.classList.add("model-split");
        row.dataset.gpu = `GPU${gpuOf(st.hello, bounds.indexOf(r.layer))}`;
      }
      const main = node("div", "model-grid"), bank = node("div", "model-grid model-bank");
      main.style.gridTemplateColumns = template(mainCols);
      bank.style.gridTemplateColumns = template(bankCols);
      bank.hidden = !bankCols.length;
      for (const [grid, cs] of [[main, mainCols], [bank, bankCols]]) {
        for (const c of cs) {
          const cell = node("div", "model-cell"), cts = r.cells.get(c) || [];
          const small = c.includes("small") || c.includes("norm");
          if (small && cts.length) cell.append(block(cts, c, sum(cts) / widest.get(c) * 100));
          else for (const t of cts) cell.append(block([t], pretty(t.name), t.bytes / widest.get(c) * 100, isBank(c) ? r.layer : undefined));
          grid.append(cell);
        }
      }
      const label = `${String(r.layer).padStart(2, "0")} ${r.attention ? "Attn" : "GDN"}`;
      row.append(node("span", "model-layer", label), main, bank, node("span", "model-bytes", fmtBytes(sum(r.ts))));
      rows.append(row);
    }

    // the rows after the layers, each on its own scale
    const tail = globals.filter((t) => !/token_embd/.test(t.name));
    if (tail.length) rows.append(flowRow("Head", tail, sum(tail), "model-global"));
    if (draft.length) rows.append(flowRow("MTP", draft, sum(draft), "model-global"));
  }

  // the quantiles as a step plot at device resolution: every plateau and jump stays visible. The y range is centered on
  // the median (and includes 0), so a one-sided outlier does not push the bulk to an edge
  function draw(data) {
    const dpr = window.devicePixelRatio || 1, w = plot.clientWidth || 900, h = plot.clientHeight || 300;
    plot.width = Math.round(w * dpr);
    plot.height = Math.round(h * dpr);
    const ctx = plot.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.imageSmoothingEnabled = false;

    const left = 72, right = w - 16, top = 14, bottom = h - 28;
    const mid = data.values[data.values.length >> 1], half = Math.max(data.max - mid, mid - data.min);
    const lo0 = Math.min(0, mid - half), hi0 = Math.max(0, mid + half);
    const { step, out } = ticks(lo0, hi0 > lo0 ? hi0 : lo0 + 1);
    const lo = Math.min(lo0, out[0]), hi = Math.max(hi0, out.at(-1));
    const y = (v) => Math.round(bottom - (v - lo) / (hi - lo || 1) * (bottom - top)) + 0.5;
    const digits = Math.max(0, -Math.floor(Math.log10(step)));

    ctx.fillStyle = "#08101f";
    ctx.fillRect(0, 0, w, h);
    ctx.font = "12px Verdana";
    ctx.lineWidth = 1;
    ctx.fillStyle = "#a9b6d3";
    ctx.textAlign = "right";
    for (const v of out) {
      ctx.strokeStyle = v === 0 ? "#a9b6d3" : "#ffffff14";
      ctx.beginPath();
      ctx.moveTo(left, y(v));
      ctx.lineTo(right, y(v));
      ctx.stroke();
      ctx.fillText(digits > 6 ? v.toExponential(1) : v.toFixed(digits), left - 8, y(v) + 4);
    }
    ctx.textAlign = "center";
    for (let p = 0; p <= 100; p += 10) {
      const x = Math.round(left + p / 100 * (right - left)) + 0.5;
      ctx.strokeStyle = p === 50 ? "#a9b6d3" : "#ffffff14";
      ctx.beginPath();
      ctx.moveTo(x, top);
      ctx.lineTo(x, bottom);
      ctx.stroke();
      ctx.fillText(`${p}%`, x, h - 8);
    }

    ctx.strokeStyle = color(chosen.type);
    ctx.beginPath();
    const n = data.values.length, x = (i) => Math.round(left + i / n * (right - left)) + 0.5;
    data.values.forEach((v, i) => {
      if (i) ctx.lineTo(x(i), y(v));
      else ctx.moveTo(x(0), y(v));
      ctx.lineTo(x(i + 1), y(v));
    });
    ctx.stroke();
  }

  scale.onchange = zoom.onchange = build;
  return {
    reset() {
      source = null;
      dialog.close();
      rows.replaceChildren();
    },

    render() {
      if (source !== st.hello || (!st.sys?.backend && rows.childElementCount)) {
        source = st.hello;
        build();
      }
      for (const { shade, b, layer, title } of bankNodes) {
        const residency = st.stats?.caches?.residency?.[layer];
        if (!residency) {
          shade.style.background = "#0006";
          b.title = title + "\nResidency pending";
          continue;
        }
        const [gpu, ram] = residency, g = gpu / 512 * 100, hh = (gpu + ram) / 512 * 100;
        shade.style.background = `linear-gradient(90deg, #ffffff38 0% ${g}%, #0002 ${g}% ${hh}%, #000b ${hh}% 100%)`;
        b.title = `${title}\n${gpu} GPU · ${ram} DRAM · ${512 - gpu - ram} disk`;
      }
    },

    sampled(data) {
      if (!chosen || data.name !== chosen.name || !dialog.open) return;
      clearTimeout(timer);
      if (data.error) { status.textContent = data.error; return; }
      const fmt = (n) => Number(n).toPrecision(4);
      if (data.png) Object.assign(data, pngStats(Uint8Array.from(atob(data.png), (c) => c.charCodeAt(0))));
      status.hidden = true;
      stats.replaceChildren(...[["Min", data.min], ["Max", data.max], ["Mean", data.mean], ["Std. deviation", data.std],
        ["RMS", data.rms], ["Zero %", 100 * data.zeros / data.count]].map(([k, v]) => node("span", "", `${k}: ${fmt(v)}`)));
      if (data.png) {   // drawn at export (tool/histograms.py)
        image.src = `data:image/png;base64,${data.png}`;
        image.hidden = false;
        return;
      }
      plot.hidden = false;
      lastData = data;
      draw(data);
    },
  };
}
