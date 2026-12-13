// Compute load strip: the share of all compute (each GPU's compute stream counts 1, the CPU worker pool counts 1) in
// 0.5 s bins over the chosen span (30 s by default; long spans merge bins into wider bars), by job family, stacked from
// the bottom; the CPU part of a family is its darker step. The pinned category (prefill by default) hangs from the top.
// Idle is the empty space between. Right-click: the pinned category and the span.
import { st, css, FAMILIES, darker, showTip, nowT, menu } from "./state.js";

const BIN = 500, AX_W = 40, AX_H = 18, TOP = 4;
const SPANS = [[15, 5], [30, 10], [60, 15], [120, 30], [300, 60]];   // seconds shown, and between axis labels
const KEEP = 300000 / BIN + 8;   // bins kept: the longest span
const STACK = ["glue", "gdn", "experts", "qsa", "edge", "head", "mtp", "image"];   // bottom to top
const fams = STACK.map((id) => FAMILIES.find((f) => f.id === id));
export const LENSES = [{ id: "prefill", name: "prefill" }, { id: "decode", name: "decode" },
  ...FAMILIES.filter((f) => STACK.includes(f.id)).map((f) => ({ id: f.id, get name() { return f.name; } }))];   // the timeline's order
const bins = new Map();   // bin -> Float64Array(STACK.length * 4): [family * 4 + cpu * 2 + prefill] busy ms (CPU scaled to the pool)
let newest = -Infinity;
export function resetLoad() { bins.clear(); newest = -Infinity; }
export function pruneLoad(t) {
  newest = Math.max(newest, Math.floor(t / BIN));
  for (const b of bins.keys()) if (b < newest - KEEP) bins.delete(b);
}
let lens = localStorage.getItem("fb.lens") || "prefill";
let span = +localStorage.getItem("fb.span") || 30;
if (!SPANS.some(([s]) => s === span)) span = 30;
const fmtSpan = (s) => (s >= 60 && s % 60 === 0 ? `${s / 60} min` : `${s} s`);
const ncpu = () => st.rows.filter((r) => r.cpu).length, ngpu = () => st.rows.filter((r) => r.gpu).length;

export function accumulate(e, row) {
  if (!row.gpu && !row.cpu) return;
  const fi = STACK.indexOf(FAMILIES[st.famOf[e.kind]].id);
  if (fi < 0) return;
  const end = Math.floor(e.t1 / BIN);
  if (end > newest) pruneLoad(e.t1);
  const si = st.steps.get(e.step), pf = si && si.T ? si.pre / si.T : 0, w = row.cpu ? 1 / Math.max(1, ncpu()) : 1;
  for (let b = Math.max(newest - KEEP, Math.floor(e.t0 / BIN)); b * BIN < e.t1; b++) {
    const ov = Math.min(e.t1, (b + 1) * BIN) - Math.max(e.t0, b * BIN);
    if (ov <= 0) continue;
    let a = bins.get(b);
    if (!a) bins.set(b, (a = new Float64Array(STACK.length * 4)));
    const o = fi * 4 + (row.cpu ? 2 : 0);
    a[o] += ov * w * (1 - pf);
    a[o + 1] += ov * w * pf;
  }
}

export function strip(cv, tip, legend, sub) {
  const ctx = cv.getContext("2d");
  let height = 150;
  let frozen = null;
  const history = () => frozen || bins;
  function pause(p) {
    frozen = p ? new Map([...bins].map(([b, a]) => [b, a.slice()])) : null;
    tip.style.display = "none";
    draw();
  }
  cv.addEventListener("contextmenu", (m) => {
    m.preventDefault();
    tip.style.display = "none";
    menu(m.clientX, m.clientY, [
      { title: "Pinned on top", items: LENSES.map((l) => ({ label: l.name, on: l.id === lens, act: () => {
        lens = l.id;
        localStorage.setItem("fb.lens", lens);
        makeLegend();
        draw();
      } })) },
      { title: "Time span", items: SPANS.map(([s]) => ({ label: `last ${fmtSpan(s)}`, on: s === span, act: () => {
        span = s;
        localStorage.setItem("fb.span", String(s));
        sub.textContent = `last ${fmtSpan(span)} · right-click for options`;
        draw();
      } })) },
    ]);
  });
  sub.textContent = `last ${fmtSpan(span)} · right-click for options`;
  const lensColor = () => (lens === "prefill" || lens === "decode" ? css("--k-lens") : css(fams.find((f) => f.id === lens).color));

  function makeLegend() {   // again after a hello (app.js): images only with an image model
    const sw = (color, text) => {
      const s = document.createElement("span"), i = document.createElement("i");
      i.style.background = color;
      s.append(i, text);
      return s;
    };

    const items = FAMILIES.filter((f) => STACK.includes(f.id) && f.id !== lens && (f.id !== "image" || st.hello?.image)).map((f) => sw(`var(${f.color})`, f.name));   // the timeline's order
    items.push(sw(lensColor(), lens === "decode" ? "prefill (bottom)" : `pinned: ${LENSES.find((l) => l.id === lens).name}`));
    legend.replaceChildren(...items);
  }
  makeLegend();

  function resize(h) {
    height = Math.max(74, Math.round(h));
    const dpr = window.devicePixelRatio || 1, w = cv.parentElement.clientWidth;
    if (cv.width !== Math.round(w * dpr)) cv.width = Math.round(w * dpr);
    if (cv.height !== Math.round(height * dpr)) cv.height = Math.round(height * dpr);
    cv.style.height = height + "px";
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  // Phase views split prefill from the colored decode families; decode swaps their sides.
  const pinned = (fi, pre) => (lens === "prefill" || lens === "decode" ? pre === 1 : STACK[fi] === lens);

  function parts(a) {
    const stack = fams.map(() => [0, 0]), pin = [0, 0];   // [gpu, cpu] each
    for (let fi = 0; fi < STACK.length; fi++)
      for (let cpu = 0; cpu < 2; cpu++)
        for (let pre = 0; pre < 2; pre++) {
          const v = a[fi * 4 + cpu * 2 + pre];
          if (pinned(fi, pre)) pin[cpu] += v; else stack[fi][cpu] += v;
        }
    return { stack, pin };
  }

  // k bins a bar, so a bar stays at least 4 px wide; the last bar ends with the last whole bin
  const geom = () => {
    const W = cv.clientWidth, plotW = W - AX_W - 8, plotH = height - AX_H - TOP, nb = span * 1000 / BIN;
    const k = Math.max(1, Math.ceil(nb / Math.max(1, Math.floor(plotW / 4)))), nbar = Math.ceil(nb / k), slot = plotW / nbar;
    const bEnd = Math.floor(nowT() / BIN / k) * k - 1;
    return { W, plotW, plotH, slot, k, nbar, bEnd, bStart: bEnd - nbar * k + 1, cap: (ngpu() + (ncpu() ? 1 : 0)) * BIN * k };
  };

  // the bins of bar i summed
  function bar(i, g) {
    let a = null;
    for (let b = g.bStart + i * g.k; b < g.bStart + (i + 1) * g.k; b++) {
      const x = history().get(b);
      if (!x) continue;
      if (!a) a = new Float64Array(x.length);
      for (let j = 0; j < x.length; j++) a[j] += x[j];
    }
    return a;
  }

  function draw() {
    const g = geom(), { W, plotW, plotH, slot, bEnd, cap } = g;
    ctx.fillStyle = css("--surface-1");
    ctx.fillRect(0, 0, W, height);
    ctx.font = `11px ${css("--font")}`;
    ctx.textBaseline = "middle";
    for (const f of [0, 0.5, 1]) {   // hairline grid at 0, 50, 100%
      const y = Math.round(TOP + plotH * (1 - f)) + 0.5;
      ctx.fillStyle = f ? css("--grid") : css("--axis");
      ctx.fillRect(AX_W, y, W - AX_W - 8, 1);
      ctx.fillStyle = css("--text-muted");
      ctx.textAlign = "right";
      ctx.fillText(`${f * 100}%`, AX_W - 6, y);
    }
    ctx.textAlign = "center";
    const step = SPANS.find(([s]) => s === span)[1];
    for (let s = span; s >= 0; s -= step)
      ctx.fillText(s ? `−${fmtSpan(s)}` : "now", AX_W + plotW * (1 - s / span) - (s ? 0 : 12) + (s === span ? 14 : 0), height - AX_H / 2 + 2);
    if (!cap || !Number.isFinite(bEnd)) return;   // no clock yet (no events, no stats)
    const bw = Math.max(2, Math.min(24, slot - 2)), base = TOP + plotH, sc = plotH / cap;
    ctx.save();
    ctx.beginPath();
    ctx.rect(0, TOP, W, plotH);
    ctx.clip();
    for (let i = 0; i < g.nbar; i++) {
      const a = bar(i, g);
      if (!a) continue;
      const x = AX_W + i * slot + (slot - bw) / 2, { stack, pin } = parts(a);
      let y = lens === "decode" ? TOP : base;
      const segs = [];
      fams.forEach((f, fi) => {
        if (stack[fi][0] + stack[fi][1] <= 0) return;
        segs.push({ color: css(f.color), g: stack[fi][0] * sc, c: stack[fi][1] * sc });
      });
      segs.forEach((s, i) => {
        const top = i === segs.length - 1, h = s.g + s.c, gap = top || h < 3 ? 0 : 2;   // 2px surface gap between families
        const hg = Math.max(0, s.g - (s.c > 0 ? 0 : gap)), hc = Math.max(0, s.c - (s.c > 0 ? gap : 0));
        ctx.fillStyle = s.color;
        ctx.beginPath();
        ctx.roundRect(x, lens === "decode" ? y : y - hg, bw, hg, top && !hc ? 2 : 0);
        ctx.fill();
        if (hc > 0) {
          ctx.fillStyle = darker(s.color);
          ctx.beginPath();
          ctx.roundRect(x, lens === "decode" ? y + hg : y - hg - hc, bw, hc, top ? 2 : 0);
          ctx.fill();
        }
        y += lens === "decode" ? h : -h;
      });
      const pg = pin[0] * sc, pc = pin[1] * sc;
      if (pg + pc > 0.5) {
        const lc = lensColor();
        ctx.fillStyle = lc;
        ctx.beginPath();
        ctx.roundRect(x, lens === "decode" ? base - pg : TOP, bw, pg, pc > 0 ? 0 : 2);
        ctx.fill();
        if (pc > 0) {
          ctx.fillStyle = darker(lc);
          ctx.beginPath();
          ctx.roundRect(x, lens === "decode" ? base - pg - pc : TOP + pg, bw, pc, 2);
          ctx.fill();
        }
      }
    }
    ctx.restore();
  }

  cv.addEventListener("pointermove", (m) => {
    const rect = cv.getBoundingClientRect(), x = m.clientX - rect.left, y = m.clientY - rect.top;
    const g = geom(), i = Math.floor((x - AX_W) / g.slot), a = i >= 0 && i < g.nbar ? bar(i, g) : null, cap = g.cap;
    if (!a || x < AX_W || !cap) {
      tip.style.display = "none";
      return;
    }
    const { stack, pin } = parts(a), pct = (v) => `${Math.round((100 * v) / cap)}%`;
    const tot = stack.reduce((s, p) => s + p[0] + p[1], 0) + pin[0] + pin[1];

    const lines = [`${lens === "decode" ? "prefill (bottom)" : `pinned (${LENSES.find((l) => l.id === lens).name})`}: ${pct(pin[0] + pin[1])} (CPU ${pct(pin[1])})`];
    fams.forEach((f, fi) => { if (stack[fi][0] + stack[fi][1] > 0) lines.push(`${f.name}: GPU ${pct(stack[fi][0])} · CPU ${pct(stack[fi][1])}`); });
    lines.push(`−${((g.nbar - i) * g.k * BIN / 1000).toFixed(1)} s, a ${g.k * BIN / 1000} s bar`);
    showTip(tip, x, y, `${pct(tot)} busy`, lines, cv.parentElement);
  });
  cv.addEventListener("pointerleave", () => (tip.style.display = "none"));
  return { resize, draw, pause, legend: makeLegend };
}
