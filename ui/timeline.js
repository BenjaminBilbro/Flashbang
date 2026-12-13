// Timeline: rows per execution lane over `win` ms, with a retained, pannable history while paused. A group's name
// labels its first row; clicking it collapses the group to thin bars without text (CPU and IO start collapsed).
// Snapped, the left edge follows one wave: the latest start of a step on the lowest running wave that still has a
// whole window before now, so the steps after it fill the view. The experts' rows hold marks, not spans: a batch of
// misses reaching the CPU (its expert count) and a promotion plan's slot-map patch (its swaps); overlapping marks merge.
// The KV rows hold the snapshot store's copies (save, restore, park, unpark: a slot's state and the pages not stored
// before or still in VRAM) and its file writes and reads.
import { st, css, nowT, fmtDur, fmtBytes, showTip, waveName } from "./state.js";

const ROW_H = 18, COPY_H = 11, THIN_H = 3, GROUP_GAP = 8, LABEL_W = 112, BUSY_W = 42, AXIS_H = 22, X0 = LABEL_W + BUSY_W;
const collapsed = new Set(["CPU", "IO"]);
const MARKS = { misses: { bg: "#d03b3b", always: true }, promotions: { bg: "#2f6fdf", always: false } };   // always: a count on every mark
const groupName = (g) => ({ steps: "waves", host: "" })[g] ?? g;
const short = (r) => {
  const s = (r.name.startsWith(r.group) ? r.name.slice(r.group.length).trim() : r.name).replace(/^w(\d)/, "$1");
  if (r.group === "steps") return waveName(+s.replace(/^wave /, ""));
  return { h2d: "up", d2h: "down" }[s] ?? s;
};
const card = (group) => st.hello?.memory?.devices?.find((d) => `GPU${d.gpu}` === group)?.name.match(/(RTX )?(PRO )?\S*\d\S*( Ti)?( SUPER)?/)?.[0];   // RTX 4090
const bluer = (hex) => {   // the "down" lane's copies: a step toward blue
  const n = parseInt(hex.slice(1), 16), m = (s, b) => Math.round(((n >> s) & 255) * 0.62 + b * 0.38);
  return `rgb(${m(16, 64)}, ${m(8, 120)}, ${m(0, 255)})`;
};

// first event that may overlap [t, ...): events are appended in end-time order per row, so binary search on t1
export function firstFrom(ev, t) {
  let lo = 0, hi = ev.length;
  while (lo < hi) {
    const m = (lo + hi) >> 1;
    if (ev[m].t1 < t) lo = m + 1; else hi = m;
  }
  return lo;
}

export function timeline(cv, tip, onLayout) {
  const ctx = cv.getContext("2d");
  let height = 200;
  let frozen = null, drag = null, groups = [];
  const rows = () => frozen ? frozen.rows : st.rows;
  const end = () => nowT();
  let snap = localStorage.getItem("fb.snap") === "1";

  function view() {
    const tEnd = end();
    const r = snap && rows().find((r) => r.group === "steps" && (r.open || r.ev.at(-1)?.t1 > tEnd - st.win));
    if (r) {
      if (r.open && r.open.t0 + st.win <= tEnd) return [r.open.t0, r.open.t0 + st.win];
      for (let i = r.ev.length - 1; i >= 0; i--)
        if (r.ev[i].t0 + st.win <= tEnd) return [r.ev[i].t0, r.ev[i].t0 + st.win];
    }
    return [tEnd - st.win, tEnd];
  }

  function pause(p) {
    if (drag) cv.releasePointerCapture(drag.id);
    drag = null;
    tip.style.display = "none";
    if (p) {
      st.tPause = end();
      frozen = { rows: st.rows.map((r) => ({ ...r, ev: r.ev.slice() })), steps: new Map(st.steps),
        start: st.tPause - st.win, end: st.tPause };
      for (const r of frozen.rows) {
        for (const e of r.ev) frozen.start = Math.min(frozen.start, e.t0);
        if (r.open) frozen.start = Math.min(frozen.start, r.open.t0);
      }
    } else frozen = null;
    st.paused = p;
    cv.style.cursor = p ? "grab" : "";
    cv.style.touchAction = p ? "none" : "";
    layout();   // a group toggled while paused
    draw();
  }

  function pan(t) {
    st.tPause = Math.max(Math.min(frozen.end, frozen.start + st.win), Math.min(frozen.end, t));
  }

  function layout() {
    let y = AXIS_H, g = null;
    groups = [];
    for (const r of rows()) {
      r.first = r.group !== g;
      if (r.first) {
        if (g !== null) y = Math.max(y, groups.at(-1).y0 + ROW_H) + GROUP_GAP;   // a collapsed group keeps room for its name
        groups.push({ name: r.group, y0: y, n: 0 });
      }
      g = r.group;
      r.thin = collapsed.has(g);
      r.copy = /(h2d|d2h)$/.test(r.name) || g === "KV";   // a GPU's up / down lanes and the KV rows: thinner
      r.mark = r.group === "experts" ? MARKS[short(r)] : null;
      r.h = r.thin ? THIN_H : r.copy ? COPY_H : ROW_H;
      r.y = y;
      y += r.h;
      groups.at(-1).n++;
      groups.at(-1).y1 = y;
    }
    if (groups.length) y = Math.max(y, groups.at(-1).y0 + ROW_H);
    height = y + 6;
    resize();
  }

  function resize() {
    const dpr = window.devicePixelRatio || 1, w = cv.parentElement.clientWidth;
    if (cv.width !== Math.round(w * dpr)) cv.width = Math.round(w * dpr);
    if (cv.height !== Math.round(height * dpr)) cv.height = Math.round(height * dpr);
    cv.style.height = height + "px";
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  // the KV rows' spans: a copy of a slot's first `step` tokens (wave 1: a park) or a file
  const kvWhat = (e, k) => e.step ? (k === "kv store" ? (e.wave ? "park" : "save") : e.wave ? "unpark" : "restore") : k === "kv store" ? "write" : "read";
  const label = (e) => {
    const k = st.kinds[e.kind];
    if (k === "step") return `step ${e.step}`;
    if (k === "kv store" || k === "kv load") return kvWhat(e, k) + (e.step ? ` ${e.step}` : "");
    const name = k === "copy" && e.what ? st.copies[e.what] || k : k;   // a copy by what it moves
    if (k === "layer" && e.aux > e.layer + 1) return `layers ${e.layer}-${e.aux - 1}`;   // Inkling's stage in one job
    return e.layer >= 0 ? `${name} ${e.layer}` : name;
  };

  function draw() {
    const W = cv.clientWidth, H = height, plotW = W - X0 - 8;
    const [t0, tEnd] = view(), px = plotW / st.win, snapped = tEnd < end();
    ctx.fillStyle = css("--surface-1");
    ctx.fillRect(0, 0, W, H);
    const step = [0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500].find((s) => st.win / s <= Math.min(10, plotW / 60)) || 1000;
    ctx.font = `11px ${css("--font")}`;
    ctx.textBaseline = "middle";
    for (let k = 0; k * step <= st.win + 1e-9; k++) {
      const x = snapped ? X0 + k * step * px : X0 + plotW - k * step * px;
      ctx.fillStyle = css("--grid");
      ctx.fillRect(Math.round(x), AXIS_H - 4, 1, H - AXIS_H);
      ctx.fillStyle = css("--text-muted");
      ctx.textAlign = "center";
      if (snapped) {
        if (x < W - 30) ctx.fillText(k ? `+${+(k * step).toFixed(1)} ms` : "0 ms", Math.max(x, X0 + 16), 10);
        continue;
      }
      if (k && x > W - 70) continue;   // keeps clear of the "now" label
      ctx.fillText(k ? `−${+(k * step).toFixed(1)} ms` : (st.paused ? "paused" : "now"), Math.min(x, W - 28), 10);
    }
    ctx.fillStyle = css("--grid");
    for (const g of groups.slice(1)) ctx.fillRect(0, g.y0 - GROUP_GAP / 2, W, 1);   // rules between sections
    const ink = css("--text-primary");
    for (const r of rows()) {
      ctx.textAlign = "left";
      const gn = groupName(r.group), many = groups.find((x) => x.name === r.group)?.n > 1;
      if (r.first) {
        ctx.fillStyle = css("--text-secondary");
        ctx.fillText(many ? `${r.thin ? "▸" : "▾"} ${gn}` : gn || short(r), 8, r.y + ROW_H / 2);
      }
      if (!r.thin && (many || gn)) {
        ctx.fillStyle = css("--text-muted");
        ctx.textAlign = "right";
        if (r.copy) ctx.font = `10px ${css("--font")}`;
        ctx.fillText(short(r), LABEL_W - 8, r.y + r.h / 2);
        if (r.name.endsWith("h2d")) {   // the card under its GPU's number
          ctx.textAlign = "left";
          ctx.fillText(card(r.group) || "", 20, r.y + r.h / 2, LABEL_W - 48);
        }
        ctx.font = `11px ${css("--font")}`;
        ctx.textAlign = "left";
      }
      if (r.mark) {
        marks(r, t0, tEnd, px, plotW);
        continue;
      }
      const by = r.y + (r.thin ? 0.5 : r.copy ? 1 : 2), bh = r.h - (r.thin ? 1 : r.copy ? 2 : 4), down = r.name.endsWith("d2h");
      let busy = 0;
      if (r.open && r.open.t0 < tEnd) {
        const x0 = X0 + Math.max(0, (r.open.t0 - t0) * px), w = X0 + plotW - x0;
        busy += tEnd - Math.max(t0, r.open.t0);
        ctx.globalAlpha = 0.45;
        ctx.fillStyle = st.style[r.open.kind].color;
        ctx.beginPath();
        ctx.roundRect(x0, by, w, bh, 2);
        ctx.fill();
        ctx.globalAlpha = 1;
        if (w > 60 && !r.thin) {
          ctx.fillStyle = st.style[r.open.kind].ink;
          ctx.fillText(`${label(r.open)} · running`, x0 + 4, r.y + ROW_H / 2);
        }
      }
      let paintedKind = -1;
      for (let i = firstFrom(r.ev, t0); i < r.ev.length; i++) {
        const e = r.ev[i];
        if (e.t0 > tEnd) continue;
        busy += Math.min(e.t1, tEnd) - Math.max(e.t0, t0);
        const x0 = X0 + Math.max(0, (e.t0 - t0) * px), x1 = X0 + Math.min(plotW, (e.t1 - t0) * px);
        const w = x1 - x0 - 1;   // 1px surface gap between neighbours
        const s = st.style[e.kind];
        if (paintedKind !== e.kind) {
          if (paintedKind >= 0) ctx.fill();
          ctx.beginPath();
          ctx.fillStyle = down ? bluer(s.color) : s.color;
          paintedKind = e.kind;
        }
        if (w >= 4) {
          ctx.roundRect(x0, by, w, bh, r.thin ? 1 : 2);
        } else ctx.rect(x0, by, Math.max(1, w), bh);
        if (w > 36 && !r.thin) {
          ctx.fill();
          paintedKind = -1;
          ctx.save();
          ctx.beginPath();
          ctx.rect(x0, r.y, w, r.h);
          ctx.clip();
          ctx.fillStyle = s.ink;
          if (r.copy) ctx.font = `9px ${css("--font")}`;
          ctx.fillText(label(e), x0 + 4, r.y + r.h / 2 + (r.copy ? 0.5 : 0));
          ctx.restore();
        }
      }
      if (paintedKind >= 0) ctx.fill();
      r.busy = Math.min(1, busy / st.win);
      if (r.busy > 0.005 && !r.thin) {   // the busy share fades out toward 0%
        ctx.globalAlpha = Math.min(1, Math.sqrt(r.busy));
        ctx.fillStyle = ink;
        ctx.textAlign = "right";
        if (r.copy) ctx.font = `10px ${css("--font")}`;
        ctx.fillText(`${Math.round(r.busy * 100)}%`, X0 - 8, r.y + r.h / 2);
        ctx.font = `11px ${css("--font")}`;
        ctx.globalAlpha = 1;
      }
    }
  }

  // an experts row: a box per mark centered on its time, merged with the ones it would overlap (their counts add up)
  function marks(r, t0, tEnd, px, plotW) {
    const boxes = r.boxes = [], ink = "#ffffff";
    ctx.font = `bold 10px ${css("--font")}`;
    const width = (n, k) => (r.thin ? 6 : r.mark.always || n > 1 || k > 1 ? Math.max(14, ctx.measureText(String(n)).width + 8) : 10);
    let b = null;
    for (let i = firstFrom(r.ev, t0); i < r.ev.length; i++) {
      const e = r.ev[i];
      if (e.t0 > tEnd) break;
      const x = X0 + (e.t0 - t0) * px, n = e.aux || 1;
      if (b && x - width(n, 1) / 2 < b.x0 + b.w + 1) {
        b.n += n;
        b.k++;
        b.e1 = e;
        b.w = Math.max(b.w, width(b.n, b.k), x + width(n, 1) / 2 - b.x0);
        continue;
      }
      const w = width(n, 1);
      boxes.push(b = { x0: x - w / 2, w, n, k: 1, e0: e, e1: e });
    }
    ctx.save();
    ctx.beginPath();
    ctx.rect(X0, r.y, plotW, r.h);
    ctx.clip();
    ctx.textAlign = "center";
    for (const b of boxes) {
      ctx.fillStyle = r.mark.bg;
      ctx.beginPath();
      ctx.roundRect(b.x0, r.y + (r.thin ? 0.5 : 2), b.w, r.h - (r.thin ? 1 : 4), r.thin ? 1 : 3);
      ctx.fill();
      if (!r.thin && (r.mark.always || b.n > 1)) {
        ctx.fillStyle = ink;
        ctx.fillText(String(b.n), b.x0 + b.w / 2, r.y + r.h / 2 + 0.5);
      }
    }
    ctx.restore();
    ctx.font = `11px ${css("--font")}`;
    ctx.textAlign = "left";
  }

  const groupAt = (x, y) => x < X0 ? groups.find((g) => g.n > 1 && y >= g.y0 && y < Math.max(g.y1, g.y0 + ROW_H)) : null;
  cv.addEventListener("pointerdown", (m) => {
    const rect = cv.getBoundingClientRect(), g = m.button === 0 && groupAt(m.clientX - rect.left, m.clientY - rect.top);
    if (g) {
      if (!collapsed.delete(g.name)) collapsed.add(g.name);
      layout();
      draw();
      onLayout?.();
      return;
    }
    if (!frozen || m.button !== 0 || m.clientX - cv.getBoundingClientRect().left < X0) return;
    m.preventDefault();
    drag = { id: m.pointerId, x: m.clientX, t: st.tPause };
    cv.setPointerCapture(m.pointerId);
    cv.style.cursor = "grabbing";
    tip.style.display = "none";
  });
  const endDrag = () => {
    drag = null;
    cv.style.cursor = st.paused ? "grab" : "";
  };
  cv.addEventListener("pointerup", (m) => {
    if (cv.hasPointerCapture(m.pointerId)) cv.releasePointerCapture(m.pointerId);
    endDrag();
  });
  cv.addEventListener("pointercancel", endDrag);
  cv.addEventListener("lostpointercapture", endDrag);
  cv.addEventListener("pointermove", (m) => {
    if (drag) {
      pan(drag.t - (m.clientX - drag.x) * st.win / (cv.clientWidth - X0 - 8));
      draw();
      return;
    }
    const rect = cv.getBoundingClientRect(), x = m.clientX - rect.left, y = m.clientY - rect.top;
    if (!st.paused) cv.style.cursor = groupAt(x, y) ? "pointer" : "";
    const r = rows().find((r) => y >= r.y && y < r.y + r.h);
    const plotW = cv.clientWidth - X0 - 8, [t0] = view(), px = plotW / st.win;
    if (r && r.mark) {
      const b = x > X0 && (r.boxes || []).find((b) => x >= b.x0 - 2 && x <= b.x0 + b.w + 2);
      if (!b) {
        tip.style.display = "none";
        return;
      }
      const miss = r.mark.always, one = b.k === 1 ? b.e0 : null;
      const lines = [one ? (miss ? `layer ${one.layer} · wave ${waveName(one.wave)} · step ${one.step}` : `switched in on a GPU by plan ${one.step}`)
        : `${b.k} ${miss ? "batches" : "slot-map patches"} over ${fmtDur(b.e1.t0 - b.e0.t0)}`];
      showTip(tip, x, y, miss ? `${b.n} expert${b.n > 1 ? "s" : ""} to the CPU` : `${b.n} expert${b.n > 1 ? "s" : ""} promoted`, lines, cv.parentElement);
      return;
    }
    let hit = null;
    if (r && x > X0) {
      const t = t0 + (x - X0) / px, slack = 4 / px;   // hit area 4px wider than the mark on each side
      for (let i = firstFrom(r.ev, t - slack); i < r.ev.length && r.ev[i].t0 <= t + slack; i++)
        hit = r.ev[i];
    }
    if (!hit) {
      tip.style.display = "none";
      return;
    }
    const k = st.kinds[hit.kind], dur = hit.t1 - hit.t0;
    if (r.group === "KV") {   // aux in KiB
      const b = hit.aux * 1024, what = kvWhat(hit, k);
      const lines = [hit.step ? `${what} of ${hit.step} tokens: the slot's state and ${hit.layer} page${hit.layer === 1 ? "" : "s"}`
        : `a snapshot or page file ${what === "write" ? "written" : "read"}`, `${fmtBytes(b)} · ${(b / (dur * 1e6)).toFixed(1)} GB/s`];
      showTip(tip, x, y, fmtDur(dur), lines, cv.parentElement);
      return;
    }
    const image = ["image text", "denoise", "image decode"].includes(k);
    const lines = [`${label(hit)} · ${r.name}`, image ? `step ${hit.step}` : `wave ${waveName(hit.wave)} · step ${hit.step}`];
    if (r.group.startsWith("GPU") && hit.aux && k !== "layer") lines.push(`${fmtBytes(hit.aux)} · ${(hit.aux / (dur * 1e6)).toFixed(1)} GB/s`);
    if (r.group === "CPU") lines.push(`work item ${hit.aux}`);
    const si = (frozen ? frozen.steps : st.steps).get(hit.step);
    if (si) lines.push(`step of ${si.T} tokens: ${si.T - si.pre} decode, ${si.pre} prompt · ${si.seg.length} sequences`);
    showTip(tip, x, y, fmtDur(dur), lines, cv.parentElement);
  });
  cv.addEventListener("pointerleave", () => (tip.style.display = "none"));
  cv.addEventListener("wheel", (w) => {
    w.preventDefault();

    const x = w.clientX - cv.getBoundingClientRect().left;
    const anchor = Math.max(0, Math.min(1, (x - X0) / (cv.clientWidth - X0 - 8))), old = st.win;
    st.win = Math.min(2000, Math.max(2, old * (w.deltaY > 0 ? 1.25 : 0.8)));
    if (st.paused) pan(st.tPause + (st.win - old) * (1 - anchor));   // live, the right edge stays at now
    document.querySelectorAll("[data-win]").forEach((b) => b.classList.remove("on"));
    draw();
  }, { passive: false });
  const setSnap = (on) => {
    snap = on;
    localStorage.setItem("fb.snap", on ? "1" : "0");
    draw();
  };
  return { layout, resize, draw, pause, setSnap, snapped: () => snap };
}
