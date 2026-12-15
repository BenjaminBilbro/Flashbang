// Expert cache miss heatmap (dashboard): a row per layer, the first on top, and a column per step, one
// wave's pass through the layers, the newest at the right; so the map moves only while steps run. A cell is black when
// every expert the step used in that layer was in VRAM, else the color of a black body, hotter the more experts missed
// (log scale, the same for every model; gain, below 1, takes that many times the misses: under 1, toward black). Layers a
// step has not reached are empty, and so is a column for the steps that ran while the browser was away. clear() empties it.
import { st, css, showTip, waveName } from "./state.js";
import { gpuOf } from "./memory-plan.js";

const CELL_W = 2, CELL_H = 3;   // CSS pixels, the height at least
const AX_W = 22;                // the left margin, with the first and the last layer's numbers
const KEEP = 2048;              // steps kept
const HEAT = [[1, 176, 16, 0], [4, 236, 58, 0], [11, 255, 130, 0], [32, 255, 204, 40], [90, 255, 238, 190],
  [256, 232, 242, 255]];        // misses, rgb

export function heat(n) {
  if (!n) return [0, 0, 0];
  const i = HEAT.findIndex(([m]) => n <= m);
  if (i < 1) return HEAT.at(i).slice(1);   // 1 miss, or past the last
  const [a, ...lo] = HEAT[i - 1], [b, ...hi] = HEAT[i], f = Math.log(n / a) / Math.log(b / a);
  return lo.map((v, k) => Math.round(v + (hi[k] - v) * f));
}

// as ImageData's pixels, for misses times g
const lut = (g) => Uint32Array.from({ length: 1024 }, (_, n) => (n * g >= 1 ? heat(n * g) : heat(1).map((v) => Math.round(v * n * g)))
  .reduce((c, v, k) => c | (v << (8 * k)), 0xff000000));

export function heatmap(cv, tip) {
  const ctx = cv.getContext("2d"), cells = document.createElement("canvas"), cc = cells.getContext("2d");
  let cols = [];         // { id, w (wave), T, pre, seqs, n (misses per layer), to (layers passed) }; null: steps missed
  let byId = new Map();  // step id -> its column
  let frozen = null;     // the columns while paused
  let session = 0;       // the hello's clock: the same again when the browser comes back to the same engine
  let gap = false, dirty = true, mouse = null;
  let cw = CELL_W, ch = CELL_H, dpr = 1;   // a cell, device pixels
  let LUT = lut(1);
  const layers = () => st.hello?.bounds?.at(-1) || 0;
  const shown = () => frozen || cols;
  const room = () => Math.max(0, Math.floor((cv.width - AX_W * dpr) / cw));   // columns that fit

  function hello() {
    if (st.hello.now === session) gap = cols.length > 0;
    else {
      cols = [];
      byId.clear();
      gap = false;
    }
    session = st.hello.now;
    dirty = true;
  }

  function step(j) {
    if (gap) cols.push(null);
    gap = false;
    const c = { id: j.id, w: j.w, T: j.T, pre: j.pre, seqs: j.seg.length, n: new Uint16Array(layers()), to: 0 };
    cols.push(c);
    byId.set(c.id, c);
    while (cols.length > KEEP) byId.delete(cols.shift()?.id);
    dirty = true;
  }

  function miss(e) {
    const c = byId.get(e.step);
    if (!c || e.layer >= c.n.length) return;   // (DSpark's layers follow the model's)
    c.n[e.layer] += e.aux;
    c.to = Math.max(c.to, e.layer + 1);
    dirty = true;
  }

  function done(id) {
    const c = byId.get(id);
    if (!c) return;
    c.to = c.n.length;
    dirty = true;
  }

  function pause(p) {
    frozen = p ? cols.slice() : null;
    dirty = true;
  }

  function gain(g) {
    LUT = lut(g);
    dirty = true;
  }

  function clear() {
    cols = [];
    byId.clear();
    if (frozen) frozen = [];
    gap = false;
    dirty = true;
  }

  function resize(height) {   // the layers fill it
    dpr = window.devicePixelRatio || 1;
    cw = Math.max(1, Math.round(CELL_W * dpr));
    cv.width = Math.round(cv.parentElement.clientWidth * dpr);
    cv.height = Math.round(Math.max(height, Math.max(1, layers()) * CELL_H) * dpr);
    ch = cv.height / Math.max(1, layers());
    cv.style.height = cv.height / dpr + "px";
    dirty = true;
  }

  function draw() {
    if (!dirty) return;
    dirty = false;
    ctx.clearRect(0, 0, cv.width, cv.height);
    const C = shown(), NL = layers(), n = Math.min(C.length, room());
    ctx.font = `${11 * dpr}px ${css("--font")}`;
    ctx.fillStyle = css("--text-muted");
    ctx.textAlign = "right";
    for (const l of NL ? [0, NL - 1] : []) {
      ctx.textBaseline = l ? "alphabetic" : "top";
      ctx.fillText(l, (AX_W - 5) * dpr, l ? cv.height - dpr : dpr);
    }
    if (n && NL) {
      cells.width = n;
      cells.height = NL;
      const img = cc.createImageData(n, NL), px = new Uint32Array(img.data.buffer);
      for (let k = 0; k < n; k++) {
        const c = C[C.length - n + k];
        for (let l = 0; c && l < c.to; l++) px[l * n + k] = LUT[Math.min(c.n[l], LUT.length - 1)];
      }
      cc.putImageData(img, 0, 0);
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(cells, cv.width - n * cw, 0, n * cw, cv.height);
    }
    if (mouse) point();   // the map moved under it
  }

  function point() {
    const C = shown(), k = Math.floor((cv.width - 1 - mouse.x * dpr) / cw), l = Math.floor(mouse.y * dpr / ch);
    const c = k < room() && C[C.length - 1 - k];
    if (!c || l < 0 || l >= c.to) {
      tip.style.display = "none";
      return;
    }
    const s = (n, what) => `${n} ${what}${n === 1 ? "" : "s"}`, h = st.hello;
    showTip(tip, mouse.x, mouse.y, c.n[l] ? `${s(c.n[l], "expert")} missed` : "no misses", [
      `layer ${l} · GPU${gpuOf(h, h.bounds.findLastIndex((b) => b <= l))}`,
      `wave ${waveName(c.w)} · step ${c.id} · ${s(c.seqs, "sequence")}`,
      `${c.T - c.pre} decode, ${c.pre} prompt tokens`,
      `${c.n.reduce((a, b) => a + b, 0)} missed in all its layers`], cv.parentElement);
  }

  cv.addEventListener("pointermove", (m) => {
    const rect = cv.getBoundingClientRect();
    mouse = { x: m.clientX - rect.left, y: m.clientY - rect.top };
    point();
  });
  cv.addEventListener("pointerleave", () => {
    mouse = null;
    tip.style.display = "none";
  });
  return { hello, step, miss, done, pause, gain, clear, resize, draw };
}
