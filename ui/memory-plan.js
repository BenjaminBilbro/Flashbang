export const MiB = 2 ** 20, GiB = 2 ** 30;
export const list = (v) => String(v || "").split(",").filter((s) => s.trim()).map(Number);
export const perGPU = (v, d, fallback = 0) => { const a = list(v); return a[Math.min(d, a.length - 1)] ?? fallback; };
export const gpuOf = (h, d) => h.memory?.devices?.[d]?.gpu ?? d;   // engine device d's GPU number (head_gpu reorders devices)
export const layerSplit = (h) => (h.bounds || []).slice(1).map((b, d) => `${h.gpus > 1 ? `GPU${gpuOf(h, d)}\u00a0` : ""}${h.bounds[d]}–${b - 1}`).join(", ");
export const round64 = (n) => Math.ceil(n / 64) * 64;
export const pci = (v = "") => v.toLowerCase().split(":").map((p, i) => i ? p : parseInt(p, 16).toString(16)).join(":");

export function graphMargin(v, h, d) {
  const split = list(v.split), bounds = split.length === h.gpus - 1 && split.every((x) => x > 0) ? [0, ...split, h.bounds.at(-1)] : h.bounds;
  const layers = bounds[d + 1] - bounds[d];
  return round64((+v.waves || h.rows.filter((r) => r.group === "steps").length || 2) * (32 + .36 * (+v.graphs || 0) * layers));
}

const CONTEXT = 768;   // MiB: the engine's CUDA context and libraries, outside its arena (about 680 MiB measured)
export const graphUse = (margin) => round64(margin / 2);   // graphs grew 15-60% of their reserve (QFN, 2 GPUs)

export function gpuLimits(v, h, sys, spaces) {
  return (h.memory?.devices || []).map((dev, d) => {
    const physical = sys?.gpus?.find((g) => pci(g.pci) === pci(dev.pci));
    const tracked = spaces.filter((s) => s.device === d).reduce((n, s) => n + s.cap, 0);
    const other = physical ? Math.max(0, physical.mem_used - tracked) / MiB : 0;
    const display = physical?.display_active ?? (d === 0);
    // a budget is the engine's own VRAM: its CUDA context, graphs and arena; Windows and other apps use the rest
    const base = CONTEXT, apps = Math.max(0, other - CONTEXT - graphUse(graphMargin(v, h, d)));
    const fixedSpaces = spaces.filter((s) => s.device === d && !/graph/i.test(s.name) && !/experts/i.test(s.name));
    const ctx = +v.context || h.ctx, pages = Math.max(+v.kv_pages || h.kv_pages, Math.ceil(ctx / 128));   // (0: auto)
    const growth = Math.max(1, pages / h.kv_pages), slots = Math.max(1, (+v.slots || h.slots) / h.slots);
    const waves = Math.max(1, (+v.waves || stWaves(h)) / stWaves(h));
    const fixed = fixedSpaces.reduce((n, s) => n + s.cap + (s.parts || []).reduce((extra, p) => {
      const scale = /KV cache|KV keys|KV values|indexer cache/.test(p.label) ? growth :
        /QSA scores/.test(p.label) ? Math.max(1, ctx / h.ctx) * waves :
        /recurrent|Convolution tails/i.test(p.label) ? slots : /work|workspace/i.test(s.name) ? waves : 1;
      return extra + p.bytes * (scale - 1);
    }, 0), 0) / MiB;
    const min = Math.max(2, Math.ceil((fixed + base + graphUse(graphMargin(v, h, d)) + 256) / 1024));
    const max = Math.floor(((physical?.mem_total || dev.total) / MiB - (physical ? apps + 512 : display ? 2048 : 0)) / 1024);
    return { name: dev.name.replace("NVIDIA GeForce ", ""), base, min, max, fixed, display, apps };
  });
}

const stWaves = (h) => h.rows.filter((r) => r.group === "steps").length || 1;

// the DRAM caches of a set size (-1, auto: the engine fits those to the RAM)
export function cacheBytes(v, h) {
  return (h.memory?.expert_bytes ? (+v.expert_preload_all ? h.memory.expert_bytes : Math.max(0, +v.expert_dram_mib || 0) * MiB) : 0) +
    Math.min(h.memory?.ngram_bytes || 0, Math.max(0, +v.ngram_dram_mib || 0) * MiB) + Math.max(0, +v.kv_dram_mib || 0) * MiB;
}

export function hostLimit(cfg, h, sys) {
  if (!sys?.ram_total) return 0;
  const available = sys.ram_total - sys.ram_used;
  const reclaim = Math.min(Math.max(0, (sys.proc_rss || 0) - 4 * GiB), cacheBytes(cfg, h));   // the resident part of today's caches
  return Math.max(0, Math.min(sys.ram_total - 8 * GiB, available + reclaim - 8 * GiB));
}

// vram_limit_mib, a value per GPU of the machine's n, with GPU g's at mib (0: auto)
export function vramLimits(v, g, mib, n) {
  const all = Array.from({ length: n }, (_, i) => (i === g ? mib : Math.max(0, perGPU(v.vram_limit_mib, i))));
  return all.some((x) => x > 0) ? all.join(",") : "";
}
