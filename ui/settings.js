// The settings (F_CONFIG: rt/config.h), changed with POST /settings and saved to flashbang.yaml at once. The Model page has
// the language model's under its list: its GPUs, memory, formats, drafts and images, saved in its section of the file; the
// Diffusion page the image model's under its own. The Settings page has the machine's and the server's: the front end's own (/server: the port, the models'
// aliases, the models loaded at start, the chat history; /paths: the folders), the CPU, the prompt cache, and the command line that starts the app with all of it.
// A setting at its default shows "Auto": the runtime decides (a default is written commented out, so a new default reaches
// it). The rest are only in the file and on the command line; those not at their default are listed, to put back. Restart
// settings apply after "Restart engine", in the header while some wait; drain ones rebuild the memory between steps (a dense
// model restarts for them too). With no engine running the front end still serves and saves the settings; a stopped
// engine's banner gives its reason and the settings changed since it last ran, with Undo and restart.
import { st, fmtBytes } from "./state.js";
import { MiB, GiB, perGPU, gpuLimits, graphMargin, graphUse, cacheBytes, hostLimit, vramLimits, layerSplit } from "./memory-plan.js";

const el = (tag, cls, text) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
};

const WITH = new Set(["model", "image_model", "image_loras", "ipc", "kv_dir", "vram_limit_mib", "worker_affinity", "expert_preload_all", "reasoning_budget_percent",
  "reasoning_budget_levels"]);   // the front end's, or set with another one's control
const ICON = {   // 16 x 16 strokes, like the navigation's
  gpu: '<rect x="2" y="4" width="12" height="8" rx="1"/><rect x="5" y="6.5" width="3" height="3"/><path d="M4 12v2M7 12v2M10 12v2M14 6h1M14 10h1"/>',
  cpu: '<rect x="4" y="4" width="8" height="8" rx="1"/><path d="M6 2v2M10 2v2M6 12v2M10 12v2M2 6h2M2 10h2M12 6h2M12 10h2"/>',
  streams: '<path d="M2 4h9M2 8h12M2 12h7"/>',
  clock: '<circle cx="8" cy="8" r="6"/><path d="M8 4.5V8l2.5 1.5"/>',
  mtp: '<path d="M2 4l5 4-5 4zM8 4l5 4-5 4z"/>',
  eye: '<path d="M1.5 8s2.5-4.5 6.5-4.5S14.5 8 14.5 8 12 12.5 8 12.5 1.5 8 1.5 8z"/><circle cx="8" cy="8" r="2"/>',
  image: '<rect x="1.5" y="2.5" width="13" height="11" rx="1.5"/><circle cx="5.5" cy="6" r="1.2"/><path d="M2 12l3.5-3.5 2.5 2 3-3.5 3.5 4"/>',
  experts: '<rect x="2" y="2" width="5" height="5" rx="1"/><rect x="9" y="2" width="5" height="5" rx="1"/><rect x="2" y="9" width="5" height="5" rx="1"/><rect x="9" y="9" width="5" height="5" rx="1"/>',
  chat: '<path d="M2.5 3h11v7.5h-6L4.5 13v-2.5h-2z"/>',
  disk: '<ellipse cx="8" cy="4" rx="5.5" ry="2"/><path d="M2.5 4v8c0 1.1 2.5 2 5.5 2s5.5-.9 5.5-2V4M2.5 8c0 1.1 2.5 2 5.5 2s5.5-.9 5.5-2"/>',
  globe: '<circle cx="8" cy="8" r="6"/><path d="M2 8h12M8 2c-2.2 2.4-2.2 9.6 0 12M8 2c2.2 2.4 2.2 9.6 0 12"/>',
  folder: '<path d="M2 12.5V3.5h4l1.5 2H14v7z"/>',
  prompt: '<rect x="1.5" y="2.5" width="13" height="11" rx="1"/><path d="M4 6l2.5 2L4 10M8 10.5h4"/>',
  more: '<circle cx="4" cy="8" r="1"/><circle cx="8" cy="8" r="1"/><circle cx="12" cy="8" r="1"/>',
};

const $ = (id) => document.getElementById(id);

// the arguments that start the app with these settings (for cmd, PowerShell and sh: a value with a comma or a space in
// quotes); all: those at their default too
export function commandLine({ args, serving }, models, items, all) {
  const q = (s) => (/^[\w.\\/:+-]+$/.test(s) ? s : `"${s}"`);
  const flags = items.filter((it) => !["model", "image_model", "image_loras", "ipc"].includes(it.key) && it.value !== "" && (all || it.value !== it.default));
  return [...args.map(q), ...models.filter(Boolean).flatMap((m) => ["--model", m]), "--port", serving, ...(flags.length ? ["--"] : []),
    ...flags.flatMap((it) => [`--${it.key.replace(/_/g, "-")}`, q(it.value)])].join(" ");
}

export function settings() {
  let cfg = null, editing = false, msgTimer = 0, web = null, dirs = null, allFlags = false;   // web: /server's reply; dirs: /catalog's
  const custom = new Set();   // keys switched to Custom here, kept so even while their value equals the default
  const item = (k) => cfg.items.find((s) => s.key === k);
  const val = (k) => item(k)?.value;
  const values = () => Object.fromEntries(cfg.items.map((s) => [s.key, s.value]));
  const engine = () => st.sys?.engine || {};
  const ready = () => engine().status === "ready";
  const h = () => (st.hello && st.helloOf === engine().model ? st.hello : {});   // the selected model's hello
  const kind = () => h().memory?.kind || { "27b": "dense", "9b": "dense", dsf: "dsf", ink: "ink", glm: "glm", m5n: "m5n" }[cfg.model] || "qfn";
  const qfn = () => kind() === "qfn";
  const glm = () => kind() === "glm";
  const experts = () => qfn() || glm() || kind() === "dsf" || kind() === "m5n";   // a model whose experts may run on the CPU
  const dense = () => kind() === "dense";
  const recurrent = () => qfn() || dense() || glm() || kind() === "m5n";   // the models with a recurrent state (GDN, KDA, GDP)
  const depth = () => h().mtp_auto || (cfg.model === "27b" ? 3 : 1);   // mtp_depth's automatic value without DFlash2
  const df = () => val("dflash") === "1" || (val("dflash") === "auto" && (cfg.model === "qfn" || cfg.model === "glm" || (cfg.model === "35b" && val("dream") === "1")) && h().dflash !== 0);   // drafting with DFlash2 (the 35B's auto: while Residual view is on)
  const chain = () => (dense() ? (df() ? 16 : 8) : kind() === "m5n" && !df() ? 2 : df() || +val("mtp_depth") > 1 ? 4 : 1);   // mtp_chain_streams'
  const gpus = () => st.sys?.gpus || [];
  const devices = () => h().memory?.devices || [];
  const ngpu = () => h().gpus || 1;
  const gpuName = (g) => `GPU${g}${gpus()[g] ? " · " + gpus()[g].name.replace("NVIDIA GeForce ", "") : ""}`;

  function say(text, sticky) {
    const msg = $("topmsg");
    msg.textContent = msg.title = text;
    clearTimeout(msgTimer);
    if (!sticky) msgTimer = setTimeout(() => (msg.textContent = msg.title = ""), 4000);
  }

  async function post(key, value) {
    const changes = typeof key === "object" ? key : { [key]: value };
    say("Saving…", true);
    try {
      const r = await (await fetch("/settings", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(changes) })).json();
      say(r.error?.message || r.error || "Saved");
    } catch { say("The front end did not answer", true); }
  }

  const send = async (url, body) => {
    const r = await fetch(url, body && { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    const j = await r.json();
    if (!r.ok) throw Error(j.error?.message || r.statusText);
    return j;
  };

  // the front end's own settings and folders: read, or changed and read back; a new port moves this page there
  async function server(changes) {
    const was = web?.serving;
    try { web = await send("/server", changes); } catch (e) { return say(e.message, true); }
    if (changes) say("Saved");
    if (changes?.port && web.serving !== was) {
      say(`Moving to port ${web.serving}…`, true);
      location.href = `${location.protocol}//${location.hostname}:${web.serving}/#settings`;
      return;
    }
    render();
  }

  async function folders(changes) {
    try { dirs = await send(changes ? "/paths" : "/catalog", changes); } catch (e) { return say(e.message, true); }
    if (changes) say("Saved");
    render();
  }

  const field = (input, label) => {
    input.setAttribute("aria-label", label);
    input.onfocus = () => (editing = true);
    input.onblur = () => (editing = false);
    return input;
  };

  function folder(path, isDefault, change) {
    const box = el("div", "stack"), picks = el("div", "inline"), pick = el("button", "", "Change…");
    pick.onclick = async () => {
      try {
        const r = await send("/pick-folder", { start: path });
        if (r.path) change(r.path);
      } catch (e) { say(e.message, true); }
    };
    picks.append(pick);
    if (!isDefault) {
      const reset = el("button", "", "Default");
      reset.onclick = () => change("");
      picks.append(reset);
    }
    box.append(el("code", "set-folder", path), picks);
    return box;
  }

  const plain = (label, key, control, help) => {   // a row of the front end's
    const r = el("div", "setrow"), lab = el("div", "setl"), ctl = el("div", "setc");
    lab.title = `${key} in desktop.json`;
    lab.append(el("div", "setk", label), el("div", "seth", help));
    ctl.append(control);
    r.append(lab, ctl);
    return r;
  };

  function flip(on, label, act) {
    const b = el("button", `switch${on ? " on" : ""}`);
    b.setAttribute("role", "switch");
    b.setAttribute("aria-checked", String(on));
    b.setAttribute("aria-label", label);
    b.onclick = act;
    return b;
  }

  function serverCard() {
    const s = web, port = field(el("input"), "Port"), apply = el("button", "", "Apply"), ports = el("div", "inline");
    port.type = "number";
    port.min = 1;
    port.max = 65535;
    port.value = s.port;
    port.onkeydown = (k) => { if (k.key === "Enter") apply.click(); };
    apply.disabled = true;
    port.oninput = () => (apply.disabled = !(+port.value >= 1 && +port.value <= 65535) || +port.value === s.port);
    apply.onclick = () => { if (!apply.disabled) { editing = false; server({ port: +port.value }); } };
    ports.append(port, apply);
    const auto = flip(s.auto_load, "Load models at start", () => server({ auto_load: !s.auto_load }));
    const alias = (key, label) => {
      const i = field(el("input", "wide"), label);
      i.value = s[key];
      i.placeholder = "none";
      i.onkeydown = (k) => { if (k.key === "Enter") i.blur(); };
      i.onchange = () => { editing = false; server({ [key]: i.value }); };
      return i;
    };
    return card("Server", "globe", [
      plain("Port", "port", ports, s.flag ? `This run serves on ${s.serving}, set by --port; a change here is saved for when the app starts without it.`
        : `The API (http://127.0.0.1:${s.serving}/v1 for coding clients) and this dashboard. A change moves both at once: requests in flight finish on the old port, this page follows, and clients need the new address. Default: 11434.`),
      plain("Model alias", "model_alias", alias("model_alias", "Model alias"), `A second name /v1/models lists for the loaded language model, whichever it is (now ${s.model || "none: no model loaded"}), ` +
        "so a client set up with it keeps working when the model changes. Requests go to the loaded model whatever name they give. Empty: no alias. Default: local-model."),
      plain("Image model alias", "image_alias", alias("image_alias", "Image model alias"), `The same for the loaded image model (now ${s.image || "none: no image model loaded"}). Empty: no alias. Default: local-diffusion.`),
      plain("Load models at start", "auto_load", auto, "Starts with the language model and the image model that were loaded when Flashbang last ran; one unloaded by hand is not loaded again. " +
        "Off: it starts without a model, until one is loaded on the Model or Diffusion page. With --model on the command line only what that names is loaded. Default: off."),
    ]);
  }

  function storageCard() {
    const s = web, history = flip(s.chat_history, "Chat history", () => server({ chat_history: !s.chat_history })), rows = [];
    if (dirs) rows.push(plain("Model packages", "models_dir", folder(dirs.models_dir, dirs.models_default, (dir) => folders({ key: "models_dir", dir })),
      `${fmtBytes(dirs.free)} free. Packages already in the old folder stay there when this changes; move them over to keep them.`));
    rows.push(plain("Chat history", "chat_history", history, "Saves every chat on the Chat page as a JSON file, its images and files inside, to resume or delete there. " +
      "Off: a chat lasts as long as the page. Default: off."));
    if (s.chat_history) rows.push(plain("Chat folder", "chats_dir", folder(s.chats_dir, s.chats_default, (dir) => server({ chats_dir: dir })),
      "One JSON file per chat; chats already in the old folder stay there. Default: chats in the data folder."));
    return card("Storage", "folder", rows);
  }

  function commandCard() {
    const c = card("Command line", "prompt", []), text = field(el("textarea", "set-text"), "Command line"), bar = el("div", "inline");
    text.readOnly = true;
    text.rows = allFlags ? 9 : 3;
    text.value = commandLine(web, [engine().model, engine().image], cfg.items, allFlags);
    const copy = el("button", "primary", "Copy to clipboard");
    copy.onclick = async () => {
      try { await navigator.clipboard.writeText(text.value); } catch { text.select(); document.execCommand("copy"); }
      copy.textContent = "Copied";
      setTimeout(() => (copy.textContent = "Copy to clipboard"), 1500);
    };
    bar.append(copy, seg({ value: allFlags ? "all" : "changed" }, [["changed", "Only those changed"], ["all", "Every option"]], (v) => { allFlags = v === "all"; render(); }));
    c.append(el("div", "seth", "The arguments that start Flashbang with the settings shown here and on the Model and Diffusion pages, and the loaded models. A flag holds for that run, over the " +
      "file, for whichever model is loaded. Quit the running app first: a second one only brings up the first. The aliases, the folders and the " +
      "chat history have no flags; they are in desktop.json."), text, bar);
    return c;
  }

  // undo: first the settings the stopped engine last ran with
  async function restart(undo) {
    $("restart").disabled = true;
    say("Restarting the engine: it loads the model again…");
    try {
      const r = await fetch("/restart", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ undo }) });
      if (!r.ok) say((await r.json()).error?.message || r.statusText, true);
    } catch { /* the link drops while it restarts */ }
    setTimeout(() => ($("restart").disabled = false), 2000);
  }
  $("restart").onclick = () => restart(false);

  // ---- controls: each takes the setting's record and returns an element
  function seg(it, opts, onPick = (v) => post(it.key, v), current = it.value) {
    const box = el("div", "seg");
    for (const [v, text, title] of opts) {
      const b = el("button", v === current ? "on" : "", text);
      b.setAttribute("aria-pressed", String(v === current));
      if (title) b.title = title;
      b.onclick = () => { if (v !== current) onPick(v); };
      box.append(b);
    }
    return box;
  }

  const toggle = (it) => flip(it.value === "1", it.key, () => post(it.key, it.value === "1" ? "0" : "1"));

  function slider(label, value, min, max, step, fmt, send) {
    const box = el("div", "budget-slider"), range = el("input"), out = el("output", "", fmt(value));
    range.type = "range";
    range.min = min;
    range.max = Math.max(min, max);
    range.step = step;
    range.value = value;
    range.setAttribute("aria-label", label);
    range.oninput = () => { editing = true; out.textContent = fmt(+range.value); };
    range.onchange = () => { editing = false; send(+range.value); };
    range.onblur = () => (editing = false);
    box.append(range, out);
    return box;
  }

  // Auto (the default; now: what it gives), optionally Off (a value), or Custom: build(box) adds the custom controls
  function autoOr(it, build, { autoText = "Auto", off, now } = {}) {
    const mode = off !== undefined && it.value === off ? "off" : it.value !== it.default || custom.has(it.key) ? "custom" : "auto";
    const box = el("div", "stack"), opts = [["auto", autoText]];
    if (off !== undefined) opts.push(["off", "Off"]);
    opts.push(["custom", "Custom"]);
    box.append(seg(it, opts, (m) => {
      if (m === "custom") { custom.add(it.key); render(); return; }
      custom.delete(it.key);
      post(it.key, m === "off" ? off : it.default);
    }, mode));
    if (mode === "custom") build(box);
    if (mode === "auto" && now && ready() && !cfg.restart.includes(it.key)) box.append(el("span", "set-now", `now ${now}`));
    return box;
  }

  // a number: Auto, maybe Off, or a slider from the value in force (cur when at Auto; now: shown there); vals: a coarse slider
  // over a list; send: what a value changes
  function auto(it, { min, max, step = 1, fmt = String, cur, off, autoText, vals, now, send = (v) => ({ [it.key]: v }) }) {
    return autoOr(it, (box) => {
      const v = it.value !== it.default && it.value !== off ? +it.value : cur ?? +it.default;
      if (vals) {
        const list = [...new Set([...vals, v])].sort((a, b) => a - b);
        box.append(slider(it.key, list.indexOf(v), 0, list.length - 1, 1, (i) => fmt(list[i]), (i) => post(send(String(list[i])))));
      } else box.append(slider(it.key, Math.min(Math.max(v, min), max), min, max, step, fmt, (n) => post(send(String(n)))));
    }, { autoText, off, now: now && cur ? fmt(cur) : "" });
  }

  // a size over a list of values (MiB or GiB), the first maybe 0: off
  function sizes(it, list, unit, none = "Off") {
    const v = +it.value, all = [...new Set([...list, v])].sort((a, b) => a - b), f = (n) => (n ? fmtBytes(n * unit) : none);
    return slider(it.key, all.indexOf(v), 0, all.length - 1, 1, (i) => f(all[i]), (i) => post(it.key, String(all[i])));
  }

  // one of the GPUs in use, by its number
  const gpuPick = (it) => seg(it, [[it.default, "Auto"], ...gpuSet().map((g) => [String(g), `GPU${g}`, gpuName(g)])]);

  // the GPUs in use: the setting's, else those the engine chose, or will at its next start
  function gpuSet() {
    if (val("gpus")) return val("gpus").split(",").map(Number).sort((a, b) => a - b);
    if (devices().length && ready() && !cfg.restart.includes("gpus")) return devices().slice(0, ngpu()).map((d) => d.gpu).sort((a, b) => a - b);
    const most = Math.max(...gpus().map((g) => g.mem_total));
    return gpus().map((_, g) => g).filter((g) => gpus()[g].mem_total >= most / 3);
  }

  // experts on the GPUs, of all
  const resident = () => {
    const r = h().memory?.expert_bytes ? st.stats?.caches?.residency || [] : [];
    return [r.reduce((n, [gpu]) => n + gpu, 0), r.length * (h().memory?.layer_experts || 0)];
  };

  // a switch and a VRAM budget per GPU of the machine
  function gpuRows() {
    const it = item("gpus"), set = gpuSet(), limits = h().bounds ? gpuLimits(values(), h(), st.sys, st.mem || []) : [];
    const rows = gpus().map((gpu, g) => {
      const on = set.includes(g), d = devices().findIndex((x) => x.gpu === g), box = el("div", "stack"), b = el("button", `switch${on ? " on" : ""}`);
      b.setAttribute("role", "switch");
      b.setAttribute("aria-checked", String(on));
      b.setAttribute("aria-label", `Use ${gpuName(g)}`);
      b.disabled = on && set.length === 1;   // one at least
      b.onclick = () => post("gpus", (on ? set.filter((x) => x !== g) : [...set, g].sort((x, y) => x - y)).join(","));
      box.append(b);
      if (on && limits[d]?.max >= limits[d]?.min) box.append(budget(g, d, limits));
      const own = d < 0 ? 0 : (st.mem || []).filter((s) => s.device === d).reduce((n, s) => n + s.cap, 0);
      return row(it, gpuName(g), () => box, `${fmtBytes(gpu.mem_total)}${gpu.display_active ? ", a display attached" : ""}. ` +
        (own && !on ? `Only the image model runs there, in ${fmtBytes(own)}.`
          : own ? `The engine's buffers take ${fmtBytes(own)}. The budget is the most VRAM it takes; Auto: what is free when it starts, less a reserve.`
          : on ? "Used from the engine's next start." : "Not used for this model."));
    });
    if (val("gpus")) {
      const r = el("div", "setrow"), b = el("button", "", "Choose automatically"), c = el("div", "setc");
      b.onclick = () => post("gpus", "");
      c.append(b);
      r.append(el("div", "seth", "Auto: every GPU from the RTX 30 series on with at least a third of the largest one's memory."), c);
      rows.push(r);
    }
    return rows;
  }

  // GPU g's VRAM budget, the engine's device d: GiB in all, with its CUDA context and graphs (vram_limit_mib is its arena's)
  function budget(g, d, limits) {
    const lim = limits[d], extra = lim.base + graphUse(graphMargin(values(), h(), d)), set = perGPU(val("vram_limit_mib"), g);
    const key = `vram ${g}`, mode = set > 0 || custom.has(key) ? "custom" : "auto", box = el("div", "stack");
    const put = (gib) => post("vram_limit_mib", vramLimits(values(), g, gib ? Math.floor(gib * 1024 - extra) : 0, gpus().length));
    box.append(seg({ value: mode }, [["auto", "Auto"], ["custom", "Budget"]], (m) => {
      if (m === "custom") custom.add(key); else custom.delete(key);
      if (m === "auto" && set > 0) put(0);
      else render();
    }));
    if (mode === "custom") box.append(slider(`${gpuName(g)} VRAM budget`, Math.min(lim.max, Math.max(lim.min, set > 0 ? Math.round((set + extra) / 1024) : lim.max)),
      lim.min, lim.max, 1, (n) => `${n} GiB`, put));
    return box;
  }

  // the GPUs in the order the layers run over them: the last stage's at the end
  function stages() {
    const set = val("gpus") ? val("gpus").split(",").map(Number) : gpuSet(), head = +val("head_gpu");
    return set.includes(head) ? [...set.filter((g) => g !== head), head] : set;
  }

  // the first layer of each GPU after the first, one slider each, kept increasing
  function split(it) {
    const order = stages(), n = order.length, layers = h().bounds?.at(-1) || 48;
    return autoOr(it, (box) => {
      let b = it.value !== it.default ? it.value.split(",").map(Number) : (h().bounds || []).slice(1, -1);
      if (b.length !== n - 1) b = Array.from({ length: n - 1 }, (_, i) => Math.round(layers * (i + 1) / n));
      b.forEach((x, i) => box.append(slider(`GPU${order[i + 1]} first layer`, x, 1, layers - 1, 1, (v) => `GPU${order[i + 1]} from layer ${v}`, (v) => {
        b[i] = v;
        for (let j = i + 1; j < b.length; j++) b[j] = Math.max(b[j], b[j - 1] + 1);
        for (let j = i - 1; j >= 0; j--) b[j] = Math.min(b[j], b[j + 1] - 1);
        post(it.key, b.join(","));
      })));
    }, { now: ngpu() === n ? layerSplit(h()) : "" });
  }

  // per-GPU MiB lists (expert_mib): no cap, or a slider per GPU
  function gpuMib(it) {
    return autoOr(it, (box) => {
      const vals = it.value ? it.value.split(",").map(Number) : [];
      const tot = (d) => Math.floor((st.sys?.gpus?.[d]?.mem_total || 24 * 2 ** 30) / 2 ** 20);
      const all = Array.from({ length: gpus().length }, (_, d) => vals[Math.min(d, vals.length - 1)] || tot(d));
      all.forEach((v, d) => gpuSet().includes(d) && box.append(slider(`GPU${d} expert cache cap`, v, 1024, tot(d), 256, (n) => `GPU${d} ≤ ${fmtBytes(n * 2 ** 20)}`, (n) => {
        all[d] = n;
        post(it.key, all.join(","));
      })));
    }, { autoText: "No cap" });
  }

  // the experts the GPUs do not hold: Auto (as far as RAM allows), all of them before serving, or a cache size
  function expertRam(it) {
    const size = h().memory?.expert_bytes || 0, cap = st.stats?.caches?.expert_cap, box = el("div", "stack");
    const mode = val("expert_preload_all") === "1" ? "all" : it.value !== it.default || custom.has(it.key) ? "custom" : "auto";
    box.append(seg(it, [["auto", "Auto"], ["all", "All", `${size ? fmtBytes(size) + ", " : ""}read before serving`], ["custom", "Custom"]], (m) => {
      if (m === "custom") custom.add(it.key); else custom.delete(it.key);
      const next = { expert_preload_all: m === "all" ? "1" : "0", ...(m === "custom" ? {} : { expert_dram_mib: it.default }) };
      if (Object.entries(next).some(([k, v]) => val(k) !== v)) post(next);
      else render();
    }, mode));
    if (mode === "custom") box.append(sizes(+it.value >= 0 ? it : { ...it, value: String(Math.round((cap || 16 * GiB) / MiB)) },
      [0, 1024, 4096, 8192, 16384, 24576, 32768, 49152, 65536, 98304, 131072], MiB, "read from the drive"));
    else if (mode === "auto" && cap && ready()) box.append(el("span", "set-now", `now up to ${fmtBytes(cap)}`));
    return box;
  }

  function workers(it) {
    const cpu = it.key === "workers", count = +it.value, cores = st.sys?.cores || 64;
    const mode = cpu ? (count > 0 ? "custom" : val("worker_affinity") === "none" ? "all" : count < 0 ? "half" : "core") : count > 0 ? "custom" : "auto";
    if (!cpu) return auto(it, { min: 1, max: cores, cur: st.stats?.workers || 8, fmt: (n) => `${n} threads` });
    const box = el("div", "stack"), select = el("select");
    select.setAttribute("aria-label", "CPU workers");
    for (const [v, text] of [["core", "Auto: one per physical core"], ["half", "Half the physical cores"], ["all", "Every logical CPU, unpinned"], ["custom", "Custom"]]) {
      const o = el("option", "", text);
      o.value = v;
      select.append(o);
    }
    select.value = mode;
    select.onchange = () => {
      const m = select.value, n = m === "custom" ? Math.max(4, st.stats?.workers || 4) : m === "half" ? -1 : 0;
      post({ workers: String(n), worker_affinity: m === "all" ? "none" : "core" });
    };
    box.append(select);
    if (mode === "custom") box.append(slider("CPU worker count", count, 4, Math.max(4, cores, count), 1, (n) => `${n} threads`,
      (n) => post({ workers: String(n), worker_affinity: "core" })));
    return box;
  }

  // the reasoning budget: Off, Auto (a share of the output limit by reasoning effort), one share, or one per effort
  function reasoning(it) {
    const box = el("div", "stack"), auto = [25, 50, 75];
    box.append(seg(it, [["off", "Off"], ["auto", "Auto", "Low reasoning effort 25%, medium 50%, high 75%"], ["percent", "Percent"], ["custom", "Custom"]]));
    if (it.value === "percent") {
      const p = item("reasoning_budget_percent");
      box.append(slider("Reasoning budget", +p.value, 5, 95, 5, (n) => `${n}% of the output limit`, (n) => post(p.key, String(n))));
    } else if (it.value === "custom") {
      const l = item("reasoning_budget_levels"), v = auto.map((d, i) => +l.value.split(",")[i] || d);
      ["Low", "Medium", "High"].forEach((name, i) => box.append(slider(`${name} reasoning effort`, v[i], 5, 95, 5, (n) => `${name} effort: ${n}%`, (n) => {
        v[i] = n;
        post(l.key, v.join(","));
      })));
    }
    return box;
  }

  const fmtTok = (n) => (n >= 1024 ? `${+(n / 1024).toFixed(1)}K tokens` : `${n} tokens`);
  const FORMATS = { f32: "FP32", f16: "FP16", bf16: "BF16", e4m3: "FP8" };
  const formats = (it) => seg(it, it.choices.split(",").map((c) => [c, FORMATS[c] || c]));
  const multi = () => gpuSet().length > 1;
  const tokens = (n) => (n >= 1048576 ? `${+(n / 1048576).toFixed(1)}M` : n >= 1024 ? `${+(n / 1024).toFixed(1)}K` : String(n));
  const warn = (text) => el("div", "set-warn", text);

  // the Model page's: [key, label, control, help, shown] or a row
  const MODEL = () => {
    const ctx = +val("context") || h().ctx || 32768, ctxPages = Math.ceil(ctx / 128), kvb = h().kv_token_bytes || 0, native = h().native_ctx || 262144;
    const longest = Math.min(1048576, native * (+val("yarn_factor") || 1));
    const spark = kind() === "dsf" || kind() === "ink", pages = +val("kv_pages"), streams = +val("slots") || h().slots || 0;
    const ngram = h().memory?.ngram_bytes || 0, [on, all] = resident();
    return [
      ["GPUs", "gpu", [
        ...gpuRows(),
        ["split", "Layer split", split, "Which layers each GPU runs. Auto divides them by each GPU's speed in a short benchmark at startup, and moves some where a GPU's share would not fit. DeepSeek and Inkling split only where their layers allow.", multi],
        ["residual_format", "Handoff between GPUs", formats, "The activations passed from one GPU to the next. 16-bit halves the PCIe traffic and is slightly less exact.", multi],
      ]],
      ["Context and KV cache", "streams", [
        ["context", "Context", (it) => {
          const box = auto(it, { cur: h().ctx, now: true, fmt: (n) => `${tokens(n)} tokens`,
            vals: [4096, 8192, 16384, 32768, 49152, 65536, 98304, 131072, 196608, 262144, 393216, 524288, 786432, 1048576].filter((n) => n <= longest),
            send: (v) => ({ context: v, ...(pages && pages * 128 < +v ? { kv_pages: String(Math.ceil(+v / 128)) } : {}) }) });
          if (+it.value > longest) box.append(warn(`Past the ${tokens(longest)} tokens the model knows: replies degrade there.`));
          return box;
        }, "The most tokens one stream may hold, its prompt and its output. Auto: the longest that fits beside the model and a few streams, up to 256K; where some experts run on the CPU, what a tenth of the VRAM holds."],
        ["kv_pages", "KV cache", (it) => {
          const size = (n) => `${tokens(n * 128)} tokens${kvb ? " · " + fmtBytes(n * 128 * kvb) : ""}`, n = pages || (ready() && h().kv_pages) || 0;
          const box = auto(it, { min: 64, max: Math.max(8192, 2 * ctxPages), step: 64, cur: h().kv_pages, now: true, fmt: size });
          if (pages && pages < ctxPages) box.append(warn(`Too small for one ${tokens(ctx)} context: the engine takes ${size(ctxPages)} instead. Raise it, or shorten the context.`));
          else if (n) box.append(el("span", "set-now", `holds ${+(n / ctxPages).toFixed(1)} full context${n === ctxPages ? "" : "s"}${streams ? `, ${tokens(Math.floor(n * 128 / streams))} tokens a stream` : ""}`));
          return box;
        }, "Room for every running stream's tokens together, at least one full context. When it runs out, streams take turns through RAM. Auto: the VRAM the model and the streams leave; less where that would push experts to the CPU."],
        ["slots", "Streams at once", (it) => auto(it, { min: 2, max: 64, cur: h().slots, now: true, fmt: (n) => `${n} streams` }),
          "Streams in VRAM together, each with its own recurrent state; more wait and take turns. Fewer leave room for context."],
        ["kv_format", "KV cache format", formats, "FP8 (E4M3, without scales) halves the KV cache of FP16.", () => qfn() || dense()],
        ["state_format", "Recurrent state format", formats, "The GDN (GLM: KDA; Mistral 5 Nano: GDP) state of every stream, a fixed size whatever its length; FP32 doubles it.", recurrent],
      ]],
      ["Drafts and images", "mtp", [
        ["mtp", `${spark ? "DSpark" : "MTP"} drafts`, toggle, `Drafts ${spark ? "a block of tokens with the DSpark drafter" : "tokens with the model's MTP layer"} and checks them in the next step: faster at light load, for some VRAM on the last GPU.`],
        ["dflash", "DFlash2 drafts", (it) => seg(it, [["auto", "Auto"], ["0", "Off"], ["1", "On"]]), `The package's DFlash2 drafter in place of the MTP layer: up to 7 drafts a step, for ${dense() || glm() ? "1.25 GiB" : cfg.model === "qfn" ? "725 MiB" : "514 MiB"} on the last GPU. ${cfg.model === "qfn" ? "Faster with up to 4 streams. Auto: on." : glm() ? "Faster with one stream, the one it drafts for by default (Draft up to). Auto: on." : `Faster writing code greedily, slower thinking or sampling. Auto: ${cfg.model === "35b" ? "on while Residual view is on (its pictures read the drafter's inputs), else off" : "off"}.`}`,
          () => (h().dflash || val("dflash") === "1") && val("mtp") === "1"],
        ["vision", "Image input", toggle, "Loads the vision encoder (about 1 GiB of VRAM), so chat requests can carry images."],
      ]],
      ["Hacks", "more", [
        ["abliterated", "Refusal override", (it) => (ready() && !h().abliteration ? el("span", "set-now", "not in this package: download it again") : toggle(it)),
          "Takes the direction that makes the model refuse out of what its layers write, with a community abliteration in the package: it answers most of what the stock model declines, and has no built-in guardrails. Its other answers change little. Switches at once, without a reload."],
        ["tail_skip", "Tail skip", toggle,
          "Leaves out an expert that is not in VRAM where every token of a step gives it one of its lowest weights (the last 3 of Qwen 3.8 Flash Next's 10 experts a token, the last 2 of the others'), instead of waiting for the CPU: faster the more the GPUs miss, no difference with every expert on them. An expert in VRAM is always used, and prompts are read with all of them. THIS CHANGES THE ANSWERS AND MAY DEGRADE QUALITY.", () => experts()],
      ]],
      ["RAM", "experts", [
        ["expert_dram_mib", "Experts in RAM", (it) => {
          const box = expertRam(it), v = values(), room = st.sys?.ram_total ? hostLimit(v, h(), st.sys) : 0;
          if (room && cacheBytes(v, h()) > room) box.append(warn(`With the other caches ${fmtBytes(cacheBytes(v, h()))}, of ${fmtBytes(room)} to spare.`));
          return box;
        }, `${all ? (on >= all ? "Every expert is on the GPUs now. Where some are not, the" : `The GPUs hold ${Math.round(100 * on / all)}% of the experts. The`) : "The"} CPU computes the rest from RAM, or reads them from the drive first, which is much slower. Auto: all of them, as far as RAM allows.`, experts],
        ["ngram_dram_mib", "N-gram cache", (it) => auto(it, { vals: [0, 64, 256, 512, 1024, 2048, 4096, 8192, 16384, Math.ceil(ngram / MiB)].filter((n) => n * MiB < ngram + MiB), now: true,
          cur: Math.round((st.stats?.caches?.ngram_cap || 0) / MiB), fmt: (n) => (n ? `${n * MiB >= ngram ? "whole table · " : ""}${fmtBytes(n * MiB)}` : "read from the drive") }),
          `The n-gram table (${fmtBytes(ngram)}) stays on the drive; this keeps the rows in use in RAM.`, () => ngram > 0],
      ]],
    ];
  };

  // the image model's, on the Diffusion page
  const IMAGE = () => [
    ["Image model", "image", [
      ["image_gpu", "GPU", (it) => seg(it, [[it.default, "Auto"], ...gpus().map((_, g) => [String(g), `GPU${g}`, gpuName(g)])]),
        "Where the image model runs; the language model need not use that GPU. Auto: the fastest of the language model's GPUs. What it takes there the language model gives up, first of its context and streams: a GPU with room to spare leaves it more, and is slower."],
      ["image_share", "Share beside replies", (it) => auto(it, { min: 5, max: 100, step: 5, cur: +it.default, fmt: (n) => `${n}% of its GPU` }),
        "Of its GPU's time while replies run there too: more finishes an image sooner and slows the replies more. Alone it takes all of it. Auto: 25%."],
      ["image_max_mp", "Largest picture", (it) => auto(it, { vals: [0.25, 0.5, 1, 1.6, 2, 3, 4], cur: +it.default, fmt: (n) => `${n} MP · ${Math.floor(Math.sqrt(n) * 64) * 16}²` }),
        "In megapixels of 1024 × 1024; its workspace takes about 800 MiB of VRAM a megapixel. Auto: 1.6, for 1536 × 1024."],
    ]],
  ];

  const MORE = () => [
    ["Scheduling", "clock", [
      ["waves", "Waves", (it) => auto(it, { min: 1, max: 8, cur: st.waves || 2, now: true, fmt: (n) => `${n} waves` }),
        "Steps in flight at once, each with its own workspaces. Auto: one per GPU when the whole model is on several GPUs, else two per GPU (they fill the gaps of the CPU experts; while the CPU computes few, the Qwen MoE models' decoding streams share one per GPU), about four in all for DeepSeek."],
      ["stage0_waves", "Waves in the first GPU", (it) => auto(it, { min: 1, max: Math.max(1, st.waves || 2), cur: Math.max(1, Math.round((st.waves || 2) / ngpu())), fmt: (n) => `${n} waves` }),
        "More fill the gaps of one wave's CPU experts, fewer keep the waves pipelined over the GPUs. Auto: the waves in use over the GPUs.", multi],
      ["graphs", "CUDA graphs", (it) => auto(it, { min: 1, max: 64, off: "0", cur: 16, fmt: (n) => `up to ${fmtTok(n)}` }),
        "Prepared at startup for steps of up to this many tokens; bigger steps launch kernel by kernel. More cost startup time and VRAM. Auto: 16."],
      ["head_gpu", "Last stage", gpuPick, "The GPU that runs the last layers, the output head and the drafts. Auto: the last GPU.", multi],
      ["expert_mib", "Expert cache cap", gpuMib, "The most VRAM each GPU gives the expert cache. Without a cap it takes what the budget leaves.", experts],
      ["preload", "Fill the RAM caches", (it) => seg(it, [["off", "As used"], ["background", "While serving"], ["wait", "Before serving"]]),
        "When the experts the GPUs do not hold, and the n-gram table if its cache holds all of it, are read into RAM.", experts],
    ]],
    ["Drafting", "mtp", [
      ["mtp_streams", "Draft up to", (it) => auto(it, { min: 1, max: 64, cur: h().mtp_streams || 8, now: true, fmt: (n) => `${n} streams` }),
        "Drafting stops above this many running streams (under load the GPUs do better without), and that many slots keep what undoes a rejected draft. Auto: 8; GLM 1; Mistral 5 Nano 2; dense models and Inkling draft at every load."],
      ["mtp_depth", "Drafts a step", (it) => auto(it, { min: 1, max: df() ? 7 : 4, cur: df() ? 7 : depth(), fmt: (n) => `${n} draft${n > 1 ? "s" : ""}` }),
        `The MTP layer runs again on its own output for each draft after the first. Auto: ${depth()}, DFlash2 7.`, recurrent],
      ["mtp_chain_streams", "Longer drafts up to", (it) => auto(it, { min: 1, max: 64, cur: chain(), fmt: (n) => `${n} stream${n > 1 ? "s" : ""}` }),
        `More than one draft a stream is checked only while at most this many run${dense() ? "" : "; each such slot keeps a state buffer per draft"}. Auto: ${chain()}.`, recurrent],
      ["mtp_min_p", "Least chance of a draft", (it) => auto(it, { min: 0.05, max: 0.95, step: 0.05, cur: +it.default || (df() ? 0.2 : 0.5), fmt: (n) => `${Math.round(100 * n)}%` }),
        "How likely a draft after the first must be to be tried. Auto: 50%, DFlash2 20%, Inkling 30%."],
      ["copy_drafts", "Copied drafts", (it) => auto(it, { min: 1, max: 7, off: "0", cur: 7, fmt: (n) => `up to ${n} a step` }),
        "Drafts copied from the stream's own context where its last tokens appeared before: much faster editing code. Auto: 7.", qfn],
      ["mtp_expert_mib", "Drafter's experts in VRAM", (it) => auto(it, { vals: [0, 512, 1024, 2048, 3072, 4352], cur: 1024, fmt: (n) => fmtBytes(n * MiB) }),
        "The DSpark drafter's hottest experts on the last GPU; the rest run on the CPU. Auto: 1 GiB.", () => kind() === "dsf"],
      ["mtp_q8", "MTP layer in Q8", toggle, "Half the VRAM of its BF16 matrices. Drafts may change, the output does not.", () => cfg.model === "qfn"],
      ["mtp_head_q4", "Draft head in Q4", toggle, "Two thirds of its VRAM. Drafts may change, the output does not.", qfn],
    ].map((x) => [...x.slice(0, 4), () => val("mtp") === "1" && (!x[4] || x[4]())])],
    ["Long context and images", "eye", [
      ["yarn_factor", "Long context (YaRN)", (it) => seg(it, [["1", "Off"], ["2", "2× · 512K"], ["4", "4× · 1M"]]),
        "Stretches the native 256K positions to 512K or 1M tokens, for a context past 256K. It changes short prompts a little too: leave it off unless needed.",
        () => (h().native_ctx || 262144) <= 262144],
      ["vision_max_tokens", "Largest image", (it) => auto(it, { min: 256, max: 4096, step: 256, cur: 1024,
        fmt: (n) => `${n} tokens · ${Math.round(Math.sqrt(n)) * 32} px²` }), "Bigger images are scaled down to this many tokens of 32 × 32 pixels. Auto: 1024.", () => val("vision") === "1"],
      ["vision_gpu", "Vision GPU", gpuPick, "Where the encoder runs, between that GPU's steps. Auto: the GPU with the most SMs.", () => val("vision") === "1" && multi()],
    ]],
  ];

  // the Settings page's, after the server's and the folders
  const SYSTEM = () => [
    ["CPU", "cpu", [
      ["workers", "CPU workers", workers, "Threads that compute the experts the GPUs miss, and the other CPU work."],
      ["io_workers", "IO workers", workers, "Threads that read the model, expert bundles and n-gram rows. Auto: as many as the CPU workers."],
      ["cpu_domains", "CPU domains", (it) => seg(it, [["numa", "NUMA nodes"], ["l3", "L3 caches"], ["one", "One"]]),
        "Groups the CPU experts and their RAM caches by NUMA node, by L3 cache (a Ryzen's CCDs), or as one."],
      ["direct_io", "Direct IO", toggle, "Reads the model and snapshot files past the OS file cache, so only Flashbang's own caches hold them in RAM."],
    ]],
    ["Prompt cache", "disk", [
      ["kv_dram_mib", "Snapshots in RAM", (it) => auto(it, { off: "0", vals: [256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536], now: true,
        cur: Math.round((st.stats?.caches?.snapshot_cap || 0) / MiB) || 4096, fmt: (n) => fmtBytes(n * MiB) }),
        "Recent streams' KV cache and state: a request that starts with a cached prefix resumes there instead of reading it again. Auto: a sixteenth of RAM, 1 to 16 GiB."],
      ["kv_min_tokens", "Snapshot streams from", (it) => auto(it, { off: "0", cur: 256, vals: [64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384], fmt: fmtTok }),
        "Streams shorter than this get no snapshot at their end; chat and code completion cache points are kept anyway. Auto: 256 tokens."],
      ["kv_disk_days", "Keep on disk", (it) => auto(it, { off: "0", cur: 7, vals: [1, 2, 3, 7, 14, 30, 60, 90, 180, 365], fmt: (n) => `${n} day${n > 1 ? "s" : ""}` }),
        "Snapshots also go to disk and are deleted after this long. Auto: a week."],
      ["kv_disk_gib", "Disk cache size", (it) => sizes(it, [4, 8, 16, 32, 64, 128, 256, 512, 1024], GiB),
        "Past this the oldest snapshots are deleted first.", () => val("kv_disk_days") !== "0"],
      ...(dirs && val("kv_disk_days") !== "0" ? [row(item("kv_dir"), "Disk cache folder", () => folder(val("kv_dir") || dirs.kv_dir, dirs.kv_default && !val("kv_dir"), async (dir) => {
        if (!dir && item("kv_dir").src === "file") await post("kv_dir", "");
        folders({ key: "kv_dir", dir });
      }), `${fmtBytes(dirs.kv_free)} free. One file per snapshot and per KV page, safe to delete at any time. Default: flashbang-kv in the temp folder.`)] : []),
    ]],
    ["Serving", "chat", [
      ["reasoning_budget", "Reasoning budget", reasoning,
        "The most of a reply's output limit the model may spend thinking; past it the thinking is closed, so the reply still answers. " +
        "Auto: 25% at low reasoning effort, 50% at medium, 75% at high (and without an effort). A request's reasoning_budget_tokens overrides it."],
      ["prefill_kernels", "Long prompts beside replies", (it) => seg(it, [["1", "Smooth replies"], ["2", "Balanced"], ["0", "Fast prompts"],
        ...(["0", "1", "2"].includes(it.value) ? [] : [[it.value, it.value]])]),
        "While a long prompt is read, whether the replies already running keep their pace or the prompt goes faster."],
    ]],
  ];

  function row(it, label, control, help) {
    const r = el("div", "setrow"), lab = el("div", "setl"), name = el("div", "setk", label);
    if (it.cls === "restart" || (it.cls === "drain" && dense())) {
      const b = el("span", "badge restart", "restart");
      b.title = "applies when the engine restarts";
      name.append(b);
    }
    if (it.src === "cli") {
      const b = el("span", "badge model", "command line");
      b.title = "this run's value comes from the command line; a change here replaces it";
      name.append(b);
    }
    lab.title = `${it.key} in flashbang.yaml: ${it.help}`;
    lab.append(name, el("div", "seth", help));
    const ctl = el("div", "setc");
    ctl.append(control(it));
    r.append(lab, ctl);
    return r;
  }

  function card(title, icon, rows) {
    const c = el("section", "card setcard"), hd = el("div", "card-h");
    hd.innerHTML = `<svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4" aria-hidden="true">${ICON[icon]}</svg>`;
    hd.append(el("h2", "", title));
    c.append(hd, ...rows);
    return c;
  }

  const label = (k) => [...MODEL(), ...IMAGE(), ...MORE(), ...SYSTEM()].flatMap((s) => s[2]).find((x) => x[0] === k)?.[1] ||
    { gpus: "GPUs", vram_limit_mib: "VRAM budget", expert_preload_all: "Experts in RAM", kv_dir: "Disk cache folder", worker_affinity: "CPU workers" }[k] || k;
  const waiting = () => [...new Set(cfg.restart.map(label))].join(", ");
  const shownValue = (v) => (v === "" || v === "-1" ? "Auto" : v);

  // the engine stopped (why, and the settings it last ran with), or restart settings waiting
  function banner() {
    const e = engine();
    if (e.status === "error") {
      const box = el("div", "set-stopped");
      box.append(el("div", "", `${e.label || "The engine"} stopped: ${e.error}`));
      const undo = Object.entries(e.undo || {});
      if (undo.length) {
        const changes = undo.map(([k, old]) => `${label(k)} ${shownValue(val(k) ?? "")} (was ${shownValue(old)})`);
        const line = el("div", "set-undo", `Changed since it last ran: ${changes.join(", ")}. `);
        const b = el("button", "", "Undo and restart");
        b.title = "Put back the settings it last ran with, then start it";
        b.onclick = () => restart(true);
        line.append(b);
        box.append(line);
      }
      const where = e.model && e.image ? "the Model or Diffusion page" : e.model ? "the Model page" : "the Diffusion page";
      box.append(el("div", "hint", `Change its settings on ${where} and press Restart engine, or load another model there.`));
      return [box];
    }
    return cfg.restart.length && (e.model || e.image) ? [el("div", "set-pending", `Saved, waiting for Restart engine: ${waiting()}`)] : [];
  }

  // settings without a control, where not at their default
  function outside(perModel, seen) {
    const rest = cfg.items.filter((it) => it.per_model === perModel && !seen.has(it.key) && !WITH.has(it.key) && it.value !== it.default);
    return rest.length ? [card("Set in the file", "more", rest.map((it) => row(it, it.key, () => {
      const box = el("div", "inline"), b = el("button", "", "Default");
      b.onclick = () => post(it.key, it.default);
      box.append(el("code", "set-folder", it.value), b);
      return box;
    }, it.help)))] : [];
  }

  function cards(sections, seen) {
    const out = [];
    for (const [title, icon, items] of sections) {
      const rows = [];
      for (const x of items) {
        if (x instanceof Node) { rows.push(x); continue; }
        const [key, name, control, help, when] = x, it = item(key);
        seen.add(key);
        if (it && (!when || when())) rows.push(row(it, name, control, help));
      }
      if (rows.length) out.push(card(title, icon, rows));
    }
    return out;
  }

  // what the engine made of the settings, in a line
  function summary() {
    const m = h(), [on, all] = resident();
    if (!m.ctx || !ready()) return "";
    return [`${m.gpus} GPU${m.gpus > 1 ? "s" : ""}`, `context ${tokens(m.ctx)}`, `${m.slots} streams`, `KV cache ${tokens(m.kv_pages * m.kv_page_tokens)} tokens, ${fmtBytes(m.kv_pages * m.kv_page_tokens * m.kv_token_bytes)}`,
      ...(all ? [on >= all ? "every expert on the GPUs" : `${Math.round(100 * on / all)}% of the experts on the GPUs`] : [])].join(" · ");
  }

  let drawn = "", more = false;
  function render() {
    if (!cfg || editing) return;
    const e = engine(), selected = !!(e.model || e.image) && e.status !== "unloaded", button = $("restart");
    button.hidden = !selected || (!cfg.restart.length && e.status !== "error");
    button.title = cfg.restart.length ? `Load the model again with the changed settings: ${waiting()}` : "Start the stopped engine again";
    const focus = document.activeElement?.getAttribute("aria-label");

    // the Model page and the Diffusion page, each with its kind of model loaded: what the engine runs, why it stopped or what
    // waits for a restart on top; the language model's settings under its list, the image model's under its own
    const head = $("model-head"), page = $("model-config"), drawHead = $("image-head"), draws = $("image-config");
    head.hidden = !selected || !e.model;
    drawHead.hidden = draws.hidden = !selected || !e.image;
    page.hidden = !selected || cfg.model !== e.model?.split("-")[0];   // (while it starts, the settings may still be the last one's)
    const loading = e.status === "loading" ? `loading: ${e.phase || "starting"}…` : "";
    for (const [box, sub] of [[head, loading || summary()], [drawHead, loading]]) {
      if (box.hidden) continue;
      const top = el("div", "card-h");
      top.append(el("h2", "", e.label), el("span", "sub", sub));
      box.replaceChildren(top, ...banner());
    }
    if (!page.hidden) {
      const basic = el("div", "setcols"), rest = el("div", "setcols"), box = el("details", "set-more"), seen = new Set(["gpus"]);
      basic.append(...cards(MODEL(), seen));
      rest.append(...cards(MORE(), seen), ...outside(true, seen));
      box.open = more;
      box.ontoggle = () => (more = box.open);
      box.append(el("summary", "", "More settings: scheduling, drafting, long context"), rest);
      page.replaceChildren(basic, box);
    }
    if (!draws.hidden) {
      const cols = el("div", "setcols");
      cols.append(...cards(IMAGE(), new Set()));
      draws.replaceChildren(cols);
    }

    // the Settings page: the machine's
    const seen = new Set(e.image ? IMAGE()[0][2].map(([key]) => key) : []), cols = [...(web ? [serverCard(), storageCard()] : []), ...cards(SYSTEM(), seen), ...outside(false, seen)];
    $("set-path").textContent = cfg.path.replace("\\\\?\\", "");
    $("set-banner").replaceChildren(...banner());
    $("set-groups").replaceChildren(...cols, $("set-interface"));
    $("set-command").replaceChildren(...(web ? [commandCard()] : []));
    if (focus) document.querySelector(`.page.on [aria-label="${CSS.escape(focus)}"]`)?.focus({ preventScroll: true });
  }

  // F_SYS: the header's button, the banners and the Model and Diffusion pages follow the engine's state
  function follow() {
    const e = engine(), now = JSON.stringify([e.status, e.phase, e.error, e.undo, e.model, e.image, st.helloOf, st.hello?.kv_pages, !!st.stats?.caches, gpus().length]);
    if (cfg && !editing && now !== drawn) { drawn = now; render(); }
  }

  server();
  return {
    set(j) {
      if (cfg && cfg.restart.length && !j.restart.length && !j.offline) say("The engine has the new settings");
      cfg = j;
      render();
    },
    show() {
      render();
      if (!editing) { server(); folders(); }
    },
    engine: follow,
    say,
  };
}
