// Model page: the language models; Diffusion page: the image models (with none in the catalog, it says so). Each list a row
// per model with a cell per package (quant: its size, whether it fits this machine, installed, loaded or downloading; pink
// where an older release's is installed), and its selected package's details and actions beside it (download with progress,
// cancel, resume, update, load / unload / delete; a click on a cell pulses the one it asks for next), from the front end's
// /catalog. A language model and an image model can be loaded together. The loaded models' settings under their lists:
// settings.js; the image model's LoRAs: loras.js
import { st } from "./state.js";

const ABOUT = {   // a model's tagline and its description
  qfn: ["125B MoE · 6B active", "125B hybrid MoE, 6B active per token. Experts that miss VRAM run on the CPU from RAM, so RAM plus VRAM sets its speed."],
  "27b": ["dense 27B", "Dense 27B: its weights must fit in VRAM."],
  "9b": ["dense 9B", "Dense 9B: its weights must fit in VRAM."],
  dsf: ["552B MoE · Engram", "552B MoE with 197B of Engram n-gram tables. Experts that miss VRAM run on the CPU from a DRAM cache in front of the package, so RAM plus VRAM, then the drive, sets its speed."],
  ink: ["26B looped MoE · 3B active", "26B MoE whose middle 12 layers run three times a token, 3B active per token, natively NVFP4. Every expert must be on the GPUs, so its weights must fit in VRAM."],
  "35b": ["35B MoE · 3B active", "35B hybrid MoE, 3B active per token, with a 20B n-gram table read from the drive and RAM. Experts that miss VRAM run on the CPU from RAM, as Flash Next's do, so RAM plus VRAM sets its speed."],
  flux3k: ["9B image model", "Draws pictures from a prompt of up to about 700 words, in 4 to 16 steps: for the images API, and for the language model on the Chat page when both are loaded. It takes about 5 GiB of VRAM (Q4) from one GPU."],
  moss: ["5B image model · 9B text encoder", "Draws pictures from a prompt of up to about 750 words, in 4 steps with the turbo LoRA the app downloads with it (about 2.4 s for 1024 x 1024 on an RTX 4090; 28 with guidance without it): for the images API, and for the language model on the Chat page when both are loaded. Its text encoder is Qwen 3.5 9B, so beside the 9B it paints that model's state in Residual view as it is. It takes about 5 GiB of VRAM (Q4) from one GPU, and its text encoder 4 GiB of RAM."],
  glm: ["320B MoE · 18B active", "320B hybrid MoE, 18B active per token. Experts that miss VRAM run on the CPU from RAM, so RAM plus VRAM sets its speed."],
  m5n: ["95B MoE · 7B active", "95B hybrid MoE, 7B active per token. Experts that miss VRAM run on the CPU from RAM, so RAM plus VRAM sets its speed."],
};

const el = (tag, text, cls) => {
  const e = document.createElement(tag);
  if (text !== undefined) e.textContent = text;
  if (cls) e.className = cls;
  return e;
};
const gb = (n) => `${(n / 1e9).toFixed(n < 10e9 ? 1 : 0)} GB`;   // files, as the Hub counts them
const gib = (n) => `${Math.round(n / 2 ** 30)} GiB`;               // memory
const eta = (s) => (s >= 3600 ? `${Math.floor(s / 3600)} h ${Math.round((s % 3600) / 60)} min` : s >= 60 ? `${Math.round(s / 60)} min` : `${Math.round(s)} s`);
const post = async (url, body) => {
  const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const j = await r.json();
  if (!r.ok) throw Error(j.error?.message || j.error || r.statusText);
  return j;
};
const running = (p) => p.job?.state === "downloading" || p.job?.state === "verifying";
const failed = (p) => p.job && !["downloading", "verifying", "done", "cancelled"].includes(p.job.state);
const again = (p) => p.partial || p.job?.state === "cancelled";   // a download to resume
const shown = (p) => p.published || p.installed || again(p) || !!p.job;
const PULSE = 2700;   // ms the next action pulses after a click on a cell (three beats)
const fitText = (p) => (p.fits ? (p.moe ? "fits in RAM + VRAM" : "fits in VRAM") : p.moe ? "larger than RAM + VRAM: slower" : "too large for VRAM");

export function modelsView(...hosts) {   // the language models' section and the image models' (each on its page): a place for the list, one for the details
  let data = null, busy = false, drawn = "", held = false;
  let message = "", where = 0;   // an action's error, and the list it is shown in
  const sel = [null, null], picked = [false, false];   // the selected package of each list, and whether a click chose it
  let pulse = null;   // [the package last clicked, when]

  // a redraw replaces the buttons: not between a press and its release, which would lose the click
  for (const host of hosts) host.addEventListener("pointerdown", () => (held = true));
  window.addEventListener("pointerup", () => { if (held) { held = false; setTimeout(draw); } });

  async function act(fn, list) {
    message = "";
    where = list;
    try { const j = await fn(); if (j?.packages) data = j; } catch (e) { message = e.message; }
    draw();
    refresh();
  }

  async function refresh() {
    if (busy) return;
    busy = true;
    try { const r = await fetch("/catalog"); if (r.ok) data = await r.json(); } catch { /* the front end is restarting */ }
    busy = false;
    draw();
  }

  function bar(job, mini) {
    const b = el("div", undefined, "mdl-bar" + (mini ? " mini" : "")), fill = el("i");
    fill.style.width = `${(100 * (job.total ? Math.min(1, job.done / job.total) : 0)).toFixed(1)}%`;
    b.classList.toggle("check", job.state === "verifying");
    b.append(fill);
    return b;
  }

  function progress(job) {
    const box = el("div", undefined, "mdl-progress"), f = job.total ? Math.min(1, job.done / job.total) : 0;
    const left = job.rate > 0 ? ` · ${eta((job.total - job.done) / job.rate)} left` : "";
    const text = job.state === "verifying" ? `checking the download · ${(100 * f).toFixed(0)}%`
      : `${gb(job.done)} of ${gb(job.total)} · ${(job.rate / 1e6).toFixed(0)} MB/s${left}`;
    box.append(bar(job), el("div", text, "mdl-ptext"));
    return box;
  }

  function button(label, fn, primary, list = 0) {
    const b = el("button", label);
    b.id = `mdl-act-${list}-${label}`;   // a redraw gives the focus back by it
    if (primary) b.className = "on";
    b.onclick = () => act(fn, list);
    return b;
  }

  // the cell's second line: loaded, a download's progress, installed, or what is left to do
  function state(p) {
    const s = el("div", undefined, "mdl-cs"), engine = st.sys?.engine;
    if (p.loaded && engine?.status === "error") {
      s.classList.add("err");
      s.textContent = "stopped";
    } else if (p.loaded) {
      s.classList.add("live");
      s.textContent = engine?.status === "loading" ? "loading…" : "loaded";
    } else if (running(p)) {
      const f = p.job.total ? p.job.done / p.job.total : 0;
      s.append(bar(p.job, true), el("span", p.job.state === "verifying" ? "check" : `${Math.floor(100 * f)}%`));
    } else if (p.outdated) {
      s.classList.add("old");
      s.textContent = "update";
    } else if (p.installed) {
      s.classList.add("on");
      s.textContent = "installed";
    } else if (failed(p)) {
      s.classList.add("err");
      s.textContent = "stopped";
    } else if (again(p)) {
      s.classList.add("part");
      s.textContent = "partial";
    } else s.textContent = p.published ? "available" : "not published";
    return s;
  }

  function cell(p) {
    const list = +p.image, on = p.key === sel[list];
    const c = el("button", undefined, "mdl-cell" + (p.installed ? " have" : "") + (p.loaded ? " live" : "") + (p.outdated ? " old" : "") + (on ? " sel" : ""));
    c.id = `mdl-${p.key}`;
    c.setAttribute("aria-pressed", String(on));
    c.title = `${p.name}${p.fits == null ? "" : ": " + fitText(p)}${p.recommended ? " · recommended" : ""}${p.outdated ? " · a newer release is available" : ""}`;
    const top = el("div", undefined, "mdl-ct");
    top.append(el("b", p.quant));
    if (p.recommended) top.append(el("span", "★", "mdl-star"));
    top.append(el("span", p.size ? gb(p.size) : "—", "mdl-sz" + (p.fits == null ? "" : p.fits ? " ok" : " no")));   // its color: the fit
    c.append(top, state(p));
    c.onclick = () => { sel[list] = p.key; picked[list] = true; pulse = [p.key, performance.now()]; draw(); };
    return c;
  }

  // the quants a list of models ([id, packages]) comes in
  const quantsOf = (list) => [...new Set(data.packages.map((p) => p.quant))].filter((q) => list.some(([, packages]) => packages.some((p) => p.quant === q && shown(p))));

  // a row per model, with a column per quant of the list's
  function table(list) {
    const rows = el("div", undefined, "mdl-models"), quants = quantsOf(list);
    rows.style.setProperty("--quants", quants.length);
    for (const [id, packages] of list) {
      const row = el("div", undefined, "mdl-model"), name = el("div", undefined, "mdl-name"), cells = el("div", undefined, "mdl-cells");
      name.append(el("b", packages[0].model_name), el("span", ABOUT[id]?.[0] || ""));
      name.title = ABOUT[id]?.[1] || "";
      for (const q of quants) {
        const p = packages.find((x) => x.quant === q);
        cells.append(p && shown(p) ? cell(p) : el("div"));
      }
      row.append(name, cells);
      rows.append(row);
    }
    return rows;
  }

  function language(list) {
    const card = el("div", undefined, "card"), h = el("div", undefined, "card-h");
    const rec = data.packages.find((p) => p.recommended);
    h.append(el("h2", "Language model"), el("span", `this PC: ${gib(data.ram)} RAM · ${gib(data.vram)} VRAM`, "sub"));
    card.append(h, el("div", rec ? `Recommended to start with: ${rec.name}, the largest Qwen3.8 Flash Next package that runs at full speed here.`
      : "No package of Qwen3.8 Flash Next is in the catalog.", "mdl-lead"));
    if (data.update) {   // a newer release: its installer replaces the program and starts it again
      const u = el("div", `Flashbang ${data.update} is available (this is ${data.version}). Updating restarts the app; models and settings stay.`, "mdl-update");
      u.append(button("Update", () => post("/update", {}), true));
      card.append(u);
    }
    if (message && !where) card.append(el("div", message, "mdl-err"));
    const legend = el("div", undefined, "mdl-legend"), old = data.packages.some((p) => p.outdated);
    for (const [mark, text] of [...(old ? [[el("span", undefined, "mdl-swatch old"), "a newer release to download"]] : []), [el("span", "GB", "mdl-sz ok"), "runs at full speed here"], [el("span", "GB", "mdl-sz no"), "slower here, or too large"],
      [el("span", "★", "mdl-star"), "recommended"], [el("span", undefined, "mdl-swatch have"), "installed"], [el("span", undefined, "mdl-swatch"), "on the Hub"]]) {
      const s = el("span");
      s.append(mark, text);
      legend.append(s);
    }
    card.append(table(list), legend);
    return card;
  }

  function images(list) {
    const card = el("div", undefined, "card"), h = el("div", undefined, "card-h");
    h.append(el("h2", "Image generation"), el("span", `this PC: ${gib(data.ram)} RAM · ${gib(data.vram)} VRAM`, "sub"));
    card.append(h, el("div", list.length ? "Runs beside the language model, which can then draw in the chat, or alone." : "No image model is in the catalog.", "mdl-lead"));
    if (message && where) card.append(el("div", message, "mdl-err"));
    if (list.length) card.append(table(list));
    return card;
  }

  // the selected package: what it is, whether it fits, its state, and what can be done with it
  function detail(p) {
    const card = el("div", undefined, "card mdl-detail"), h = el("div", undefined, "card-h");
    h.append(el("h2", p.name));
    const stopped = p.loaded && st.sys?.engine?.status === "error";   // selected, but its engine stopped
    if (stopped) h.append(el("span", "stopped", "mdl-badge"));
    else if (p.loaded) h.append(el("span", st.sys?.engine?.status === "loading" ? "loading" : "loaded", "mdl-badge live"));
    else if (p.installed) h.append(el("span", "installed", "mdl-badge"));
    if (p.outdated) h.append(el("span", "update available", "mdl-badge old"));
    if (p.recommended) h.append(el("span", "recommended", "mdl-tag"));
    card.append(h, el("div", ABOUT[p.model]?.[1] || "", "mdl-about"));
    const facts = el("div", undefined, "mdl-facts");
    const fact = (k, v, cls) => facts.append(el("span", k, "k"), el("span", v, "v" + (cls ? " " + cls : "")));
    fact("size", p.size ? gb(p.size) : "—");
    if (p.fits != null) fact("this PC", fitText(p), "mdl-fit " + (p.fits ? "ok" : "no"));
    if (p.core) fact("weights", `${gb(p.core)} to hold in ${p.moe ? "RAM + VRAM" : "VRAM"}`);
    if (p.source) fact("source", p.source);
    if (p.file) fact("file", p.file);
    card.append(facts);

    const acts = el("div", undefined, "mdl-acts"), notes = [], act = (label, fn, primary) => button(label, fn, primary, +p.image);
    const loaded = data.packages.filter((x) => x.loaded && x !== p), same = loaded.find((x) => x.image === p.image), beside = loaded.find((x) => x.image !== p.image);
    const load = () => post("/engine", { [p.image ? "image" : "model"]: p.key }), unload = () => post("/engine", { [p.image ? "image" : "model"]: null });
    const catalog = (action) => () => post("/catalog", { action, key: p.key }), download = catalog("download"), cancel = catalog("cancel"), discard = catalog("discard");
    if (running(p)) card.append(progress(p.job));
    if (stopped) {
      acts.append(act("Load again", load, true), act("Unload", unload));
    } else if (p.loaded) {
      acts.append(act("Unload", unload));
      if (p.replaced) acts.append(act("Switch to the update", () => post("/restart", {}), true));
    } else if (p.installed) {
      acts.append(act("Load", load, true),
        act("Delete", () => confirm(`Delete ${p.file}?`) && post("/catalog", { action: "delete", key: p.key })));
      if (same) notes.push(el("div", `Loading it unloads ${same.name}.`, "hint"));
    } else if (running(p)) {
      acts.append(act("Cancel", cancel));
    } else if (!p.published) {
      notes.push(el("div", "Not published yet.", "hint"));
    } else {
      if (failed(p)) notes.push(el("div", `The download stopped: ${p.job.state}`, "mdl-err"));
      acts.append(act(again(p) ? "Resume" : "Download", download, p.recommended || again(p)));
      if (again(p)) acts.append(act("Discard", discard));
      else if (p.size && data.free < p.size) notes.push(el("div", `It needs ${gb(p.size)} free; the models folder has ${gb(data.free)}.`, "warn"));
    }
    if (p.outdated) {   // it runs as it did until its update is here
      const update = running(p) ? act("Cancel update", cancel) : act(again(p) ? "Resume update" : "Update", download);
      update.className = "old";
      acts.children[0].after(update);
      if (again(p)) acts.children[1].after(act("Discard update", discard));
      const u = el("div", undefined, "mdl-old");
      u.append(el("b", `${p.release} is out.`), ` Update downloads it (${gb(p.new_size)}) and then removes this older package. Until it is here, this one works as before.`);
      notes.push(u);
      if (failed(p)) notes.push(el("div", `The update stopped: ${p.job.state}`, "mdl-err"));
      else if (!running(p) && !again(p) && data.free < p.new_size) notes.push(el("div", `The update needs ${gb(p.new_size)} free beside this package; the models folder has ${gb(data.free)}.`, "warn"));
    }
    if (p.replaced) notes.push(el("div", `${p.release} is downloaded; the older package is still the one running. Switching loads the new one and removes the old.`, "mdl-old"));
    if (beside && (p.loaded || p.installed)) notes.push(el("div", `${p.loaded ? "Unloading" : "Loading"} it starts ${beside.name} again: the engine divides the memory between the two.`, "hint"));
    card.append(...notes);
    const go = acts.firstChild, since = pulse?.[0] === p.key ? performance.now() - pulse[1] : PULSE;   // what the click asks for next
    if (go && !p.loaded && !running(p) && since < PULSE) {
      go.classList.add("pulse");
      go.style.animationDelay = `${-since}ms`;   // a redraw carries on where it was
    }
    if (acts.childElementCount) card.append(acts);
    return card;
  }

  function draw() {
    if (!data) {
      for (const host of hosts) host.querySelector(".mdl-list").replaceChildren(el("div", "Reading the model catalog…", "card"));
      return;
    }
    // until one is picked: the loaded package, a download, the recommended one, an installed one
    const lists = [false, true].map((image) => data.packages.filter((p) => p.image === image && shown(p)));
    lists.forEach((list, i) => {
      if (!picked[i] || !list.some((p) => p.key === sel[i]))
        sel[i] = (list.find((p) => p.loaded) || list.find(running) || list.find((p) => p.recommended) || list.find((p) => p.installed) || list[0])?.key;
    });
    const key = JSON.stringify([data, sel, pulse, message, st.sys?.engine?.status, st.sys?.engine?.error]);
    if (held || key === drawn) return;
    drawn = key;
    const groups = new Map();
    for (const p of data.packages) {
      if (!groups.has(p.model)) groups.set(p.model, []);
      groups.get(p.model).push(p);
    }
    const list = [...groups].filter(([, packages]) => packages.some(shown)), draws = list.filter(([, packages]) => packages[0].image), talks = list.filter((x) => !draws.includes(x));
    const focus = hosts.some((host) => host.contains(document.activeElement)) ? document.activeElement.id : "";
    [language(talks), images(draws)].forEach((card, i) => {
      const p = lists[i].find((x) => x.key === sel[i]);
      hosts[i].querySelector(".mdl-list").replaceChildren(card);
      hosts[i].querySelector(".mdl-details").replaceChildren(...(p ? [detail(p)] : []));
    });
    if (focus) document.getElementById(focus)?.focus({ preventScroll: true });
  }

  return { render: refresh };
}
