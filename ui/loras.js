// The image model's LoRAs, on the Diffusion page under its packages: the files here for it (another image model's only while
// none runs), each with a switch, a strength, its trigger
// words and what Civitai says of it; under them Civitai's, only those for the model: the most downloaded ones, then what is
// searched for, as a list or with their pictures, with a button that downloads each. The front end keeps the set and gives it to the engine (/loras, fe/src/loras.rs). What
// comes from Civitai is shown as text and the few tags below, its pictures straight from its server.
import { st } from "./state.js";

const el = (tag, cls, text) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined && text !== null) e.textContent = text;
  return e;
};
const mb = (n) => (n >= 1e9 ? `${(n / 1e9).toFixed(1)} GB` : `${Math.max(1, Math.round(n / 1e6))} MB`);
const mib = (n) => (n >= 2 ** 30 ? `${(n / 2 ** 30).toFixed(1)} GiB` : `${Math.round(n / 2 ** 20)} MiB`);
const count = (n) => (n >= 1e4 ? `${Math.round(n / 1e3)}k` : `${n ?? 0}`);
const running = (job) => job?.state === "downloading" || job?.state === "verifying";
const list = (x) => (Array.isArray(x) ? x.filter((s) => typeof s === "string" && s.trim()) : []);
const EDITS = /\b(edits?|editing|inpaint(ing)?|outpaint(ing)?|img2img|image to image|removal|remover|extract(ion|or)?|try-?on|upscaler?|(this|the|input) (image|picture|photo))\b/i;   // what wants an input picture
const MOST = 2;   // the slider's strongest (the number beside it takes more)
const NSFW = "fb.lora-nsfw", THUMBS = "fb.lora-thumbs";

async function ask(url, body) {
  const r = await fetch(url, body && { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const j = await r.json();
  if (!r.ok) throw Error(j.error?.message || r.statusText);
  return j;
}

// a description (HTML from Civitai) as elements of ours: text, and the tags and links below with nothing else of theirs
const TAGS = { P: "p", BR: "br", B: "b", STRONG: "b", I: "i", EM: "i", UL: "ul", OL: "ol", LI: "li", CODE: "code", PRE: "pre", H1: "h4", H2: "h4", H3: "h4", H4: "h4", BLOCKQUOTE: "blockquote", HR: "hr" };
const DROP = new Set(["SCRIPT", "STYLE", "IFRAME", "OBJECT", "SVG", "MATH", "TEMPLATE", "NOSCRIPT", "FORM"]);

function prose(html, into) {
  const walk = (from, to, depth) => {
    for (const n of from.childNodes) {
      if (n.nodeType === Node.TEXT_NODE) to.append(n.data);
      else if (n.nodeType === Node.ELEMENT_NODE && !DROP.has(n.nodeName.toUpperCase()) && depth < 40) {
        let e = to;
        if (n.nodeName === "A" && /^https?:\/\//i.test(n.getAttribute("href") || "")) e = link(n.getAttribute("href"));
        else if (TAGS[n.nodeName]) e = el(TAGS[n.nodeName]);
        walk(n, e, depth + 1);
        if (e !== to) to.append(e);
      }
    }
  };
  walk(new DOMParser().parseFromString(String(html || ""), "text/html").body, into, 0);
  return into;
}

function link(url, text) {
  const a = el("a", "", text);
  a.href = url;
  a.target = "_blank";
  a.rel = "noopener noreferrer";
  return a;
}

function picture(url, ...others) {   // others: in its place if it does not load
  const i = el("img");
  i.referrerPolicy = "no-referrer";
  i.loading = "lazy";
  i.alt = "";
  i.src = url;
  i.onerror = () => (others.length ? (i.src = others.shift()) : i.remove());
  return i;
}

const button = (text, act, cls) => {
  const b = el("button", cls, text);
  b.type = "button";
  b.onclick = act;
  return b;
};

function flag(on, label, act) {
  const b = button("", act, "switch" + (on ? " on" : ""));
  b.setAttribute("role", "switch");
  b.setAttribute("aria-checked", String(on));
  b.setAttribute("aria-label", label);
  return b;
}

// trigger words: a click copies one
function words(all) {
  const box = el("div", "lora-words");
  for (const word of list(all).slice(0, 12)) {
    const b = button(word.length > 60 ? `${word.slice(0, 60)}…` : word, async () => {
      await navigator.clipboard.writeText(word);
      b.classList.add("copied");
      setTimeout(() => b.classList.remove("copied"), 900);
    });
    b.title = `A trigger word: the prompt needs it. Click to copy.\n${word}`;
    box.append(b);
  }
  return box;
}

// what Civitai says of a version and its model
function about(m, v, bare) {   // bare: without the trigger words
  const box = el("div", "lora-about"), shots = el("div", "lora-shots");
  for (const url of list(v.pictures)) shots.append(picture(url));
  if (shots.childElementCount) box.append(shots);
  const facts = [v.base, m.creator && `by ${m.creator}`, `${count(v.downloads)} downloads`, v.size && mb(v.size)].filter(Boolean);
  const line = el("div", "lora-facts", facts.join(" · ") + " · ");
  line.append(link(`https://civitai.com/models/${+m.id}?modelVersionId=${+v.id}`, "on Civitai"));
  box.append(line);
  if (!bare && list(v.words).length) box.append(words(v.words));
  const text = prose(m.about, el("div", "lora-prose"));
  if (v.about) prose(v.about, text);
  if (text.textContent.trim()) box.append(text);
  if (list(m.tags).length) box.append(el("div", "lora-tags", list(m.tags).join(", ")));
  return box;
}

export function lorasView(host) {
  let data = null, drawn = "", asked = 0, busy = false, held = false, problem = "";
  const open = new Map();   // the files whose description shows -> it (null: on its way)
  const here = el("div", "card"), shop = el("div", "card");
  host.append(here, shop);
  here.addEventListener("pointerdown", () => (held = true));   // a redraw replaces the sliders and buttons: not under the pointer
  window.addEventListener("pointerup", () => { if (held) { held = false; setTimeout(draw); } });

  const nsfw = () => localStorage.getItem(NSFW) === "1";
  const keep = (key, on) => (on ? localStorage.setItem(key, "1") : localStorage.removeItem(key));

  async function act(body, says) {   // says: where an error is told (else in the list's card)
    let why = "";
    try { data = await ask("/loras", body); } catch (e) { why = e.message; }
    if (says) says.textContent = why;
    else problem = why;
    draw();
    return !why;
  }

  // ---- the files here

  function row(f) {
    const r = el("div", "lora" + (f.on ? " on" : "") + (f.why ? " no" : "")), name = el("div", "lora-name"), id = `lora-${f.file}`;
    const label = f.title || (f.info?.name ? `${f.info.name}${f.info.label ? ` · ${f.info.label}` : ""}` : f.name);   // a turbo LoRA's own name first
    const toggle = flag(f.on, `Use ${label}`, () => act({ action: "set", file: f.file, on: !f.on }));
    toggle.disabled = !!f.why;
    toggle.id = `${id}-on`;
    const more = button(label, () => show(f.file), "lora-more");
    more.id = `${id}-more`;
    more.title = f.file;
    more.setAttribute("aria-expanded", String(open.has(f.file)));
    name.append(more);
    if (f.why) name.append(el("span", "lora-why", f.why));
    else if (f.steps) name.append(el("span", "lora-why", `Turbo: while it is on, ${f.steps} steps a picture without guidance`));
    else if (list(f.info?.words).length) name.append(words(f.info.words));

    const mix = el("div", "lora-mix"), slider = el("input"), number = el("input");
    if (!f.why) {
      const set = (v) => act({ action: "set", file: f.file, strength: v });
      Object.assign(slider, { type: "range", min: 0, max: MOST, step: 0.05, value: f.strength, id: `${id}-slider` });
      Object.assign(number, { type: "number", min: -10, max: 10, step: 0.05, value: +f.strength.toFixed(3), id: `${id}-number` });
      slider.setAttribute("aria-label", `Strength of ${label}`);
      number.setAttribute("aria-label", `Strength of ${label}, as a number`);
      slider.title = number.title = `How strongly it changes the picture. ${f.usual} is where this one starts; a double click goes back there.`;
      slider.oninput = () => (number.value = slider.value);
      slider.onchange = () => set(+slider.value);
      slider.ondblclick = () => set(null);
      number.onchange = () => set(number.value === "" ? null : Math.max(-10, Math.min(10, +number.value)));
      mix.append(slider, number);
    }
    const gone = button("Delete", () => confirm(`Delete ${f.file}?`) && act({ action: "delete", file: f.file }), "lora-gone");
    gone.setAttribute("aria-label", `Delete ${label}`);
    r.append(toggle, name, mix, gone);
    if (open.has(f.file)) r.append(details(f));
    return r;
  }

  function details(f) {
    const box = el("div", "lora-open"), known = open.get(f.file);
    if (known) box.append(about(known, known.versions[0], true));
    else if (f.info) box.append(el("div", "hint", "Reading…"));
    box.append(el("div", "lora-facts", `${f.file} · ${mb(f.size)}`));
    if (!f.info)
      box.append(button("Look it up on Civitai", async (e) => {
        e.target.disabled = true;
        e.target.textContent = "Looking…";
        if (await act({ action: "look_up", file: f.file })) read(f.file);
      }, "lora-look"));
    return box;
  }

  async function read(file) {
    try {
      const known = await ask(`/loras/about?file=${encodeURIComponent(file)}&nsfw=${nsfw()}`);
      if (open.has(file)) open.set(file, known);
    } catch { /* nothing is known of it */ }
    draw();
  }

  function show(file) {
    if (open.delete(file)) return draw();
    open.set(file, null);
    draw();
    if (data.files.find((f) => f.file === file)?.info) read(file);
  }

  function progress(job, stop) {
    const r = el("div", "lora-load"), bar = el("div", "mdl-bar"), fill = el("i"), f = job.total ? Math.min(1, job.done / job.total) : 0;
    fill.style.width = `${(100 * f).toFixed(1)}%`;
    bar.classList.toggle("check", job.state === "verifying");
    bar.append(fill);
    r.append(el("span", "", job.name), bar, el("span", "mdl-ptext", job.state === "verifying" ? "checking" : `${mb(job.done)} of ${mb(job.total)}`), button("Cancel", stop));
    return r;
  }

  // the set's line: how many, their memory, and what keeps them from the pictures
  function state(on) {
    const engine = st.sys?.engine, e = data.engine, box = el("div");
    if (!engine?.image) {
      if (on) box.append(el("div", "hint", "They start with the image model."));
    } else if (e?.error && on) {
      const over = e.bytes > e.room;
      const w = el("div", "lora-room", over ? `These LoRAs take ${mib(e.bytes)} of VRAM, the image model left ${mib(e.room)} for them, so pictures have the ones before. ` : `Not in use: ${e.error}. `);
      if (over) w.append(button("Restart engine with them", () => ask("/restart", {}).catch((x) => { problem = x.message; draw(); }), "on"));
      box.append(w);
    }
    return box;
  }

  function draw() {
    if (!data || held) return;
    const engine = st.sys?.engine, key = JSON.stringify([data, problem, [...open], engine?.image, engine?.status]);
    if (key === drawn) return;
    drawn = key;
    const focus = here.contains(document.activeElement) ? document.activeElement.id : "";
    const im = engine?.image?.split("-")[0], files = data.files.filter((f) => !im || !f.model || f.model === im);
    const on = files.filter((f) => f.on).length, h = el("div", "card-h"), loads = Object.entries(data.downloads).filter(([, job]) => running(job));
    const taken = on && engine?.image && data.engine && !data.engine.error ? ` · ${mib(data.engine.bytes)} of the ${mib(data.engine.room)} there is for them` : "";
    h.append(el("h2", "", "LoRAs"), el("span", "sub", `${on} of ${files.length} in use${taken}`));
    here.replaceChildren(h, el("div", "mdl-lead", "Add-ons that teach the image model a style, a character or a thing. Use one or mix several; the next picture has them."));
    if (problem) here.append(el("div", "mdl-err", problem));
    here.append(state(on), ...files.map(row), ...loads.map(([version, job]) => progress(job, () => act({ action: "cancel", version: +version }))));
    here.hidden = !files.length && !loads.length;
    if (focus) document.getElementById(focus)?.focus({ preventScroll: true });
    finds.forEach((f) => f.state());
    keyBox();
  }

  // ---- Civitai's

  const words0 = el("input"), results = el("div", "lora-finds"), note = el("div", "hint"), more = button("More", () => search(true)), account = el("div", "lora-key");
  const view = el("div", "seg"), tame = el("label", "lora-nsfw");
  let finds = [], cursor = null, turn = 0, query = null;   // the models found; where the next page starts; the search shown
  const seen = new Set();

  function head() {
    const h = el("div", "card-h"), form = el("form", "lora-search");
    h.append(el("h2", "", "Get LoRAs"), el("span", "sub", "from Civitai, only those for FLUX 3 Klein, the most downloaded first"));
    Object.assign(words0, { type: "search", placeholder: "Keywords", maxLength: 200 });
    words0.setAttribute("aria-label", "Search Civitai for LoRAs");
    form.onsubmit = (e) => { e.preventDefault(); search(); };
    const go = el("button", "on", "Search");
    for (const [name, thumbs] of [["List", false], ["Thumbnails", true]]) {
      const b = button(name, () => { keep(THUMBS, thumbs); look(); });
      b.dataset.thumbs = thumbs ? "1" : "";
      view.append(b);
    }
    const adult = flag(nsfw(), "Show NSFW LoRAs", () => {
      keep(NSFW, !nsfw());
      adult.classList.toggle("on", nsfw());
      adult.setAttribute("aria-checked", String(nsfw()));
      for (const file of open.keys()) read(file);
      if (query !== null) search();
    });
    tame.append(adult, "NSFW");
    form.append(words0, go, view, tame);
    more.hidden = true;
    shop.append(h, form, account, note, results, more);
    look();
  }

  function look() {
    const thumbs = localStorage.getItem(THUMBS) === "1";
    for (const b of view.children) b.classList.toggle("on", !!b.dataset.thumbs === thumbs);
    results.classList.toggle("thumbs", thumbs);
  }

  async function search(next) {
    const mine = ++turn;
    if (!next) {
      query = words0.value.trim();
      cursor = null;
      seen.clear();
      finds = [];
      results.replaceChildren();
    }
    note.className = "hint";
    note.textContent = "Searching…";
    more.hidden = true;
    try {
      const found = await ask(`/loras/search?${new URLSearchParams({ q: query, nsfw: nsfw(), cursor: cursor || "" })}`);
      if (mine !== turn) return;
      for (const m of found.items)
        if (!seen.has(m.id)) {
          seen.add(m.id);
          const f = find(m);
          finds.push(f);
          results.append(f.box);
        }
      cursor = found.next;
      more.hidden = !cursor;
      note.textContent = finds.length ? "" : cursor ? "Nothing on this page." : "Nothing found.";
    } catch (e) {
      if (mine !== turn) return;
      note.className = "mdl-err";
      note.textContent = e.message;
    }
  }

  // a model found: its name and facts, a button that gets it, and behind its name what it says
  function find(m) {
    const box = el("div", "lora-find"), top = el("div", "lora-ft"), side = el("div", "lora-get"), err = el("div", "mdl-err");
    let v = m.versions[0], body = null, was = "";
    const title = button(m.name, () => {
      if (body) { body.remove(); body = null; } else box.append((body = about(m, v)));
      box.classList.toggle("open", !!body);
      title.setAttribute("aria-expanded", String(!!body));
    }, "lora-more");
    title.setAttribute("aria-expanded", "false");
    const shot = el("div", "lora-shot"), facts = el("div", "lora-facts");
    const fill = () => {
      const shots = [...list(v.pictures), ...list(m.pictures)];
      shot.replaceChildren(shots.length ? picture(...shots) : el("span", "", nsfw() ? "no picture" : "no picture for everyone"));
      facts.textContent = [m.creator && `by ${m.creator}`, `${count(m.downloads)} downloads`, v.size && mb(v.size)].filter(Boolean).join(" · ");
      if ([m.name, ...list(m.tags), ...list(v.words)].some((s) => EDITS.test(s))) {
        const s = el("span", "lora-edit", "edits pictures");
        s.title = "It seems made to change a picture you give it, which Flashbang does not do: it may do nothing here.";
        facts.append(" ", s);
      }
      if (body) { const now = about(m, v); body.replaceWith(now); body = now; }
    };
    shot.onclick = () => title.click();
    const name = el("div", "lora-name");
    name.append(title, facts, err);
    if (m.versions.length > 1) {
      const pick = el("select");
      pick.setAttribute("aria-label", `Version of ${m.name}`);
      m.versions.forEach((x, i) => pick.append(new Option(x.name, i)));
      pick.onchange = () => { v = m.versions[+pick.value]; was = ""; fill(); state(); };
      name.append(pick);
    }

    const state = () => {
      const job = data?.downloads[v.id], have = data?.files.some((f) => f.info?.version === v.id), now = JSON.stringify([have, job?.state, running(job) && job.done]);
      if (now === was) return;
      was = now;
      if (have) return side.replaceChildren(el("span", "lora-have", "installed"));
      if (running(job)) return side.replaceChildren(el("span", "mdl-ptext", job.state === "verifying" ? "checking" : `${Math.floor(100 * job.done / Math.max(1, job.total))}%`));
      if (job && !["done", "cancelled"].includes(job.state)) err.textContent = `The download stopped: ${job.state}`;
      const get = button("Download", async () => {
        err.textContent = "";
        get.disabled = true;
        await act({ action: "download", model: m.id, version: v.id }, err);
        get.disabled = false;
      });
      side.replaceChildren(get);
    };
    top.append(shot, name, side);
    box.append(top);
    fill();
    state();
    return { box, state };
  }

  // a key of the user's Civitai account, for what its creators give only to members
  function keyBox() {
    const has = data.key;
    if (account.dataset.has === String(has)) return;
    account.dataset.has = String(has);
    const err = el("div", "mdl-err");
    if (has) {
      account.replaceChildren(el("span", "", "Downloads use your Civitai API key."), button("Forget it", () => act({ action: "key", key: "" }, err)), err);
      return;
    }
    const form = el("form"), box = el("input"), text = el("span", "", "Many creators let only Civitai's members download. With a free account, ");
    text.append(link("https://civitai.com/user/account", "make an API key"), " and paste it here; it stays on this PC (desktop.json) and goes only to Civitai.");
    Object.assign(box, { type: "password", autocomplete: "off", placeholder: "Civitai API key", maxLength: 200 });
    box.setAttribute("aria-label", "Civitai API key");
    form.onsubmit = (e) => { e.preventDefault(); if (box.value.trim()) act({ action: "key", key: box.value }, err); };
    form.append(box, el("button", "", "Save"));
    account.replaceChildren(text, form, err);
  }

  head();

  // asked again every second, and at once when something changed
  async function render(now) {
    const there = (st.sys?.engine?.models || []).some((m) => m.image && m.available);
    host.hidden = !there && !data?.files.length;
    if (busy || (!now && performance.now() - asked < 1000)) return draw();
    busy = true;
    asked = performance.now();
    try { const j = await ask("/loras"); if (!held) data = j; } catch { /* the front end is restarting */ }
    busy = false;
    draw();
  }

  // the most downloaded ones, once, when an image model is here
  function start() {
    if (query === null && (st.sys?.engine?.models || []).some((m) => m.image && m.available)) search();
  }

  return { render, start, loaded: () => render(true) };
}
