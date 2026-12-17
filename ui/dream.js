// Residual view, an experiment: pictures of the language model's internal state while it replies (the dream settings; F_DRAW
// frames with `dream`, the stream's id). With a projection loaded (the hello's dream) the newest on a Dashboard card beside its
// controls, or across the card above them (expanded), rolled up until someone opens it; a click opens it over the page, where
// it stays while newer ones come and the arrows lead through the last KEEP, until Clear. With the 9B, 27B, 35B or Flash Next
// beside FLUX 3 Image Klein or MOSS-Image, or Mistral 5 Nano beside FLUX 3 Image Klein, through the projection for the pair
// (residual-view-<model>-<image model>), or the 9B and MOSS-Image without one (its text encoder is the 9B): until they are
// there, the status panel's section says what else is missing, and downloads the projection if the catalog has it.
import { st } from "./state.js";

const KEEP = 100;

const el = (tag, cls, text) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
};

const EXPERIMENT = "EXPERIMENTAL";
const FADE = 600;   // ms, the longest

const send = (url, body) => fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
const post = (values) => send("/settings", values);

// the controls: key, name, what it does, then a choice's [value, name] .., a slider's range (from, to: between it and the
// setting) or neither, a switch's
const CONTROLS = [
  { key: "dream", name: "Update", help: "New pictures while the model replies. Off: the last one stays" },
  { key: "dream_mode", name: "Mode", help: "Snapshots: a new picture each time. Blended: each is painted on the one before, so one picture goes on changing; when it stops changing, one from noise alone starts it again",
    choices: [["snapshots", "Snapshots"], ["blended", "Blended"]] },
  { key: "dream_noise", name: "Change", help: "Blended: how much of a picture is new. 1 keeps the most of the one before",
    range: [1, 10, 1], from: (s) => Math.max(1, Math.min(10, Math.round((s - 78) / 2))), to: (v) => 78 + 2 * v, fmt: (v) => v, only: "blended" },   // 80 to 98% noise
  { key: "dream_steps", name: "Steps", help: "Denoising steps a picture: fewer come faster. MOSS-Image needs 8 or more, and with its turbo LoRA on takes the LoRA's 4", range: [1, 16, 1], fmt: (v) => v },
  { key: "dream_seed", name: "Seed", help: "Snapshots: of the noise a picture starts from: new for each, or the same for all of a stream's, so that only the model's state changes them. Blended pictures take new noise each",
    choices: [["new", "New"], ["same", "The same"]], only: "snapshots" },
  { key: "dream_gain", name: "Exaggeration", help: "How far a picture goes from the average one. 0: every picture is that one; 1: as the model's state says; more overdraws it",
    range: [0, 4, 0.1], fmt: (v) => `${(+v).toFixed(1)}×` },
  { key: "dream_no_text", name: "Less lettering", help: "Pushes the pictures away from written words: 0 is the raw picture, mostly lettering; too much also changes the scene",
    range: [0, 4, 0.5], fmt: (v) => (+v).toFixed(1) },
  { key: "dream_tokens", name: "Tokens", help: "How many of the stream's last tokens a picture is of",
    range: [4, 72, 4], fmt: (v) => v },
  { key: "dream_size", name: "Size", help: "Pixels a side: smaller ones come faster", choices: ["256", "384", "512", "768", "1024"].map((v) => [v, `${v} × ${v}`]) },
  { key: "image_share", name: "GPU share", help: "How much of its GPU's time the pictures get beside replies: more come faster, the replies slower",
    range: [5, 100, 5], fmt: (v) => `${v}%` },
  { key: "dream_follow", name: "Follow", help: "Which stream the pictures are of. The eye in a row of Streams chooses one until it ends",
    choices: [["newest", "The newest"], ["longest", "The longest"]] },
  { key: "dream_follow_end", name: "Follow to end", help: "Stays with a stream until it ends, then follows the newest or the longest" },
];

// words(id, at, n): the text of stream id's last n tokens before its token `at`; followed(id): the stream of the last picture (0: none)
export function dreams(panelHost, card, { words, followed }) {
  const frames = [];   // { n, id, at, w, t, src, words }, the newest last
  let count = 0, viewed = null, live = false, on = false;   // live: Update is on; on: the models loaded have pictures
  let came = 0, gap = Infinity;   // when the last picture came, and the time between them of late (ms)
  let distilled = 0;   // the steps of the distillation LoRA in force (the engine's F_LORAS frame), the pictures' own

  // ---- a place that shows the newest picture, each fading into the next
  function place() {
    const b = el("button", "mind-f");
    let cleared = 0;
    b.title = "Look at it, and at the ones before";
    b.setAttribute("aria-label", "The model's state as a picture: look at it, and at the ones before");
    b.disabled = true;
    b.onclick = () => view(b.frame);
    b.show = (f) => {
      const img = el("img"), fade = Math.min(FADE, gap / 3), was = cleared;   // most of the time one picture, not two half there
      img.alt = "";
      img.src = f.src;
      img.style.transitionDuration = `${fade}ms`;
      img.decode().then(() => {
        if (b.frame?.n > f.n || was !== cleared) return;   // a newer one was faster, or Clear came first
        b.frame = f;
        b.disabled = false;
        b.append(img);
        img.getBoundingClientRect();   // the fade starts from nothing
        img.classList.add("in");
        setTimeout(() => { while (b.firstChild !== img && img.isConnected) b.firstChild.remove(); }, fade + 50);
      }, () => {});
    };
    b.clear = () => {
      cleared++;
      b.frame = null;
      b.disabled = true;
      b.replaceChildren();
    };
    return b;
  }

  // ---- the status panel's section: what is missing for pictures, until the projection is loaded
  const fold = el("button", "fold", "Residual view"), head = el("div", "ph"), section = el("div", "mind-panel"),
    needs = el("div", "hint mind-needs");
  let open = localStorage.getItem("fb.fold.residual-panel") === "0", dflash = "auto", asked = "";   // dflash: the setting
  head.append(fold);
  section.append(head, el("div", "hint", EXPERIMENT), needs);
  panelHost.append(section);
  const roll = () => {
    section.classList.toggle("folded", !open);
    fold.setAttribute("aria-expanded", String(open));
    missing();
  };
  fold.onclick = () => {
    open = !open;
    localStorage.setItem("fb.fold.residual-panel", open ? "0" : "1");
    roll();
  };

  async function missing() {
    if (!open || on || section.hidden) return;
    let views;
    try { views = (await (await fetch("/catalog")).json()).residual_views; } catch { return; }   // the front end is restarting
    const e = st.sys?.engine || {}, lm = e.model?.split("-")[0], im = e.image?.split("-")[0];
    const view = views.find((v) => v.key === `residual-view-${lm}-${im}`), job = view?.job, rows = [];
    const going = ["downloading", "verifying"].includes(job?.state);
    const row = (text, name, act) => rows.push([text, name, act]);
    const load = (action) => () => send("/catalog", { action, key: view.key }).then(missing);
    const own = lm === "9b" && im === "moss";   // MOSS-Image reads the 9B's state as it is
    if (!im) row("Load an image model beside this model, on the Diffusion page: MOSS-Image or FLUX 3 Image Klein.");
    const taps = dflash === "1" || (dflash === "auto" && (lm === "qfn" || (lm === "35b" && live)));   // the drafter's inputs, what it paints them from
    if (/^(35b|qfn)$/.test(lm) && !taps) row("Set DFlash2 drafts to Auto or On in this model's settings, on the Model page.");
    if (!im || own) { /* no projection */ } else if (!view) row("The catalog has no projection for this pair of models yet.");
    else if (going) row(`Downloading the projection: ${Math.round(100 * job.done / job.total)}%`, "Cancel", load("cancel"));
    else if (!view.installed) row(`Download the projection, the file that turns this model's state into pictures.${job && !["cancelled", "done"].includes(job.state) ? ` The last try stopped: ${job.state}` : ""}`,
      `Download (${Math.round(view.size / 1e6)} MB)`, load("download"));
    if (!rows.length && e.status === "loading") row("The models are loading.");
    if (!rows.length) row("Everything is here. The engine finds it when it starts again.", "Restart engine", () => send("/restart", {}));
    const now = JSON.stringify(rows.map((r) => r.slice(0, 2)));
    if (now === asked) return;   // no button replaced under the pointer
    asked = now;
    needs.replaceChildren("To see it:", ...rows.map(([text, name, act]) => {
      const r = el("div", "", text), b = el("button", "", name);
      b.onclick = act;
      if (name) r.append(b);
      return r;
    }));
  }
  setInterval(missing, 1500);

  // ---- the Dashboard's card: the picture and its controls, beside it or under it (expanded, this browser only)
  const large = place(), pic = el("div", "mind-pic"), wide = el("button", "mind-x"), side = el("div", "mind-c"), body = el("div", "mind");
  const expand = (on) => {
    body.classList.toggle("big", on);
    wide.innerHTML = `<svg width="14" height="14" viewBox="0 0 14 14" fill="none" stroke="currentColor" stroke-width="1.6">${on
      ? '<path d="M1 5.5h4.5V1M13 8.5H8.5V13M5.5 5.5 1 1M8.5 8.5 13 13"/>' : '<path d="M1 5V1h4M13 9v4H9M1 1l4.5 4.5M13 13 8.5 8.5"/>'}</svg>`;
    wide.title = on ? "Beside its settings" : "Full width, its settings under it";
    wide.setAttribute("aria-label", wide.title);
    wide.setAttribute("aria-pressed", String(on));
    localStorage.setItem("fb.mind.big", on ? "1" : "0");
  };
  wide.onclick = () => expand(!body.classList.contains("big"));
  pic.append(large, wide);
  const controls = CONTROLS.map((c) => {
    const row = el("label", "mind-row"), name = el("span", "k", c.name), value = el("span", "v"), input = el(c.choices ? "select" : c.range ? "input" : "button");
    row.title = `${c.key} in flashbang.yaml: ${c.help}`;
    side.append(row);
    if (!c.choices && !c.range) {
      input.className = "switch";
      input.setAttribute("role", "switch");
      input.onclick = () => post({ [c.key]: input.classList.contains("on") ? "0" : "1" });
      row.append(name, input);
      return { ...c, row, input };
    }
    if (c.choices) {
      for (const [v, text] of c.choices) {
        const o = el("option", "", text);
        o.value = v;
        input.append(o);
      }
      row.append(name, input);
    } else {
      input.type = "range";
      [input.min, input.max, input.step] = c.range;
      input.oninput = () => { value.textContent = c.fmt(input.value); };
      row.append(name, value, input);
    }
    input.onpointerdown = () => { row.held = true; };   // no value from the server under the pointer
    input.onpointerup = input.onpointercancel = input.onblur = () => { row.held = false; };
    input.onchange = () => post({ [c.key]: String(c.to ? c.to(+input.value) : input.value) });
    return { ...c, row, input, value };
  });
  const reset = el("button", "", "Defaults"), clear = el("button", "", "Clear"), buttons = el("div", "mind-b");
  reset.title = "The pictures' settings as they come, Update and the GPU share left as they are";
  clear.title = "Empty the picture and the ones kept before it; new ones come while the model replies";
  clear.onclick = () => {
    frames.length = 0;
    large.clear();
  };
  buttons.append(clear, reset);
  side.append(buttons);
  body.append(pic, side);
  card.append(el("div", "hint", EXPERIMENT), body);
  expand(localStorage.getItem("fb.mind.big") === "1");

  // ---- one picture over the page
  const dialog = el("dialog", "stream-dialog mind-dialog"), top = el("div", "card-h"), title = el("h2"), close = el("button", "right", "Close"),
    stage = el("div", "mind-stage"), prev = el("button", "mind-go", "‹"), next = el("button", "mind-go", "›"), big = el("img"),
    said = el("div", "mind-words"), facts = el("div", "hint");
  title.id = "mind-dialog-title";
  dialog.setAttribute("aria-labelledby", title.id);
  prev.title = "The one before (←)";
  next.title = "The next one (→)";
  prev.setAttribute("aria-label", "The picture before");
  next.setAttribute("aria-label", "The next picture");
  big.alt = "The model's state as a picture";
  top.append(title, close);
  stage.append(prev, big, next);
  dialog.append(top, stage, said, facts);
  document.body.append(dialog);
  close.onclick = () => dialog.close();
  dialog.addEventListener("close", () => { viewed = null; });
  dialog.addEventListener("click", (e) => { if (e.target === dialog) dialog.close(); });

  const at = () => frames.indexOf(viewed);   // -1: the one looked at is no longer kept, all the others are newer
  const go = (i) => { if (frames[i]) view(frames[i]); };
  prev.onclick = () => go(at() - 1);
  next.onclick = () => go(at() + 1);
  dialog.addEventListener("keydown", (e) => {
    const to = { ArrowLeft: at() - 1, ArrowRight: at() + 1, Home: 0, End: frames.length - 1 }[e.key];
    if (to === undefined) return;
    e.preventDefault();
    go(to);
  });

  function view(f) {
    viewed = f;
    big.src = f.src;
    said.textContent = f.words ? `…${f.words}` : "";
    facts.textContent = `${f.w} × ${f.w} · painted at the stream's token ${f.at}, ${new Date(f.t).toLocaleTimeString()}`;
    number();
    if (!dialog.open) dialog.showModal();
  }

  function number() {   // newer ones go on coming beside it
    if (!viewed) return;
    const i = at();
    title.textContent = `Stream #${viewed.id} · ${i < 0 ? "no longer kept" : `picture ${i + 1} of ${frames.length}`}`;
    prev.disabled = i <= 0;
    next.disabled = i + 1 >= frames.length;
  }

  // ----
  function config(items) {
    const get = (k) => items.find((s) => s.key === k);
    live = get("dream")?.value === "1";
    const mode = get("dream_mode")?.value;
    dflash = get("dflash")?.value;
    st.pictures = on && live;
    for (const c of controls) {
      const s = get(c.key);
      c.row.classList.toggle("none", !s);
      if (!s || c.row.held) continue;
      const v = c.from ? c.from(+s.value) : s.value;
      c.input.value = v;
      if (c.range) c.value.textContent = c.fmt(v);
      if (!c.value) {
        c.input.classList.toggle("on", v === "1");
        c.input.setAttribute("aria-checked", String(v === "1"));
      }
      c.row.classList.toggle("idle", !!c.only && c.only !== mode);
    }
    reset.onclick = () => post(Object.fromEntries(CONTROLS.filter((c) => c.key.startsWith("dream_")).map((c) => [c.key, get(c.key)?.default]).filter((x) => x[1] !== undefined)));
    lock();
    if (!live) followed(0);
  }

  // Steps while a distillation LoRA is in force: its own, not to be changed
  function lock() {
    const c = controls.find((c) => c.key === "dream_steps");
    c.input.disabled = !!distilled;
    c.row.title = distilled ? `Locked at ${distilled}: the LoRA in force on the Diffusion page is made for ${distilled} steps` : `${c.key} in flashbang.yaml: ${c.help}`;
    if (distilled) {
      c.input.value = distilled;
      c.value.textContent = c.fmt(distilled);
    }
  }

  function loras(j) {   // the engine's LoRA set, loaded
    distilled = j.steps || 0;
    lock();
  }

  function hello() {
    distilled = 0;
    lock();
    on = !!st.hello?.dream;
    st.pictures = on && live;
    card.hidden = !on;
    engine();
  }

  function engine() {   // the models changed, or may have
    const hide = !/^(35b|qfn|27b|9b)-/.test(st.sys?.engine?.model || "") || on;
    if (section.hidden === hide) return;
    section.hidden = hide;
    missing();
  }

  function show(j) {
    const f = { n: ++count, id: j.dream, at: j.at, w: j.w, t: Date.now(), src: `data:image/jpeg;base64,${j.jpeg}`, words: words(j.dream, j.at, +controls.find((c) => c.key === "dream_tokens").input.value) };
    gap = came ? Math.min(f.t - came, gap < 5000 ? (gap + f.t - came) / 2 : Infinity) : Infinity;   // at once when they come faster
    came = f.t;
    frames.push(f);
    if (frames.length > KEEP) frames.shift();
    large.show(f);
    number();
    followed(f.id);
  }

  section.hidden = true;
  hello();
  roll();
  return { config, hello, engine, show, loras };
}
