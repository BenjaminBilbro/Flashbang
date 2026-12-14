// Residual view, an experiment: pictures of the language model's internal state while it replies (the dream settings; F_DRAW
// frames with `dream`, the stream's id). The newest in the status panel and, with a projection loaded (the hello's dream), on a
// Dashboard card beside its controls, both rolled up until someone opens them; a click opens it over the page, where it stays
// while newer ones come and the arrows lead through the last KEEP. Only with the 35B, the model there is a projection for: the
// panel's section says what else is missing, and downloads the projection.
import { st } from "./state.js";

const KEEP = 100;

const el = (tag, cls, text) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
};

const EXPERIMENT = "Experimental: FLUX paints the model's internal state while it replies, not its words. An impression, not a readout of its thoughts.";

const send = (url, body) => fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
const post = (values) => send("/settings", values);

// the controls: key, name, what it does, then a choice's [value, name] .. or a slider's range
const CONTROLS = [
  { key: "dream", name: "Mode", help: "Continuous: one picture that goes on changing as the reply does. Snapshots: a new one each time",
    choices: [["off", "Off"], ["continuous", "Continuous"], ["snapshots", "Snapshots"]] },
  { key: "dream_follow", name: "Follow", help: "Which stream the pictures are of. The eye in a row of Streams chooses one until it ends",
    choices: [["stay", "One to its end"], ["newest", "The newest"], ["longest", "The longest"]] },
  { key: "dream_noise", name: "Change", help: "Continuous: the noise the last picture gets before it is painted on. Less keeps more of it",
    range: [40, 100, 1], fmt: (v) => `${v}%`, only: "continuous" },
  { key: "dream_seed", name: "Seed", help: "Of the noise a picture starts from: new for each, or the same for all of a stream's, so that only the model's state changes them",
    choices: [["new", "New each time"], ["same", "Always the same"]] },
  { key: "dream_gain", name: "Strength", help: "How far the model's state moves the picture from the average one",
    range: [0, 4, 0.1], fmt: (v) => (+v).toFixed(1) },
  { key: "dream_no_text", name: "Less lettering", help: "Pushes the pictures away from written words: 0 is the raw picture, mostly lettering; too much also changes the scene",
    range: [0, 4, 0.5], fmt: (v) => (+v).toFixed(1) },
  { key: "dream_tokens", name: "Tokens", help: "How many of the stream's last tokens a picture is of",
    range: [4, 72, 4], fmt: (v) => v },
  { key: "dream_steps", name: "Steps", help: "Denoising steps a picture: fewer come faster", range: [2, 24, 1], fmt: (v) => v },
  { key: "dream_size", name: "Size", help: "Pixels a side: smaller ones come faster", choices: ["256", "384", "512", "768", "1024"].map((v) => [v, `${v} × ${v}`]) },
  { key: "image_share", name: "GPU share", help: "How much of its GPU's time the pictures get beside replies: more come faster, the replies slower",
    range: [5, 100, 5], fmt: (v) => `${v}%` },
];

// words(id, at, n): the text of stream id's last n tokens before its token `at`; followed(id): the stream of the last picture (0: none)
export function dreams(panelHost, card, { words, followed }) {
  const frames = [];   // { n, id, at, w, t, src, words }, the newest last
  let count = 0, viewed = null, mode = "off", on = false;   // on: the models loaded have pictures

  // ---- a place that shows the newest picture, each fading into the next
  function place() {
    const b = el("button", "mind-f"), note = el("span");
    b.say = (text) => { note.textContent = text; };   // until there is a picture
    b.append(note);
    b.title = "Look at it, and at the ones before";
    b.setAttribute("aria-label", "The model's state as a picture: look at it, and at the ones before");
    b.disabled = true;
    b.onclick = () => view(b.frame);
    b.show = (f) => {
      const img = el("img");
      img.alt = "";
      img.src = f.src;
      img.decode().then(() => {
        b.frame = f;
        b.disabled = false;
        note.remove();
        b.append(img);
        img.getBoundingClientRect();   // the fade starts from nothing
        img.classList.add("in");
        setTimeout(() => { while (b.firstChild !== img && img.isConnected) b.firstChild.remove(); }, 900);
      }, () => {});
    };
    return b;
  }

  // ---- the status panel's section: the newest picture, or what is missing for one
  const fold = el("button", "fold", "Residual view"), small = place(), head = el("div", "ph"), section = el("div", "mind-panel"),
    needs = el("div", "hint mind-needs");
  let open = localStorage.getItem("fb.fold.residual-panel") === "0", dflash = false, asked = "";
  head.append(fold);
  section.append(head, small, el("div", "hint", EXPERIMENT), needs);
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
    let view;
    try { view = (await (await fetch("/catalog")).json()).residual_views[0]; } catch { return; }   // the front end is restarting
    const e = st.sys?.engine || {}, job = view.job, going = ["downloading", "verifying"].includes(job?.state), rows = [];
    const row = (text, name, act) => rows.push([text, name, act]);
    const load = (action) => () => send("/catalog", { action, key: view.key }).then(missing);
    if (!e.image?.startsWith("flux3k")) row("Load FLUX 3 Image Klein beside this model, on the Model page.");
    if (!dflash) row("Turn on DFlash2 drafts in this model's settings, on the Model page.");
    if (going) row(`Downloading the projection: ${Math.round(100 * job.done / job.total)}%`, "Cancel", load("cancel"));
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

  // ---- the Dashboard's card: the picture and its controls
  const large = place(), side = el("div", "mind-c"), body = el("div", "mind");
  const controls = CONTROLS.map((c) => {
    const row = el("label", "mind-row"), name = el("span", "k", c.name), value = el("span", "v"), input = el(c.choices ? "select" : "input");
    row.title = c.help;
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
    input.onchange = () => post({ [c.key]: input.value });
    side.append(row);
    return { ...c, row, input, value };
  });
  const reset = el("button", "", "Defaults");
  reset.title = "The pictures' settings as they come, the mode and the GPU share left as they are";
  side.append(reset);
  body.append(large, side);
  card.append(el("div", "hint", EXPERIMENT), body);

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
    mode = get("dream")?.value || "off";
    dflash = get("dflash")?.value === "1";
    small.say(mode === "off" ? "Off: choose a mode in Residual view on the Dashboard" : "Pictures come while the model replies");
    large.say(mode === "off" ? "Off: choose a mode" : "Pictures come while the model replies");
    st.pictures = on && mode !== "off";
    for (const c of controls) {
      const s = get(c.key);
      c.row.classList.toggle("none", !s);
      if (!s || c.row.held) continue;
      c.input.value = s.value;
      if (c.range) c.value.textContent = c.fmt(s.value);
      c.row.classList.toggle("idle", !!c.only && c.only !== mode);
    }
    reset.onclick = () => post(Object.fromEntries(CONTROLS.filter((c) => c.key.startsWith("dream_")).map((c) => [c.key, get(c.key)?.default]).filter((x) => x[1] !== undefined)));
    if (mode === "off") followed(0);
  }

  function hello() {
    on = !!st.hello?.dream;
    st.pictures = on && mode !== "off";
    small.hidden = card.hidden = !on;
    needs.hidden = on;
    engine();
  }

  function engine() {   // the models changed, or may have
    const hide = !st.sys?.engine?.model?.startsWith("35b-");
    if (section.hidden === hide) return;
    section.hidden = hide;
    missing();
  }

  function show(j) {
    const f = { n: ++count, id: j.dream, at: j.at, w: j.w, t: Date.now(), src: `data:image/jpeg;base64,${j.jpeg}`, words: words(j.dream, j.at, +controls.find((c) => c.key === "dream_tokens").input.value) };
    frames.push(f);
    if (frames.length > KEEP) frames.shift();
    small.show(f);
    large.show(f);
    number();
    followed(f.id);
  }

  section.hidden = true;
  hello();
  roll();
  return { config, hello, engine, show };
}
