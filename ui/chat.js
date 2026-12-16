// Chat page: a conversation with the loaded model over /v1/chat/completions (streamed), for quick questions and to
// see that a model works. Images (with the vision encoder on) and UTF-8 text files attach by the button, by pasting or
// by dropping them; a text file goes into its message as a fenced block. The meter is the conversation's share of the
// context, as the front end counts it (/chat/tokens: the template's prompt, images included), plus the reply's tokens
// while it streams. With an image model loaded the model has a tool, generate_image: the page draws what it calls for
// (/v1/images/generations), shows it under the message, and lets the model go on. An image model alone draws each message
// as it is written. With chat history on (Settings, Storage; off by default) every chat is saved as a JSON file with its
// attachments and pictures inside (/chats), and the list beside it resumes or deletes them; off, a chat lasts as long as
// the page.
import { st, fmtBytes } from "./state.js";
import { markdown, build } from "./markdown.js";

const el = (tag, cls, text) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
};

const IMAGES = ["image/png", "image/jpeg", "image/gif", "image/webp", "image/bmp"];   // what the front end decodes
const IMAGE_URL = /^data:image\/(png|jpeg|gif|webp|bmp);base64,[A-Za-z0-9+/=]+$/;
const MAX_IMAGE = 20 << 20, MAX_TEXT = 1 << 20;
const EFFORTS = [["", "Default"], ["none", "None"], ["low", "Low"], ["medium", "Medium"], ["high", "High"]];
const ROUNDS = 4;   // of pictures and what the model says to them, a reply
const SHAPES = { square: 1, landscape: 3 / 2, portrait: 2 / 3, wide: 16 / 9, tall: 9 / 16 };   // width over height
const TOOLS = [{ type: "function", function: {
  name: "generate_image",
  description: "Draws a picture with an image model and shows it to the user. Use it whenever the user asks for a picture, drawing or photo, or for a change to " +
    "one you made: the image model sees only this prompt, not the conversation or earlier pictures. A message that is plainly an image prompt by itself (a " +
    "description of a scene, subject or style with no question or other request, such as \"a red fox in fresh snow, golden hour, 35mm photo\") is a request " +
    "for that picture: draw it right away, keeping the user's wording, without asking about it first.",
  parameters: { type: "object", required: ["prompt"], properties: {
    prompt: { type: "string", description: "The whole picture in one detailed English paragraph: the subject and what it does, the setting, composition, light, colors and " +
      "style, as the user wants them and otherwise as you see fit. Text to appear in it goes in quotes." },
    shape: { type: "string", enum: Object.keys(SHAPES), description: "square unless another suits the picture" },
  } },
} }];
let triggers = [];   // the trigger words of each of the image model's LoRAs in use
async function readTriggers() {
  try {
    const { files } = await (await fetch("/loras")).json(), short = (w) => typeof w === "string" && w.trim() && w.length <= 80;   // (some say a whole prompt there)
    triggers = files.filter((f) => f.on && Array.isArray(f.info?.words)).map((f) => f.info.words.filter(short).map((w) => w.trim())).filter((words) => words.length);
  } catch { /* the ones before */ }
}
// a prompt of the language model's, which does not know them: with the first one of each LoRA it has none of
const triggered = (prompt) => prompt && [...triggers.filter((words) => !words.some((w) => prompt.toLowerCase().includes(w.toLowerCase()))).map((words) => words[0]), prompt].join(", ");
const ICON = {   // 16 x 16 strokes, like the navigation's
  plus: '<path d="M8 3v10M3 8h10"/>',
  trash: '<path d="M3 4.5h10M6.5 4.5V3h3v1.5M4.5 4.5l.6 8.5h5.8l.6-8.5"/>',
  copy: '<rect x="5.5" y="5.5" width="8" height="8" rx="1.5"/><path d="M10.5 5.5v-2a1 1 0 0 0-1-1h-6a1 1 0 0 0-1 1v6a1 1 0 0 0 1 1h2"/>',
  done: '<path d="M3 8.5l3 3 7-7"/>',
  redo: '<path d="M13 8a5 5 0 1 1-1.5-3.5M13 2.5v3h-3"/>',
  clip: '<path d="M10.5 4.5l-5 5a1.4 1.4 0 0 0 2 2l5.5-5.5a2.8 2.8 0 0 0-4-4L3.5 7.5a4.2 4.2 0 0 0 6 6l4-4"/>',
  send: '<path d="M8 13V3M3.5 7.5L8 3l4.5 4.5"/>',
  stop: '<rect x="4" y="4" width="8" height="8" rx="1.5" fill="currentColor"/>',
  file: '<path d="M4 1.5h5l3.5 3.5v9.5h-8.5z"/><path d="M9 1.5V5h3.5"/>',
  close: '<path d="M4 4l8 8M12 4l-8 8"/>',
  save: '<path d="M8 2.5v8M4.5 7L8 10.5 11.5 7M3 13.5h10"/>',
  sliders: '<path d="M2 4.5h7M12 4.5h2M2 11.5h2M7 11.5h7"/><circle cx="10.5" cy="4.5" r="1.5"/><circle cx="5.5" cy="11.5" r="1.5"/>',
};
const svg = (name) => `<svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${ICON[name]}</svg>`;

function iconBtn(name, label, act, cls = "") {
  const b = el("button", `icon ${cls}`);
  b.innerHTML = svg(name);
  b.title = label;
  b.setAttribute("aria-label", label);
  b.onclick = act;
  return b;
}

const json = (body, method = "POST") => ({ method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
async function call(url, init) {
  const r = await fetch(url, init), j = await r.json().catch(() => ({}));
  if (!r.ok) throw Error(j.error?.message || `${r.status} ${r.statusText}`);
  return j;
}

// a streamed request's events
async function* events(url, body, signal) {
  const r = await fetch(url, { ...json({ ...body, stream: true }), signal });
  if (!r.ok) throw Error((await r.json().catch(() => ({}))).error?.message || `${r.status} ${r.statusText}`);
  const reader = r.body.pipeThrough(new TextDecoderStream()).getReader();
  let buf = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) return;
    buf += value;
    for (let cut; (cut = buf.indexOf("\n\n")) >= 0;) {
      const data = buf.slice(0, cut).split("\n").filter((l) => l.startsWith("data:")).map((l) => l.slice(5).trim()).join("\n");
      buf = buf.slice(cut + 2);
      if (!data || data === "[DONE]") continue;
      const j = JSON.parse(data);
      if (j.error) throw Error(j.error.message || "The reply failed");
      yield j;
    }
  }
}

const newId = () => new Date().toISOString().slice(0, 19).replace(/[-:]/g, "").replace("T", "-") + "-" + Math.random().toString(36).slice(2, 7);
const fmtK = (n) => (n >= 1000 ? `${(n / 1000).toFixed(n < 10000 ? 1 : 0)}K` : String(n));
const ago = (t) => {
  const s = (Date.now() - t) / 1000;
  return s < 60 ? "just now" : s < 3600 ? `${Math.floor(s / 60)} min ago` : s < 86400 ? `${Math.floor(s / 3600)} h ago` : new Date(t).toLocaleDateString();
};
const titleOf = (c) => {
  const m = c.messages.find((x) => x.role === "user" && (x.content.trim() || x.attachments?.length));
  const line = m?.content.trim().split("\n")[0] || m?.attachments?.[0]?.name || "";
  return line.length > 60 ? `${line.slice(0, 57).trimEnd()}…` : line;
};

// a text file for the model: its name, then its text in a fence longer than any it holds
function fileBlock(a) {
  let run = 2;
  for (const m of a.text.matchAll(/`{3,}/g)) run = Math.max(run, m[0].length);
  const fence = "`".repeat(run + 1);
  return `${a.name}:\n${fence}\n${a.text}${a.text.endsWith("\n") ? "" : "\n"}${fence}`;
}

// a picture's size: 1 megapixel, or the most the image model is set to, its sides multiples of 16
function sizeOf(shape) {
  const area = Math.min(1 << 20, st.hello?.image?.max_pixels || 1 << 20), side = (v) => Math.floor(v / 16) * 16;
  return [side(Math.sqrt(area * SHAPES[shape])), side(Math.sqrt(area / SHAPES[shape]))];
}

function toDraw(prompt, shape, id = newId()) {
  if (!Object.hasOwn(SHAPES, shape)) shape = "square";
  const [width, height] = sizeOf(shape);
  return { id, prompt, shape, width, height };
}

// a chat from a file, keeping only what the page makes: user and assistant text, raster images, text files, pictures
function normalize(j) {
  const str = (v) => (typeof v === "string" ? v : ""), num = (v) => (typeof v === "number" && isFinite(v) ? v : 0);
  const att = (a) => (a?.kind === "image" && IMAGE_URL.test(a.data) ? { kind: "image", name: str(a.name), type: str(a.type), size: num(a.size), data: a.data }
    : a?.kind === "text" && typeof a.text === "string" ? { kind: "text", name: str(a.name), type: str(a.type), size: num(a.size), text: a.text } : null);
  const pic = (p) => ({ id: str(p?.id) || newId(), prompt: str(p?.prompt), shape: Object.hasOwn(SHAPES, p?.shape) ? p.shape : "square", width: num(p?.width), height: num(p?.height),
    seed: num(p?.seed), seconds: num(p?.seconds), model: str(p?.model), ...(IMAGE_URL.test(p?.data) ? { data: p.data } : { error: str(p?.error) || "not drawn" }) });
  const messages = (Array.isArray(j.messages) ? j.messages : []).filter((m) => m?.role === "user" || m?.role === "assistant").map((m) => {
    const out = { role: m.role, content: str(m.content), time: num(m.time) };
    if (m.role === "user") out.attachments = (Array.isArray(m.attachments) ? m.attachments : []).map(att).filter(Boolean);
    if (m.role === "assistant" && Array.isArray(m.pictures) && m.pictures.length) out.pictures = m.pictures.map(pic);
    for (const k of ["reasoning", "error", "model", "finish"]) if (str(m[k])) out[k] = m[k];
    if (m.usage) out.usage = { prompt: num(m.usage.prompt), completion: num(m.usage.completion), reasoning: num(m.usage.reasoning) };
    if (m.stats) out.stats = { first: num(m.stats.first), seconds: num(m.stats.seconds), thinking: num(m.stats.thinking) };
    return out;
  });
  return { version: 1, id: j.id, title: str(j.title), created: num(j.created) || Date.now(), updated: num(j.updated) || Date.now(), system: str(j.system),
    reasoning: EFFORTS.some(([v]) => v === j.reasoning) ? j.reasoning : "", temperature: typeof j.temperature === "number" ? j.temperature : null, messages };
}

export function chatView(host) {
  const fresh = (from) => ({ version: 1, id: newId(), title: "", created: Date.now(), updated: Date.now(),
    system: from?.system ?? "", reasoning: from?.reasoning ?? "", temperature: from?.temperature ?? null, messages: [] });
  let chat = fresh(), stored = false;   // stored: the chat has a file (an emptied one is saved too)
  let drafts = [], busy = null;          // busy: { controller, m, shot } while a reply streams; shot: { p, done, view } the picture being drawn
  let history = { enabled: false, dir: "", chats: [] };
  let used = null, context = 0, countError = "", counting = 0, generated = 0;
  let note = null, noteTimer = 0, shownEngine = "", saving = Promise.resolve(), countTimer = 0;
  const views = new WeakMap(), figures = new WeakMap();   // message, picture -> its elements while shown

  const engine = () => st.sys?.engine || {};
  const ready = () => engine().status === "ready";
  const talks = () => ready() && !!engine().model, draws = () => ready() && !!engine().image;   // a language model, an image model
  const nameOf = (key) => engine().models?.find((p) => p.id === key)?.name || key || "";

  // ---- the page: saved chats | header, options, conversation, composer
  const side = el("div", "card chat-side"), sideHead = el("div", "card-h");
  const newBtn = el("button", "chat-new");
  newBtn.innerHTML = `${svg("plus")}<span>New chat</span>`;
  sideHead.append(el("h2", "", "Chats"));
  const saveRow = el("div", "chat-save"), saveSwitch = el("button", "switch");
  saveSwitch.setAttribute("role", "switch");
  saveSwitch.setAttribute("aria-label", "Save chats");
  saveRow.append(el("span", "", "Save chats"), saveSwitch);
  const listBox = el("div", "chat-list"), where = el("div", "hint chat-where");
  side.append(sideHead, newBtn, saveRow, listBox, where);

  const main = el("div", "card chat-main"), head = el("div", "chat-head");
  const name = el("div", "chat-name"), title = el("h2"), model = el("span", "pill");
  name.append(title, model);
  const ctx = el("div", "chat-ctx"), ctxBar = el("div", "t"), ctxFill = el("i"), ctxText = el("span", "v");
  ctxBar.append(ctxFill);
  ctx.append(el("span", "k", "Context"), ctxBar, ctxText);
  const optsBtn = el("button", "chat-optbtn");
  optsBtn.innerHTML = `${svg("sliders")}<span>Options</span>`;
  optsBtn.setAttribute("aria-expanded", "false");
  head.append(name, ctx, optsBtn);

  const opts = el("div", "chat-opts"), system = el("textarea"), effort = el("div", "seg"), temp = el("input");
  opts.hidden = true;
  system.rows = 3;
  system.placeholder = "None";
  system.setAttribute("aria-label", "System prompt");
  temp.type = "number";
  temp.min = 0;
  temp.max = 2;
  temp.step = 0.1;
  temp.placeholder = "Default";
  temp.setAttribute("aria-label", "Temperature");
  opts.append(el("label", "", "System prompt"), system, el("label", "", "Reasoning effort"), effort, el("label", "", "Temperature"), temp);

  const log = el("div", "chat-log");
  const compose = el("div", "chat-compose"), draftsBox = el("div", "chat-drafts"), box = el("div", "chat-input");
  const input = el("textarea"), files = el("input"), sendBtn = el("button", "chat-send"), status = el("div", "chat-status");
  const attachBtn = iconBtn("clip", "Attach images or text files", () => files.click(), "chat-attach");
  input.rows = 1;
  input.placeholder = "Message the model";
  input.setAttribute("aria-label", "Message");
  files.type = "file";
  files.multiple = true;
  files.hidden = true;
  box.append(attachBtn, input, sendBtn);
  compose.append(draftsBox, box, status, files);
  main.append(head, opts, log, compose);

  const dialog = el("dialog", "chat-dialog");
  host.append(side, main, dialog);

  // ---- saved chats
  async function refresh() {
    try { history = await call("/chats"); } catch { /* the front end is restarting */ }
    sideList();
  }

  function sideList() {
    saveSwitch.classList.toggle("on", history.enabled);
    saveSwitch.setAttribute("aria-checked", String(history.enabled));
    where.replaceChildren();
    if (!history.enabled) return listBox.replaceChildren();
    const folder = el("code", "", history.dir);
    folder.title = history.dir;
    where.append("Saved in ", folder, " · ");
    const set = el("a", "", "change");
    set.href = "#settings";
    where.append(set);
    if (!history.chats.length) return listBox.replaceChildren(el("div", "chat-off", "No saved chats yet."));
    listBox.replaceChildren(...history.chats.map((c) => {
      const row = el("div", `chat-item${c.id === chat.id ? " on" : ""}`), open = el("button", "chat-open");
      open.append(el("b", "", c.title || "Untitled chat"), el("span", "", `${c.messages} message${c.messages === 1 ? "" : "s"} · ${ago(c.updated)}`));
      open.title = `${c.title || "Untitled chat"}\n${new Date(c.updated).toLocaleString()} · ${fmtBytes(c.bytes)}`;
      open.onclick = () => load(c.id);
      if (c.id === chat.id) open.setAttribute("aria-current", "true");
      const del = iconBtn("trash", `Delete ${c.title || "this chat"}`, () => {
        if (!del.classList.contains("confirm")) {
          del.classList.add("confirm");
          del.textContent = "Delete";
          setTimeout(() => del.isConnected && sideList(), 3000);
        } else drop(c.id);
      }, "chat-del");
      row.append(open, del);
      return row;
    }));
  }

  async function load(id) {
    if (busy) return say("Stop the reply first");
    if (id === chat.id) return;
    try {
      chat = normalize(await call(`/chats/${encodeURIComponent(id)}`));
      stored = true;
      note = null;
      changed(false);
      log.scrollTop = log.scrollHeight;
    } catch (e) { say(`Cannot open the chat: ${e.message}`, true); }
  }

  async function drop(id) {
    if (busy && id === chat.id) return say("Stop the reply first");
    const gone = saving.then(() => call(`/chats/${encodeURIComponent(id)}`, { method: "DELETE" }));   // after its saves, which would bring it back
    saving = gone.catch(() => {});
    try { await gone; } catch (e) { return say(`Not deleted: ${e.message}`, true); }
    if (id === chat.id) {
      chat = fresh(chat);
      stored = false;
      changed(false);
    }
    refresh();
  }

  // the whole chat again (without a reply still streaming), one save at a time
  function save() {
    if (!history.enabled || (!chat.messages.length && !stored)) return;
    const c = chat;
    c.title = titleOf(c);
    c.updated = Date.now();
    const body = JSON.stringify({ ...c, messages: c.messages.filter((m) => m !== busy?.m) });
    saving = saving.then(async () => {
      try {
        await call(`/chats/${c.id}`, { method: "PUT", headers: { "Content-Type": "application/json" }, body });
        if (c === chat) stored = true;
        await refresh();
      } catch (e) { say(`Not saved: ${e.message}`, true); }
    });
  }

  saveSwitch.onclick = async () => {
    try { await call("/server", json({ chat_history: !history.enabled })); } catch (e) { return say(e.message, true); }
    await refresh();
    if (history.enabled) save();
  };

  newBtn.onclick = () => {
    if (busy) return say("Stop the reply first");
    const old = chat, wasStored = stored, lost = old.messages.length && !history.enabled;
    chat = fresh(old);
    stored = false;
    changed(false);
    if (lost) offer("Started a new chat; the last one was not saved.", "Bring it back", () => { chat = old; stored = wasStored; changed(false); });
    input.focus();
  };

  // ---- the request: the system prompt, then user text (files first) with images before it, and replies' text, the
  // pictures in them as tool calls (without an image model as text: the model would go on writing calls)
  function apiMessages() {
    const out = [];
    if (chat.system.trim()) out.push({ role: "system", content: chat.system });
    for (const m of chat.messages) {
      if (m.role === "assistant") {
        if (m.pictures && !draws()) {
          const line = (p) => `[${p.data ? "You drew a picture here, which the user saw" : "You tried to draw a picture here"}, with an image model that is not loaded any more: ${p.prompt}]`;
          out.push({ role: "assistant", content: [m.content, ...m.pictures.map(line)].filter(Boolean).join("\n\n") });
        } else if (m.pictures) {
          const calls = m.pictures.map((p) => ({ id: p.id, type: "function", function: { name: TOOLS[0].function.name, arguments: JSON.stringify({ prompt: p.prompt, shape: p.shape }) } }));
          out.push({ role: "assistant", content: m.content, ...(m.reasoning ? { reasoning_content: m.reasoning } : {}), tool_calls: calls });
          for (const p of m.pictures) out.push({ role: "tool", tool_call_id: p.id,
            content: p.data ? `Drawn, ${p.width}x${p.height}: the user sees the picture above your next message.` : `Not drawn: ${p.error || "stopped"}` });
        } else if (m.content) out.push({ role: "assistant", content: m.content });
        continue;
      }
      const atts = m.attachments || [];
      const text = [...atts.filter((a) => a.kind === "text").map(fileBlock), m.content].filter(Boolean).join("\n\n");
      const images = atts.filter((a) => a.kind === "image").map((a) => ({ type: "image_url", image_url: { url: a.data } }));
      out.push({ role: "user", content: images.length ? [...images, ...(text ? [{ type: "text", text }] : [])] : text });
    }
    return out;
  }

  function request(messages) {
    const r = { model: "local-model", messages };
    if (chat.reasoning) r.reasoning_effort = chat.reasoning;
    if (chat.temperature !== null) r.temperature = chat.temperature;
    if (draws()) r.tools = TOOLS;
    return r;
  }

  const sendable = () => ready() && !!(input.value.trim() || (talks() && drafts.length));

  // a reply is a message a round: while the model calls for pictures they are drawn and it goes on
  async function send(again) {
    if (busy || !ready() || (!again && !sendable())) return;
    if (!again) {
      const text = input.value.trim();
      chat.messages.push({ role: "user", content: text, attachments: drafts, time: Date.now() });
      input.value = "";
      drafts = [];
      showDrafts();
      fit();
    }
    note = null;
    const controller = new AbortController(), alone = !talks();
    for (let round = 0, more = true; more && round < ROUNDS; round++) {
      const messages = apiMessages(), m = { role: "assistant", content: "", time: Date.now() };
      if (alone) m.pictures = [toDraw(chat.messages.findLast((x) => x.role === "user")?.content || "")];
      chat.messages.push(m);
      busy = { controller, m };
      generated = 0;
      redraw(true);
      composer();
      save();
      recount();
      if (draws()) await readTriggers();
      if (!alone) await answer(m, messages, controller.signal);
      for (const p of m.pictures || []) {
        if (controller.signal.aborted) p.error = "stopped";
        else await draw(m, p, controller.signal);
      }
      more = !alone && !!m.pictures && !controller.signal.aborted;
    }
    busy = null;
    generated = 0;
    redraw();
    composer();
    save();
    recount();
  }

  // the model's next message, and the pictures it calls for
  async function answer(m, messages, signal) {
    const t0 = performance.now(), calls = [];
    let first = 0, thought = 0, usage = null;
    m.reasoning = "";
    try {
      for await (const j of events("/v1/chat/completions", { ...request(messages), stream_options: { include_usage: true } }, signal)) {
        if (j.usage) usage = j.usage;
        const c = j.choices?.[0], d = c?.delta || {};
        if (d.reasoning_content || d.content || d.tool_calls) {
          first ||= performance.now();
          generated++;
        }
        if (d.reasoning_content) m.reasoning += d.reasoning_content;
        else if (m.reasoning && (d.content || d.tool_calls)) thought ||= performance.now();
        if (d.content) m.content += d.content;
        for (const t of d.tool_calls || []) {
          const call = (calls[t.index] ||= { id: t.id || newId(), args: "" });
          call.args += t.function?.arguments || "";
        }
        if (c?.finish_reason) m.finish = c.finish_reason;
        paint(m);
      }
      if (calls.length) m.pictures = calls.map(({ id, args }) => {
        let a = {};
        try { a = JSON.parse(args); } catch { /* no prompt: refused */ }
        return toDraw(triggered(String(a?.prompt ?? "")), a?.shape, id);
      });
    } catch (e) {
      if (e.name === "AbortError") m.finish = "stopped";
      else m.error = e.message;
    }
    const end = performance.now();
    m.model = nameOf(engine().model);
    if (usage) m.usage = { prompt: usage.prompt_tokens, completion: usage.completion_tokens, reasoning: usage.completion_tokens_details?.reasoning_tokens || 0 };
    if (first) m.stats = { first: (first - t0) / 1000, seconds: (end - first) / 1000, thinking: m.reasoning ? ((thought || end) - first) / 1000 : 0 };
    if (!m.reasoning) delete m.reasoning;
  }

  // a picture of message m, its steps and a few views of it on the way
  async function draw(m, p, signal) {
    const t0 = performance.now(), shot = (busy.shot = { p, done: 0, view: "" });
    p.model = nameOf(engine().image);
    paint(m);
    try {
      for await (const j of events("/v1/images/generations", { prompt: p.prompt, size: `${p.width}x${p.height}`, output_format: "jpeg", output_compression: 95, partial_images: 3, progress: true }, signal)) {
        if (j.step) shot.done = j.step / j.steps;
        if (j.b64_json) shot.view = `data:image/jpeg;base64,${j.b64_json}`;
        if (j.type === "image_generation.completed") Object.assign(p, { data: shot.view, seed: j.seed, seconds: (performance.now() - t0) / 1000 });
        paint(m);
      }
      if (!p.data) throw Error("the engine stopped");
    } catch (e) { p.error = e.name === "AbortError" ? "stopped" : e.message; }
    busy.shot = null;
  }

  // the reply again: its last message and the rounds of pictures before it
  function regenerate(m) {
    if (busy) return;
    if (m.role === "assistant") do chat.messages.pop(); while (chat.messages.at(-1)?.pictures);
    send(true);
  }

  function remove(m) {
    const i = chat.messages.indexOf(m);
    if (busy || i < 0) return;
    chat.messages.splice(i, 1);
    changed();
    offer("Message deleted.", "Undo", () => {
      chat.messages.splice(Math.min(i, chat.messages.length), 0, m);
      changed();
    });
  }

  // after the chat changed as a whole: everything shown again, counted again, maybe saved
  function changed(write = true) {
    redraw();
    options();
    composer();
    sideList();
    recount();
    if (write) save();
  }

  // ---- the context meter
  async function recount() {
    const seq = ++counting, messages = apiMessages();
    if (!talks()) {
      used = null;
      countError = "No language model loaded";
    } else if (!messages.some((m) => m.role !== "system")) {   // (a template may refuse a prompt without a user turn)
      used = 0;
      countError = "";
      context = st.hello?.ctx || context;
    } else {
      try {
        const j = await call("/chat/tokens", json(request(messages)));
        if (seq !== counting) return;
        used = j.tokens;
        context = j.context;
        countError = "";
      } catch (e) {
        if (seq !== counting) return;
        used = null;
        countError = `Cannot count the conversation's tokens: ${e.message}`;
      }
    }
    meter();
  }

  function meter() {
    const n = used === null ? null : used + generated, f = n !== null && context ? n / context : 0;
    ctxFill.style.width = `${Math.min(100, f * 100).toFixed(1)}%`;
    ctxFill.className = f >= 0.9 ? "crit" : f >= 0.75 ? "warn" : "";
    ctxText.textContent = n === null ? "—" : `${fmtK(n)} / ${fmtK(context)}`;
    ctx.title = n === null ? countError || "Not counted yet" : `${n.toLocaleString()} of ${context.toLocaleString()} tokens of context${busy ? ", the reply so far included" : ""}: ` +
      "the conversation as the model's chat template renders it, images included. A reply can take the rest.";
  }

  // ---- header, options, composer
  function header() {
    const e = engine();
    title.textContent = titleOf(chat) || "New chat";
    title.title = title.textContent;
    model.textContent = e.status === "ready" ? nameOf(e.model || e.image) : e.status === "loading" ? `loading ${e.label}…` : e.status === "error" ? "engine stopped" : "no model loaded";
    model.className = `pill ${ready() ? "live" : "down"}`;
    meter();
  }

  function options() {
    system.value = chat.system;
    temp.value = chat.temperature ?? "";
    effort.replaceChildren(...EFFORTS.map(([v, text]) => {
      const b = el("button", v === chat.reasoning ? "on" : "", text);
      b.setAttribute("aria-pressed", String(v === chat.reasoning));
      b.title = v ? `reasoning_effort ${v}` : "The model's own default";
      b.onclick = () => { chat.reasoning = v; options(); recount(); save(); };
      return b;
    }));
    optsBtn.classList.toggle("set", !!(chat.system.trim() || chat.reasoning || chat.temperature !== null));
  }
  system.oninput = () => {
    chat.system = system.value;
    optsBtn.classList.toggle("set", !!(chat.system.trim() || chat.reasoning || chat.temperature !== null));
    clearTimeout(countTimer);
    countTimer = setTimeout(recount, 500);
  };
  system.onchange = () => save();
  temp.onchange = () => {
    chat.temperature = temp.value === "" || !(+temp.value >= 0) ? null : Math.min(2, +temp.value);
    options();
    save();
  };
  optsBtn.onclick = () => {
    opts.hidden = !opts.hidden;
    optsBtn.classList.toggle("on", !opts.hidden);
    optsBtn.setAttribute("aria-expanded", String(!opts.hidden));
  };

  function composer() {
    sendBtn.innerHTML = svg(busy ? "stop" : "send");
    sendBtn.title = busy ? "Stop the reply (Esc)" : "Send (Enter)";
    sendBtn.setAttribute("aria-label", busy ? "Stop" : "Send");
    sendBtn.classList.toggle("stop", !!busy);
    sendBtn.disabled = !busy && !sendable();
    input.placeholder = draws() && !talks() ? "Describe a picture" : "Message the model";
    header();
    showStatus();
  }

  function say(text, error) {
    note = { text, error };
    clearTimeout(noteTimer);
    noteTimer = setTimeout(() => { note = null; showStatus(); }, 6000);
    showStatus();
  }

  function offer(text, label, act) {
    note = { text, label, act };
    clearTimeout(noteTimer);
    noteTimer = setTimeout(() => { note = null; showStatus(); }, 10000);
    showStatus();
  }

  function showStatus() {
    status.replaceChildren();
    if (note) {
      status.append(el("span", note.error ? "chat-err" : "", note.text));
      if (note.act) {
        const b = el("button", "", note.label);
        b.onclick = () => { const act = note.act; note = null; act(); showStatus(); };
        status.append(b);
      }
      return;
    }
    const line = el("span");
    if (!ready()) line.append(...notReady());
    else line.append(busy ? "Esc or the button stops the reply" : "Enter sends, Shift+Enter starts a new line");
    status.append(line);
  }

  // why there is nothing to talk to, and where to go
  function notReady() {
    const e = engine(), page = (hash, text) => {
      const a = el("a", "", text);
      a.href = hash;
      return a;
    };
    if (e.status === "loading") return [`Loading ${e.label}…`];
    if (e.status === "error") return ["The engine stopped: see the ", e.model ? page("#model", "Model page") : page("#diffusion", "Diffusion page"), "."];
    return ["No model loaded: choose one on the ", page("#model", "Model page"), ", or an image model on the ", page("#diffusion", "Diffusion page"), "."];
  }

  const fit = () => {
    input.style.height = "auto";
    input.style.height = `${input.scrollHeight + 2}px`;
  };
  input.oninput = () => { fit(); composer(); };
  input.onkeydown = (k) => {
    if (k.key === "Enter" && !k.shiftKey && !k.isComposing) {
      k.preventDefault();
      send();
    } else if (k.key === "Escape" && busy) busy.controller.abort();
  };
  sendBtn.onclick = () => (busy ? busy.controller.abort() : send());

  // ---- attachments: images as data URLs, text files as text
  const dataUrl = (f) => new Promise((ok, fail) => {
    const r = new FileReader();
    r.onload = () => ok(r.result);
    r.onerror = () => fail(r.error);
    r.readAsDataURL(f);
  });

  async function attach(list) {
    for (const f of list) {
      const name = f.name || (IMAGES.includes(f.type) ? "pasted image" : "pasted text");
      try {
        if (IMAGES.includes(f.type)) {
          if (f.size > MAX_IMAGE) throw Error(`larger than ${MAX_IMAGE >> 20} MB`);
          const data = await dataUrl(f);
          if (!IMAGE_URL.test(data)) throw Error("cannot be read");
          drafts.push({ kind: "image", name, type: f.type, size: f.size, data });
        } else {
          if (f.size > MAX_TEXT) throw Error(`larger than ${MAX_TEXT >> 20} MB, the limit for a text file`);
          let text = null;
          try { text = new TextDecoder("utf-8", { fatal: true }).decode(await f.arrayBuffer()); } catch { /* not UTF-8 */ }
          if (text === null || text.includes("\0")) throw Error("neither an image (PNG, JPEG, GIF, WebP, BMP) nor a UTF-8 text file");
          drafts.push({ kind: "text", name, type: f.type || "text/plain", size: f.size, text });
        }
      } catch (e) { say(`${name}: ${e.message}`, true); }
    }
    showDrafts();
    composer();
  }

  function showDrafts() {
    draftsBox.replaceChildren(...drafts.map((a) => {
      const chip = a.kind === "image" ? el("div", "chat-thumb") : el("div", "chip");
      if (a.kind === "image") {
        const img = el("img");
        img.src = a.data;
        img.alt = a.name;
        chip.append(img);
      } else chip.innerHTML = svg("file");
      if (a.kind !== "image") chip.append(el("span", "", a.name), el("small", "", fmtBytes(a.size)));
      chip.title = `${a.name} · ${fmtBytes(a.size)}`;
      chip.append(iconBtn("close", `Remove ${a.name}`, () => { drafts.splice(drafts.indexOf(a), 1); showDrafts(); composer(); }, "chat-unattach"));
      return chip;
    }));
    const v = st.hello?.vision;
    if (talks() && v === 0 && drafts.some((a) => a.kind === "image"))
      draftsBox.append(el("div", "chat-warn", "This model runs without its vision encoder: turn on Image input on the Model page to send images."));
  }

  files.onchange = () => { attach([...files.files]); files.value = ""; };
  input.onpaste = (e) => {
    const list = [...(e.clipboardData?.files || [])];
    if (!list.length) return;
    e.preventDefault();
    attach(list);
  };
  let dragging = 0;
  const hasFiles = (e) => [...(e.dataTransfer?.types || [])].includes("Files");
  main.ondragenter = (e) => { if (hasFiles(e)) { dragging++; main.classList.add("drop"); } };
  main.ondragleave = () => { if (--dragging <= 0) { dragging = 0; main.classList.remove("drop"); } };
  main.ondragover = (e) => { if (hasFiles(e)) e.preventDefault(); };
  main.ondrop = (e) => {
    dragging = 0;
    main.classList.remove("drop");
    if (!hasFiles(e)) return;
    e.preventDefault();
    attach([...e.dataTransfer.files]);
  };

  function zoom(a) {
    const hd = el("div", "card-h");
    hd.append(el("h2", "", a.name), el("span", "sub", fmtBytes(a.size)), iconBtn("close", "Close", () => dialog.close(), "right"));
    let body;
    if (a.kind === "image") {
      body = el("img");
      body.src = a.data;
      body.alt = a.name;
    } else body = el("pre", "", a.text);
    dialog.replaceChildren(hd, body);
    dialog.showModal();
  }
  dialog.onclick = (e) => { if (e.target === dialog) dialog.close(); };

  // ---- the conversation
  const atEnd = () => log.scrollHeight - log.scrollTop - log.clientHeight < 60;

  function redraw(end) {
    const top = log.scrollTop, stick = end || atEnd();
    if (!chat.messages.length) {
      const box = el("div", "chat-empty"), e = engine();
      box.append(el("b", "", talks() ? `Chat with ${nameOf(e.model)}` : draws() ? `Draw with ${nameOf(e.image)}` : "Nothing to chat with yet"));
      if (!ready()) box.append(...notReady());
      else if (draws()) box.append(talks() ? `Images from ${nameOf(e.image)}` : "Each message is drawn as it is written; a language model loaded beside it would write the prompts.");
      log.replaceChildren(box);
    } else log.replaceChildren(...chat.messages.map(view));
    log.scrollTop = stick ? log.scrollHeight : top;
  }

  function view(m) {
    const v = { box: el("div", `cm ${m.role}`), body: el("div", "cm-body"), meta: el("div", "cm-meta") };
    if (m.attachments?.length) v.body.append(attachments(m.attachments));
    if (m.role === "assistant") {
      v.think = el("details", "cm-think");
      v.sum = el("summary");
      v.thought = el("div", "tx");
      v.sum.onclick = () => (v.touched = true);
      v.think.append(v.sum, v.thought);
      v.md = el("div", "md");
      v.err = el("div", "cm-err");
      v.pics = el("div", "cm-pics");
      v.body.append(v.think, v.md, v.pics, v.err);
    } else {
      v.md = el("div", "cm-text");
      v.body.append(v.md);
    }
    v.box.append(v.body, v.meta);
    views.set(m, v);
    update(m);
    return v.box;
  }

  function update(m) {
    const v = views.get(m), live = busy?.m === m;
    if (!v) return;
    if (m.role === "user") {
      v.md.textContent = m.content;
      v.md.hidden = !m.content;
    } else {
      v.think.hidden = !m.reasoning;
      if (m.reasoning) {
        const thinking = live && !m.content && !m.pictures;
        v.sum.textContent = thinking ? "Thinking…" : m.stats?.thinking ? `Thought for ${m.stats.thinking.toFixed(1)} s` : "Thoughts";
        v.thought.textContent = m.reasoning;
        if (!v.touched) v.think.open = thinking;
        if (live) v.thought.scrollTop = v.thought.scrollHeight;
      }
      v.md.replaceChildren(...markdown(m.content).map(build));
      for (const pre of v.md.querySelectorAll("pre")) {
        const wrap = el("div", "md-pre"), bar = el("div", "md-bar"), code = pre.firstChild;
        bar.append(el("span", "", code.dataset.lang || ""), iconBtn("copy", "Copy the code", (e) => copy(code.textContent, e.currentTarget)));
        pre.replaceWith(wrap);
        wrap.append(bar, pre);
      }
      if (live && !m.content && !m.reasoning && !m.pictures) v.md.append(el("span", "cm-wait"));
      v.md.hidden = !v.md.childNodes.length;
      const figs = (m.pictures || []).map(picture);
      if (figs.some((f, i) => v.pics.childNodes[i] !== f)) v.pics.replaceChildren(...figs);
      v.pics.hidden = !figs.length;
      v.err.hidden = !m.error;
      v.err.textContent = m.error || "";
    }
    v.meta.replaceChildren(info(m), actions(m));
  }

  // a picture with its prompt: an empty frame or the latest view while it is drawn
  function picture(p) {
    let f = figures.get(p);
    if (!f) {
      f = { box: el("figure", "cm-pic"), frame: el("button", "cm-img"), img: el("img"), bar: el("div", "cm-bar"), fill: el("i"), cap: el("figcaption"), info: el("span", "cm-info"), src: "" };
      f.bar.append(f.fill);
      f.frame.append(f.img, f.bar);
      f.frame.style.aspectRatio = `${p.width || 1} / ${p.height || 1}`;
      const text = el("div", "cm-prompt", p.prompt), foot = el("div", "cm-foot"), file = () => `picture-${p.seed}.jpg`;
      text.title = p.prompt;
      f.frame.onclick = () => p.data && zoom({ kind: "image", name: file(), size: p.data.length * 3 / 4, data: p.data });
      f.save = iconBtn("save", "Save the picture", () => {
        const a = el("a");
        a.href = p.data;
        a.download = file();
        a.click();
      });
      foot.append(f.info, f.save);
      f.cap.append(text, foot);
      f.box.append(f.frame, f.cap);
      figures.set(p, f);
    }
    const shot = busy?.shot?.p === p ? busy.shot : null, src = p.data || shot?.view || "";
    if (f.src !== src) f.img.src = f.src = src;
    f.img.alt = p.prompt;
    f.img.hidden = !src;
    f.frame.hidden = !src && !!p.error;
    f.frame.disabled = f.save.hidden = !p.data;
    f.bar.hidden = !shot || !!p.data;
    f.fill.style.width = `${100 * (shot?.done || 0)}%`;
    f.info.textContent = p.data ? [p.model, `${p.width} × ${p.height}`, `${p.seconds.toFixed(1)} s`, `seed ${p.seed}`].filter(Boolean).join(" · ") : p.error ? `not drawn: ${p.error}` : shot ? "drawing…" : "waiting…";
    return f.box;
  }

  let painting = 0;
  function paint(m) {
    if (painting) return;
    painting = setTimeout(() => {
      painting = 0;
      const stick = atEnd();
      update(m);
      meter();
      if (stick) log.scrollTop = log.scrollHeight;
    }, 50);
  }

  function info(m) {
    const span = el("span", "cm-info"), parts = [];
    if (busy?.m === m && !m.pictures) parts.push(generated ? `${generated} tokens…` : "waiting for the first token…");
    else if (m.role === "assistant") {
      const u = m.usage, s = m.stats;
      if (m.model) parts.push(m.model);
      if (u) parts.push(`${u.completion} tokens${u.reasoning ? `, ${u.reasoning} thinking` : ""}`);
      if (u && s && u.completion > 1 && s.seconds > 0.05) parts.push(`${((u.completion - 1) / s.seconds).toFixed(1)} tok/s`);
      if (s) parts.push(`first token ${s.first.toFixed(2)} s`);
      if (m.finish === "length") parts.push("cut off at the output limit");
      if (m.finish === "stopped") parts.push("stopped");
      if (u) span.title = `prompt ${u.prompt} tokens, reply ${u.completion}`;
    }
    span.textContent = parts.join(" · ");
    return span;
  }

  function actions(m) {
    const box = el("span", "cm-acts");
    if (busy) return box;
    if (m.content) box.append(iconBtn("copy", "Copy", (e) => copy(m.content, e.currentTarget)));
    if (chat.messages.at(-1) === m && ready()) box.append(iconBtn("redo", m.role === "assistant" ? "Regenerate" : "Reply", () => regenerate(m)));
    box.append(iconBtn("trash", "Delete this message", () => remove(m)));
    return box;
  }

  function attachments(list) {
    const box = el("div", "cm-files");
    for (const a of list) {
      let b;
      if (a.kind === "image") {
        b = el("button", "cm-img");
        const img = el("img");
        img.src = a.data;
        img.alt = a.name;
        b.append(img);
      } else {
        b = el("button", "chip");
        b.innerHTML = svg("file");
        b.append(el("span", "", a.name), el("small", "", fmtBytes(a.size)));
      }
      b.title = `${a.name} · ${fmtBytes(a.size)}`;
      b.onclick = () => zoom(a);
      box.append(b);
    }
    return box;
  }

  async function copy(text, button) {
    try {
      await navigator.clipboard.writeText(text);
      const was = button.innerHTML;
      button.innerHTML = svg("done");
      setTimeout(() => (button.innerHTML = was), 1200);
    } catch { say("The browser did not allow copying", true); }
  }

  changed(false);

  return {
    show() {   // the page opened
      refresh();
      this.render();
      if (window.matchMedia("(min-width: 761px)").matches) input.focus({ preventScroll: true });
    },
    render() {   // 4 times a second while shown: follows the engine
      const e = engine(), key = JSON.stringify([e.status, e.label, e.model, e.image, st.hello?.ctx, st.hello?.vision]);
      if (key === shownEngine) return;
      shownEngine = key;
      if (!chat.messages.length) redraw();
      else for (const m of chat.messages) if (views.has(m)) views.get(m).meta.replaceChildren(info(m), actions(m));
      showDrafts();
      composer();
      recount();
    },
  };
}
