// What the model has in mind: a card in the corner of every page, with the mode (the dream setting: one picture that goes on
// changing, or a new one each time) and the latest frame (F_DRAW with `dream`, the stream's id), each fading into the next.
// Only with a projection loaded (the hello's dream).
import { st } from "./state.js";

const MODES = [["off", "Off"], ["continuous", "Continuous", "One picture that goes on changing as the reply does"],
  ["snapshots", "Snapshots", "A new picture each time, from the same noise"]];

const el = (tag, cls, text) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
};

export function dreamCard() {
  const card = el("div", "dream none"), head = el("div", "dream-h"), name = el("span", "", "In mind"), seg = el("div", "seg"), frame = el("button", "dream-f none");
  const buttons = MODES.map(([value, text, title]) => {
    const b = el("button", "", text);
    b.value = value;
    if (title) b.title = title;
    b.onclick = () => fetch("/settings", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ dream: value }) });
    return b;
  });
  seg.append(...buttons);
  head.append(name, seg);
  card.append(head, frame);
  frame.title = "Larger or smaller";
  frame.setAttribute("aria-label", "What the model has in mind: larger or smaller");
  frame.onclick = () => card.classList.toggle("large");
  document.body.append(card);
  let mode = "off";

  function config(items) {
    mode = items.find((s) => s.key === "dream")?.value || "off";
    buttons.forEach((b) => {
      b.classList.toggle("on", b.value === mode);
      b.setAttribute("aria-pressed", String(b.value === mode));
    });
    if (mode === "off") {
      frame.replaceChildren();
      frame.classList.add("none");
      name.textContent = "In mind";
    }
  }

  function hello() { card.classList.toggle("none", !st.hello?.dream); }

  function show(j) {
    if (mode === "off") return;
    const img = el("img");
    img.alt = "";
    img.src = `data:image/jpeg;base64,${j.jpeg}`;
    name.textContent = `In mind · #${j.dream}`;
    img.decode().then(() => {
      frame.classList.remove("none");
      frame.append(img);
      img.getBoundingClientRect();   // the fade starts from nothing
      img.classList.add("in");
      setTimeout(() => { while (frame.firstChild !== img && img.isConnected) frame.firstChild.remove(); }, 900);
    }, () => {});
  }

  return { config, hello, show };
}
