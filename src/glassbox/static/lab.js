// The Model lab: a small transformer, opened up.

import * as backend from "./backend.js";
import { $, el, percent } from "./dom.js";

let guess = null;
let started = false;
let timer = 0;
let call = null;
const visible = (piece) => piece.replaceAll("\n", "⏎").replaceAll(" ", "·");
const body = () => ({
  text: $("lab-text").value, model: $("lab-model").value,
  temperature: +$("temperature").value, top_k: +$("top-k").value, top_p: +$("top-p").value,
});

async function update() {
  for (const id of ["temperature", "top-k", "top-p"]) $(`${id}-out`).textContent = $(id).value;
  if ($("top-k").value === "0") $("top-k-out").textContent = "off";
  call?.abort();
  call = new AbortController();
  const { signal } = call;
  try {
    const [tokens, next] = await Promise.all([backend.lab.tokens(body(), signal), backend.lab.next(body(), signal)]);
    if (signal.aborted) return;
    guess = next;
    $("token-count").textContent = `${tokens.ids.length} for ${body().text.length} characters`;
    $("tokens").replaceChildren(...tokens.pieces.map((p, i) => el("span", { textContent: visible(p), title: `Token ${tokens.ids[i]}` })));
    drawNext();
    drawAttention();
  } catch (error) {
    if (error.name !== "AbortError") $("kept").textContent = error.message;
  }
}

function drawNext() {
  $("kept").textContent = guess.kept === 1 ? "These settings always take the most likely token."
    : `These settings leave ${guess.kept} of 1,024 tokens to choose from.`;
  const top = guess.top[0].p;
  $("next").tBodies[0].replaceChildren(...guess.top.slice(0, 10).map(({ piece, p }) => {
    const bar = el("div", { className: "bar" });
    bar.style.width = `${(p / top) * 100}%`;
    return el("tr", {},
      el("td", { className: "name" }, el("button", {
        type: "button", className: "token", textContent: visible(piece), title: "Add it to the text",
        onclick: () => { $("lab-text").value += piece; update(); },
      })), el("td", {}, bar), el("td", { className: "n", textContent: `${(p * 100).toFixed(1)}%` }));
  }));
}

/** A triangle of squares. Point at one, or move around with the arrow keys. */
function drawAttention() {
  const weights = guess.attention[+$("layer").value][+$("head").value];
  const from = Math.max(0, guess.pieces.length - 16);
  const pieces = guess.pieces.slice(from);
  const grid = $("attention");
  grid.style.gridTemplateColumns = `4.5rem repeat(${pieces.length}, minmax(0, 1fr))`;
  const cells = new Map();
  const nodes = [];
  let at = [pieces.length - 1, 0];
  const pick = (row, column) => {
    if (!cells.has(`${row} ${column}`)) return;
    cells.get(at.join(" "))?.classList.remove("picked");
    at = [row, column];
    cells.get(at.join(" ")).classList.add("picked");
    $("attention-tip").textContent = `“${visible(pieces[row])}” draws ${percent(weights[row + from][column + from])} from “${visible(pieces[column])}”`;
  };
  pieces.forEach((piece, row) => {
    nodes.push(el("span", { className: "label", textContent: visible(piece) }));
    pieces.forEach((_, column) => {
      const cell = el("i");
      if (column <= row) {
        cell.style.background = `rgb(var(--heat) / ${0.06 + 0.94 * Math.sqrt(weights[row + from][column + from])})`;
        cell.addEventListener("pointerenter", () => pick(row, column));
        cell.addEventListener("click", () => pick(row, column));
        cells.set(`${row} ${column}`, cell);
      }
      nodes.push(cell);
    });
  });
  grid.replaceChildren(...nodes);
  grid.onfocus = () => pick(...at);
  grid.onkeydown = (event) => {
    const step = { ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] }[event.key];
    if (!step) return;
    event.preventDefault();
    pick(at[0] + step[0], at[1] + step[1]);
  };
}

export function fillModels(names) {
  $("lab-missing").hidden = names.length > 0;
  $("lab-body").hidden = names.length === 0;
  $("lab-model").append(...names.sort((a) => (a === "shakespeare" ? -1 : 1)).map((name) =>
    el("option", { value: name, textContent: name === "alice" ? "Alice (LoRA)" : "Shakespeare" })));
}

export function startLab() {
  if (started || !$("lab-model").options.length) return;
  started = true;
  $("layer").append(...[0, 1, 2, 3].map((i) => el("option", { value: i, textContent: i + 1 })));
  $("head").append(...[0, 1, 2, 3].map((i) => el("option", { value: i, textContent: i + 1 })));
  for (const id of ["lab-text", "temperature", "top-k", "top-p"]) {
    $(id).addEventListener("input", () => { clearTimeout(timer); timer = setTimeout(update, 120); });
  }
  $("lab-model").addEventListener("change", update);
  $("layer").addEventListener("change", drawAttention);
  $("head").addEventListener("change", drawAttention);
  $("write").addEventListener("click", async () => {
    $("write").disabled = true;
    try {
      const { text } = await backend.lab.generate({ ...body(), tokens: 80 });
      $("written").textContent = $("lab-text").value + text;
    } catch (error) {
      $("written").textContent = error.message;
    } finally {
      $("write").disabled = false;
    }
  });
  update();
}
