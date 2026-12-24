const $ = (id) => document.getElementById(id);

/** Make an element. Text always goes in as text, never as HTML. */
function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (key in node) node[key] = value;
    else node.setAttribute(key, value);
  }
  node.append(...children.filter((c) => c !== null && c !== undefined));
  return node;
}

async function api(path, body, signal) {
  const response = await fetch(path, body && {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal,
  });
  if (!response.ok) {
    const detail = (await response.json().catch(() => ({}))).detail;
    throw new Error(typeof detail === "string" ? detail : `The server answered ${response.status}`);
  }
  return response;
}

// Views -----------------------------------------------------------------------------------

function show() {
  const name = ["ask", "lab", "runs"].includes(location.hash.slice(1)) ? location.hash.slice(1) : "ask";
  for (const view of document.querySelectorAll(".view")) view.hidden = view.id !== name;
  for (const link of document.querySelectorAll("nav a")) {
    if (link.hash === `#${name}`) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  if (name === "runs") loadRuns();
  if (name === "lab") startLab();
  scrollTo(0, 0);
}
addEventListener("hashchange", show);

// Steps, sources and checks ---------------------------------------------------------------

const seconds = (ms) => (ms >= 995 ? `${(ms / 1000).toFixed(1)} s` : ms >= 1 ? `${Math.round(ms)} ms` : "<1 ms");

function note(span) {
  const a = span.attrs;
  if (span.error) return span.error;
  if (a.output_tokens !== undefined) return `${a.model}: ${a.input_tokens} tokens in, ${a.output_tokens} out`;
  if (a.hit !== undefined) return a.hit ? `reused an answer, similarity ${a.similarity}` : "nothing similar";
  if (a.found) return `${a.found.join(" + ")} passage${a.found.join() === "1" ? "" : "s"}`;
  if (a.kept !== undefined) return `${a.rankings} rankings into ${a.kept} passages`;
  if (a.passages) return `${a.passages} passages read by ${a.model.split("/").pop()}`;
  if (a.relevant !== undefined) return `best score ${a.best}, limit ${a.threshold}`;
  if (a.sources) return `${a.sources.length} source${a.sources.length === 1 ? "" : "s"}`;
  if (a.arguments) return Object.values(a.arguments).join(", ");
  return "";
}

function detail(span) {
  const a = span.attrs;
  if (a.prompt) {
    const calls = (a.tool_calls || []).map((c) => `→ ${c.name}(${JSON.stringify(c.arguments)})`).join("\n");
    return a.prompt.map((m) => `[${m.role}]\n${m.content}`).join("\n\n") +
      `\n\n[reply]\n${[a.reply, calls].filter(Boolean).join("\n")}`;
  }
  if (a.result !== undefined) return `${JSON.stringify(a.arguments || {}, null, 1)}\n\n${a.result}`;
  return JSON.stringify(a, null, 1);
}

function stepsBlock(spans) {
  const total = Math.max(...spans.map((s) => s.start_ms + s.ms), 1);
  const body = el("tbody");
  for (const span of [...spans].sort((a, b) => a.start_ms - b.start_ms || a.depth - b.depth)) {
    const bar = el("i");
    bar.style.left = `${Math.min(99, (span.start_ms / total) * 100)}%`;
    bar.style.width = `${Math.min(100 - (span.start_ms / total) * 100, (span.ms / total) * 100)}%`;
    const more = el("tr", { className: "detail", hidden: true },
      el("td", { colSpan: 3 }, el("pre", { textContent: detail(span) })));
    const button = el("button", {
      type: "button", className: "row", ariaExpanded: "false",
      onclick: () => { more.hidden = !more.hidden; button.ariaExpanded = String(!more.hidden); },
    }, span.name, el("small", { textContent: note(span).slice(0, 110) }));
    const name = el("td", {}, button);
    name.style.paddingLeft = `${span.depth * 1.1}rem`;
    body.append(el("tr", { className: span.error || span.attrs.failed ? "failed" : "" },
      name, el("td", { className: "track" }, el("div", { className: "lane" }, bar)),
      el("td", { className: "n", textContent: seconds(span.ms) })), more);
  }
  return el("section", { className: "block" }, el("h3", { textContent: `Steps, ${seconds(total)}` }),
    el("table", { className: "steps" }, body));
}

function checksBlock(answer) {
  const c = answer.check;
  const line = (good, text) => el("li", { className: good ? "ok" : "bad", textContent: text });
  return el("section", { className: "block" }, el("h3", { textContent: "Checks" }), el("ul", { className: "checks" },
    c.quote ? line(c.quote_found, c.quote_found ? "Its quote is in the sources, word for word" : `This quote isn't in the sources: “${c.quote}”`) : null,
    c.empty ? line(false, "The answer has no words in it") : null,
    c.from_tools.length ? line(true, `From a calculation or query: ${c.from_tools.join(", ")}`) : null,
    c.from_tools.length && !c.cited.length ? null : line(c.cited.length > 0, c.cited.length ? `Cites source ${c.cited.join(", ")}` : "Cites no source"),
    line(!c.unknown_citations.length, c.unknown_citations.length ? `Cites a source that doesn't exist: ${c.unknown_citations.join(", ")}` : "Every cited source exists"),
    line(!c.unsupported_numbers.length, c.unsupported_numbers.length ? `Not in the sources: ${c.unsupported_numbers.join(", ")}` : "Every number is in the sources"),
    line(!c.weak_sentences.length, c.weak_sentences.length ? `Shares few words with the sources: ${c.weak_sentences.join(" ")}` : "Every sentence overlaps with the sources")));
}

/** Highlight the quote the answer rests on. Matches words, whatever is between them. */
function markQuote(text, quote) {
  const words = (quote || "").match(/[\p{L}\p{N}]+/gu);
  if (!words) return [text];
  const found = new RegExp(words.join("[^\\p{L}\\p{N}]+"), "iu").exec(text);
  if (!found) return [text];
  const end = found.index + found[0].length;
  return [text.slice(0, found.index), el("mark", { textContent: found[0] }), text.slice(end)];
}

function sourcesBlock(answer) {
  const names = { keywords: "keywords", vectors: "vectors", fused: "fused", rerank: "reranker" };
  return el("section", { className: "block" }, el("h3", { textContent: "Sources the model read" }),
    ...answer.sources.map((s) => el("article", {
      className: `source ${answer.check.cited.includes(s.number) ? "" : "unused"}`, "data-number": s.number,
    }, el("h4", { textContent: `[${s.number}] ${s.heading}` }),
      el("div", { className: "scores" }, ...Object.entries(names).filter(([k]) => k in s.stages)
        .map(([k, label]) => el("span", { textContent: `${label} ${s.stages[k].toFixed(k === "fused" ? 3 : 2)}` }))),
      el("p", {}, ...markQuote(s.text, answer.check.quote)))));
}

function drawInside(run) {
  const parts = [];
  if (run.answer?.question && run.answer.question !== run.question) {
    parts.push(el("p", { className: "block" }, el("strong", { textContent: "Searched for: " }), run.answer.question));
  }
  if (run.spans.length) parts.push(stepsBlock(run.spans));
  if (run.answer?.status === "answered") parts.push(checksBlock(run.answer));
  if (run.answer?.sources.length) parts.push(sourcesBlock(run.answer));
  $("inside").replaceChildren(...parts);
}

// Asking ----------------------------------------------------------------------------------

const starters = [
  ["How much spare fuel must a field party carry?", "rag", "two policies, one current"],
  ["My toes went white and numb outside. What should I do?", "rag", "different words"],
  ["What is the name of the supply ship?", "rag", "not in the handbook"],
  ["How many litres of fuel were used in total in August 2025?", "agent", "SQL"],
  ["How many days would full fuel tanks last at the summer rate of use?", "agent", "search and arithmetic"],
];
let conversation = crypto.randomUUID();
let current = null;

function select(run) {
  current = run;
  for (const node of document.querySelectorAll(".reply")) node.classList.toggle("open", node === run.node);
  drawInside(run);
}

function fillText(run) {
  const target = run.node.querySelector(".text");
  const parts = run.text.split(/(\[\d+(?:\s*,\s*\d+)*\])/);
  target.replaceChildren(...parts.map((part) => {
    const match = part.match(/^\[(\d+)/);
    if (!match || !run.answer) return part;
    return el("button", {
      type: "button", className: "cite", textContent: part, title: "Show this source",
      onclick: (event) => {
        event.stopPropagation();
        select(run);
        for (const s of document.querySelectorAll(".source")) s.classList.toggle("lit", s.dataset.number === match[1]);
        document.querySelector(".source.lit")?.scrollIntoView({ block: "nearest" });
      },
    });
  }));
}

function finish(run, answer) {
  run.answer = answer;
  run.text = answer.text;
  run.node.querySelector(".text").classList.remove("waiting");
  fillText(run);
  const meta = run.node.querySelector(".meta");
  const items = [];
  if (answer.status === "answered") {
    items.push(answer.verified ? el("span", { className: "ok", textContent: "✓ Passed the checks" })
      : el("span", { className: "bad", textContent: "! A check failed. Read the sources." }));
  }
  if (answer.cached_from) items.push(el("span", { textContent: `From the cache: “${answer.cached_from}”` }));
  meta.replaceChildren(...items);
  if (current === run) drawInside(run);
}

async function ask(question, mode) {
  $("welcome").hidden = true;
  const run = { question, spans: [], text: "", answer: null };
  run.node = el("div", { className: "reply", onclick: () => select(run) },
    el("div", { className: "text waiting" }), el("div", { className: "meta" }));
  $("messages").append(el("div", { className: "mine", textContent: question }), run.node);
  run.node.scrollIntoView({ block: "end" });
  select(run);
  $("send").disabled = true;
  try {
    const response = await api("api/ask", { question, mode, conversation });
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += value;
      const blocks = buffer.split("\n\n");
      buffer = blocks.pop();
      for (const block of blocks) {
        const [, kind, data] = block.match(/^event: (\w+)\ndata: (.*)$/s);
        const value = JSON.parse(data);
        if (kind === "span") { run.spans.push(value); if (current === run) drawInside(run); }
        else if (kind === "token") { run.text += value; fillText(run); }
        else if (kind === "replace") { run.text = value; fillText(run); }
        else if (kind === "answer") finish(run, value);
      }
      $("messages").scrollTop = $("messages").scrollHeight;
    }
    if (!run.answer) throw new Error("The connection closed before the answer was finished.");
  } catch (error) {
    finish(run, { text: error.message, status: "error", sources: [], check: { cited: [] }, question });
  } finally {
    $("send").disabled = false;
  }
}

$("ask-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const question = $("question").value.trim();
  if (!question || $("send").disabled) return;
  $("question").value = "";
  ask(question, new FormData(event.target).get("mode"));
});
$("question").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    $("ask-form").requestSubmit();
  }
});
$("clear").addEventListener("click", () => {
  if ($("send").disabled) return;
  fetch(`api/conversations/${conversation}`, { method: "DELETE" });
  conversation = crypto.randomUUID();
  for (const node of [...$("messages").children]) if (node.id !== "welcome") node.remove();
  $("welcome").hidden = false;
  $("inside").replaceChildren(el("p", { className: "quiet", textContent: "Ask something, and each step appears here while it runs." }));
  $("question").focus();
});
$("starters").append(...starters.map(([question, mode, why]) => el("li", {}, el("button", {
  type: "button",
  onclick: () => { document.querySelector(`[name=mode][value=${mode}]`).checked = true; ask(question, mode); },
}, el("span", { textContent: question }), el("span", { textContent: why })))));

// Runs ------------------------------------------------------------------------------------

async function loadRuns() {
  const runs = await (await api("api/traces")).json();
  $("run-list").tBodies[0].replaceChildren(...runs.map((run) => el("tr", {},
    el("td", {}, el("button", { type: "button", className: "row", textContent: run.title, onclick: () => openRun(run.id) })),
    el("td", { textContent: run.kind === "rag" ? "Handbook" : "Agent" }),
    el("td", { className: "n", textContent: (run.ms / 1000).toFixed(1) }),
    el("td", { className: "n", textContent: run.input_tokens.toLocaleString("en") }),
    el("td", { className: "n", textContent: run.output_tokens.toLocaleString("en") }))));
  if (!runs.length) $("run-detail").replaceChildren(el("p", { className: "quiet", textContent: "Nothing yet. Ask a question first." }));
  else openRun(runs[0].id);
}

async function openRun(id) {
  const run = await (await api(`api/traces/${id}`)).json();
  $("run-detail").replaceChildren(el("h3", { textContent: run.title }), stepsBlock(run.spans));
}

// Model lab -------------------------------------------------------------------------------

let guess = null;
let labStarted = false;
let labTimer = 0;
let labCall = null;
const visible = (piece) => piece.replaceAll("\n", "⏎").replaceAll(" ", "·");
const labBody = () => ({
  text: $("lab-text").value, model: $("lab-model").value,
  temperature: +$("temperature").value, top_k: +$("top-k").value, top_p: +$("top-p").value,
});

async function updateLab() {
  for (const id of ["temperature", "top-k", "top-p"]) $(`${id}-out`).textContent = $(id).value;
  if ($("top-k").value === "0") $("top-k-out").textContent = "off";
  labCall?.abort();
  labCall = new AbortController();
  try {
    const [tokens, next] = await Promise.all(["tokens", "next"].map(async (path) =>
      (await api(`api/lab/${path}`, labBody(), labCall.signal)).json()));
    guess = next;
    $("token-count").textContent = `${tokens.ids.length} for ${labBody().text.length} characters`;
    $("tokens").replaceChildren(...tokens.pieces.map((p, i) => el("span", { textContent: visible(p), title: `Token ${tokens.ids[i]}` })));
    drawNext();
    drawAttention();
  } catch (error) {
    if (error.name !== "AbortError") $("kept").textContent = error.message;
  }
}

function drawNext() {
  $("kept").textContent = guess.kept === 1 ? "These settings leave one token to choose from."
    : `These settings leave ${guess.kept} of 1,024 tokens to choose from.`;
  const top = guess.top[0].p;
  $("next").tBodies[0].replaceChildren(...guess.top.slice(0, 10).map(({ piece, p }) => {
    const bar = el("div", { className: "bar" });
    bar.style.width = `${(p / top) * 100}%`;
    return el("tr", { title: `${visible(piece)}: ${(p * 100).toFixed(1)}%` },
      el("td", { className: "name" }, el("button", {
        type: "button", className: "token", textContent: visible(piece),
        onclick: () => { $("lab-text").value += piece; updateLab(); },
      })), el("td", {}, bar), el("td", { className: "n", textContent: `${(p * 100).toFixed(1)}%` }));
  }));
}

function drawAttention() {
  const weights = guess.attention[+$("layer").value][+$("head").value];
  const from = Math.max(0, guess.pieces.length - 16);
  const pieces = guess.pieces.slice(from);
  const grid = $("attention");
  grid.style.gridTemplateColumns = `4.5rem repeat(${pieces.length}, minmax(0, 1fr))`;
  const cells = [];
  pieces.forEach((piece, row) => {
    cells.push(el("span", { className: "label", textContent: visible(piece) }));
    pieces.forEach((other, column) => {
      const cell = el("i");
      if (column <= row) {
        const weight = weights[row + from][column + from];
        cell.style.background = `rgb(var(--heat) / ${0.06 + 0.94 * Math.sqrt(weight)})`;
        const text = `“${visible(piece)}” draws ${(weight * 100).toFixed(0)}% from “${visible(other)}”`;
        cell.title = text;
        cell.addEventListener("pointerenter", () => { $("attention-tip").textContent = text; });
      }
      cells.push(cell);
    });
  });
  grid.replaceChildren(...cells);
}

function startLab() {
  if (labStarted || !$("lab-model").options.length) return;
  labStarted = true;
  $("layer").append(...[0, 1, 2, 3].map((i) => el("option", { value: i, textContent: i + 1 })));
  $("head").append(...[0, 1, 2, 3].map((i) => el("option", { value: i, textContent: i + 1 })));
  for (const id of ["lab-text", "temperature", "top-k", "top-p"]) {
    $(id).addEventListener("input", () => { clearTimeout(labTimer); labTimer = setTimeout(updateLab, 120); });
  }
  $("lab-model").addEventListener("change", updateLab);
  $("layer").addEventListener("change", drawAttention);
  $("head").addEventListener("change", drawAttention);
  $("write").addEventListener("click", async () => {
    $("write").disabled = true;
    try {
      const { text } = await (await api("api/lab/generate", { ...labBody(), tokens: 80 })).json();
      $("written").textContent = $("lab-text").value + text;
    } catch (error) {
      $("written").textContent = error.message;
    } finally {
      $("write").disabled = false;
    }
  });
  updateLab();
}

// Start -----------------------------------------------------------------------------------

try {
  const status = await (await api("api/status")).json();
  $("status").textContent = `${status.model}${status.hosted ? " (hosted)" : " on this machine"} · ${status.documents.length} documents, ${status.chunks} chunks`;
  $("lab-missing").hidden = status.lab.length > 0;
  $("lab-body").hidden = status.lab.length === 0;
  $("lab-model").append(...status.lab.sort((a) => (a === "shakespeare" ? -1 : 1)).map((name) =>
    el("option", { value: name, textContent: name === "alice" ? "Alice (LoRA)" : "Shakespeare" })));
} catch (error) {
  $("status").textContent = error.message;
}
show();
