import * as backend from "./backend.js";
import { $, el, percent, plural } from "./dom.js";
import { checksBlock, sourcesBlock, stepsBlock, wordsBlock } from "./inside.js";
import { fillModels, startLab } from "./lab.js";

// Views -----------------------------------------------------------------------------------

const views = { ask: null, tests: loadTests, lab: startLab, runs: loadRuns };

function show() {
  const name = location.hash.slice(1) in views ? location.hash.slice(1) : "ask";
  for (const view of document.querySelectorAll(".view")) view.hidden = view.id !== name;
  for (const link of document.querySelectorAll("nav a")) {
    if (link.hash === `#${name}`) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  views[name]?.();
  scrollTo(0, 0);
}
addEventListener("hashchange", show);

// Asking ----------------------------------------------------------------------------------

let conversation = crypto.randomUUID();
let current = null;
const empty = () => el("p", { className: "quiet", textContent: "Ask something, and each step appears here while it runs." });

function drawInside(run) {
  const { answer } = run;
  $("inside").replaceChildren(...[
    answer?.question && answer.question !== run.question
      ? el("p", { className: "block" }, el("strong", { textContent: "Searched for: " }), answer.question) : null,
    run.spans.length ? stepsBlock(run.spans) : null,
    answer?.status === "answered" ? checksBlock(answer) : null,
    answer?.status === "answered" ? wordsBlock(answer) : null,
    answer?.sources?.length ? sourcesBlock(answer) : null,
  ].filter(Boolean));
}

function select(run) {
  current = run;
  for (const node of document.querySelectorAll(".reply")) node.classList.toggle("open", node === run.node);
  drawInside(run);
}

function fillText(run) {
  const parts = run.text.split(/(\[\d+(?:\s*,\s*\d+)*\])/);
  run.node.querySelector(".text").replaceChildren(...parts.map((part) => {
    const match = part.match(/^\[(\d+)/);
    if (!match || !run.answer) return part;
    return el("button", {
      type: "button", className: "cite", textContent: part, title: "Show this source",
      onclick: () => {
        select(run);
        for (const s of document.querySelectorAll(".source")) s.classList.toggle("lit", s.dataset.number === match[1]);
        const source = document.querySelector(".source.lit");
        source?.scrollIntoView({ block: "nearest" });
        source?.focus({ preventScroll: true });
      },
    });
  }));
}

function finish(run, answer) {
  run.answer = answer;
  run.text = answer.text;
  const text = run.node.querySelector(".text");
  text.classList.remove("waiting");
  text.removeAttribute("aria-busy");
  fillText(run);
  const doubt = (answer.words || []).reduce((least, w) => (w[1] < least[1] ? w : least), ["", 1]);
  run.node.querySelector(".meta").replaceChildren(...[
    answer.status !== "answered" ? null
      : answer.verified ? el("span", { className: "ok", textContent: "✓ Passed the checks" })
      : el("span", { className: "bad", textContent: "! A check failed. Read the sources." }),
    answer.cached_from ? el("span", { textContent: `From the cache: “${answer.cached_from}”` }) : null,
    doubt[1] < 0.5 ? el("span", { textContent: `Least sure of “${doubt[0]}”, ${percent(doubt[1])}` }) : null,
    run.spans.length ? el("button", {
      type: "button", className: "plain", textContent: "Look inside",
      onclick: () => { select(run); $("inside-title").focus(); $("inside-title").scrollIntoView({ block: "start" }); },
    }) : null,
    ...(answer.suggestions || []).map(({ question, mode }) =>
      el("button", { type: "button", className: "plain", textContent: question, onclick: () => ask(question, mode) })),
  ].filter(Boolean));
  if (current === run) drawInside(run);
}

async function ask(question, mode) {
  if ($("send").disabled) return;
  $("welcome").hidden = true;
  const run = { question, spans: [], text: "", answer: null };
  // Screen readers wait for the whole answer instead of reading every piece of it.
  run.node = el("div", { className: "reply" }, el("div", { className: "text waiting", ariaBusy: "true" }), el("div", { className: "meta" }));
  run.node.addEventListener("click", (event) => { if (!event.target.closest("button")) select(run); });
  $("messages").append(el("div", { className: "mine", textContent: question }), run.node);
  run.node.scrollIntoView({ block: "end" });
  select(run);
  $("send").disabled = true;
  try {
    await backend.ask(question, mode, conversation, (kind, data) => {
      if (kind === "span") { run.spans.push(data); if (current === run) drawInside(run); }
      else if (kind === "token") { run.text += data; fillText(run); }
      else if (kind === "replace") { run.text = data; fillText(run); }
      else if (kind === "answer") finish(run, data);
      $("messages").scrollTop = $("messages").scrollHeight;
    });
    if (!run.answer) throw new Error("The connection closed before the answer was finished.");
  } catch (error) {
    finish(run, { text: error.message, status: "error", sources: [], check: { cited: [] }, question });
  } finally {
    $("send").disabled = false;
  }
}

function askAbout(question, mode) {
  document.querySelector(`[name=mode][value=${mode}]`).checked = true;
  ask(question, mode);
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
  backend.forget(conversation);
  conversation = crypto.randomUUID();
  for (const node of [...$("messages").children]) if (node.id !== "welcome") node.remove();
  $("welcome").hidden = false;
  $("inside").replaceChildren(empty());
  $("question").focus();
});

function welcome(profile, documents) {
  $("welcome-title").textContent = profile.title;
  $("welcome-intro").textContent = profile.intro;
  $("starters").replaceChildren(...profile.starters.map(({ question, mode, why }) => el("li", {},
    el("button", { type: "button", onclick: () => askAbout(question, mode) },
      el("span", { textContent: question }), el("span", { textContent: why })))));
  if (!profile.starters.length) {
    $("starters").replaceChildren(...documents.slice(0, 12).map((d) => el("li", { className: "quiet", textContent: d.title })));
  }
}

// Tests -----------------------------------------------------------------------------------

const marks = { right: ["✓", "right"], wrong: ["✗", "wrong"], abstained: ["–", "said it couldn't find it"], error: ["!", "failed"] };
let suites = null;

async function loadTests() {
  if (suites) return;
  suites = await backend.tests();
  if (!suites.length) {
    $("tests-count").textContent = "No results yet. Run: glassbox eval-answers --save";
    return;
  }
  $("tests-filter").hidden = false;
  const kinds = [...new Set(suites.flatMap((s) => s.rows.map((r) => r.kind)))];
  $("tests-kind").append(...kinds.map((kind) => el("option", { value: kind, textContent: kind })));
  $("tests-kind").addEventListener("change", drawTests);
  $("tests-grade").addEventListener("change", drawTests);
  drawTests();
}

function drawTests() {
  const kind = $("tests-kind").value, wanted = $("tests-grade").value;
  const rows = suites.flatMap((s) => s.rows.map((row) => ({ ...row, mode: s.mode })))
    .filter((r) => (!kind || r.kind === kind) && (!wanted || (wanted === "right") === (r.grade === "right")));
  const right = rows.filter((r) => r.grade === "right").length;
  $("tests-count").textContent = `${plural(rows.length, "question")}, ${right} right, answered by ${suites[0].model}.`;
  $("test-list").tBodies[0].replaceChildren(...rows.map((r) => el("tr", {},
    el("td", { className: r.grade === "right" ? "mark ok" : "mark bad", textContent: marks[r.grade][0], ariaLabel: marks[r.grade][1] }),
    el("td", {}, el("button", {
      type: "button", className: "row", textContent: r.question,
      onclick: () => { location.hash = "ask"; askAbout(r.question, r.mode); },
    }), el("small", { textContent: r.kind })),
    el("td", { textContent: r.answer }),
    el("td", { textContent: r.expected || "no answer" }))));
}

// Runs ------------------------------------------------------------------------------------

async function loadRuns() {
  const runs = await backend.runs();
  $("run-list").tBodies[0].replaceChildren(...runs.map((run) => el("tr", {},
    el("td", {}, el("button", { type: "button", className: "row", textContent: run.title, onclick: () => openRun(run.id) })),
    el("td", { textContent: run.kind === "rag" ? "Search" : "Agent" }),
    el("td", { className: "n", textContent: (run.ms / 1000).toFixed(1) }),
    el("td", { className: "n", textContent: run.input_tokens.toLocaleString("en") }),
    el("td", { className: "n", textContent: run.output_tokens.toLocaleString("en") }))));
  if (!runs.length) $("run-detail").replaceChildren(el("p", { className: "quiet", textContent: "Nothing yet. Ask a question first." }));
  else openRun(runs[0].id);
}

async function openRun(id) {
  const run = await backend.run(id);
  $("run-detail").replaceChildren(el("h3", { textContent: run.title }), stepsBlock(run.spans));
}

// Start -----------------------------------------------------------------------------------

try {
  const status = await backend.status();
  $("status").textContent = status.demo ? `Recorded with ${status.model}`
    : `${status.model}${status.hosted ? " (hosted)" : " on this machine"} · ${plural(status.documents.length, "document")}, ${plural(status.chunks, "chunk")}`;
  $("demo").hidden = !status.demo;
  welcome(status.profile, status.documents);
  fillModels(status.lab);
} catch (error) {
  $("status").textContent = error.message;
}
$("inside").replaceChildren(empty());
show();
