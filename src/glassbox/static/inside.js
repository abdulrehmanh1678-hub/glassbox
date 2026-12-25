// What happened on the way to an answer: steps, checks, sources and the odds of each word.

import { el, percent, plural, seconds } from "./dom.js";

function note(span) {
  const a = span.attrs;
  if (span.error) return span.error;
  if (a.output_tokens !== undefined) return `${a.model}: ${a.input_tokens} tokens in, ${a.output_tokens} out`;
  if (a.hit !== undefined) return a.hit ? `reused an answer, similarity ${a.similarity}` : "nothing similar";
  if (a.links) return a.links.length ? a.links.map((k) => k.name).join(", ") : "no name worth looking up";
  if (a.found) return `${a.found.join(" + ")} passage${a.found.join() === "1" ? "" : "s"}`;
  if (a.kept !== undefined) return `${a.rankings} rankings into ${a.kept} passages`;
  if (a.passages) return `${a.passages} passages read by ${a.model.split("/").pop()}`;
  if (a.relevant !== undefined) return `best score ${a.best}, limit ${a.threshold}`;
  if (a.sources) return plural(a.sources.length, "source");
  if (a.missing?.length) return `the answer lacks ${a.missing.join(" and ")}`;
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
  if (a.links) return a.links.map((k) => `${k.from}\n  ${k.name} → ${k.to}`).join("\n\n") || "No link made a better answer.";
  if (a.result !== undefined) return `${JSON.stringify(a.arguments || {}, null, 1)}\n\n${a.result}`;
  return JSON.stringify(a, null, 1);
}

export function stepsBlock(spans) {
  const total = Math.max(...spans.map((s) => s.start_ms + s.ms), 1);
  const body = el("tbody");
  for (const span of [...spans].sort((a, b) => a.start_ms - b.start_ms || a.depth - b.depth)) {
    const bar = el("i");
    bar.style.left = `${Math.min(99, (span.start_ms / total) * 100)}%`;
    bar.style.width = `${Math.min(100 - (span.start_ms / total) * 100, (span.ms / total) * 100)}%`;
    const more = el("tr", { className: "detail", hidden: true },
      el("td", { colSpan: 3 }, el("pre", { textContent: detail(span), tabIndex: 0 })));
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

export function checksBlock(answer) {
  const c = answer.check;
  const line = (good, text) => el("li", { className: good ? "ok" : "bad", textContent: text });
  return el("section", { className: "block" }, el("h3", { textContent: "Checks" }), el("ul", { className: "checks" },
    c.quote ? line(c.quote_found, c.quote_found ? "Its quote is in the sources, word for word" : `This quote isn't in the sources: “${c.quote}”`) : null,
    c.missing.length ? line(false, `The question asks for ${c.missing.join(" and ")}, and the answer has none`) : null,
    c.empty ? line(false, "The answer has no words in it") : null,
    c.from_tools.length ? line(true, `From a calculation or query: ${c.from_tools.join(", ")}`) : null,
    c.from_tools.length && !c.cited.length ? null : line(c.cited.length > 0, c.cited.length ? `Cites source ${c.cited.join(", ")}` : "Cites no source"),
    line(!c.unknown_citations.length, c.unknown_citations.length ? `Cites a source that doesn't exist: ${c.unknown_citations.join(", ")}` : "Every cited source exists"),
    line(!c.unsupported_numbers.length, c.unsupported_numbers.length ? `Not in the sources: ${c.unsupported_numbers.join(", ")}` : "Every number is in the sources"),
    line(!c.unsupported_names.length, c.unsupported_names.length ? `Not in the sources: ${c.unsupported_names.join(", ")}` : "Every name is in the sources"),
    line(!c.weak_sentences.length, c.weak_sentences.length ? `Shares few words with the sources: ${c.weak_sentences.join(" ")}` : "Every sentence overlaps with the sources")));
}

/** Each word of the answer, shaded by how likely the model found it. */
export function wordsBlock(answer) {
  if (!answer.words?.length) return null;
  const tip = el("p", { className: "tip", role: "status", textContent: "Pick a word to see what else the model considered." });
  return el("section", { className: "block" }, el("h3", { textContent: "How sure the model was" }),
    el("p", { className: "words" }, ...answer.words.flatMap(([word, p, others]) => {
      const say = () => { tip.textContent = `“${word}”: ${percent(p)}${others ? `. It also considered ${others}` : ""}`; };
      const button = el("button", { type: "button", textContent: word, onclick: say, onpointerenter: say, onfocus: say });
      button.style.setProperty("--doubt", (1 - p).toFixed(2));
      return [button, " "];
    })), tip);
}

/** Highlight the quote the answer rests on. Matches words, whatever is between them. */
function markQuote(text, quote) {
  const words = (quote || "").replace(/^\s*\[\d+\]/, "").match(/[\p{L}\p{N}]+/gu);
  if (!words) return [text];
  const found = new RegExp(words.join("[^\\p{L}\\p{N}]+"), "iu").exec(text);
  if (!found) return [text];
  const end = found.index + found[0].length;
  return [text.slice(0, found.index), el("mark", { textContent: found[0] }), text.slice(end)];
}

export function sourcesBlock(answer) {
  const names = { keywords: "keywords", vectors: "vectors", fused: "fused", rerank: "reranker", link: "linked" };
  return el("section", { className: "block" }, el("h3", { textContent: "Sources the model read" }),
    ...answer.sources.map((s) => el("article", {
      className: `source ${answer.check.cited.includes(s.number) ? "" : "unused"}`, "data-number": s.number, tabIndex: -1,
    }, el("h4", { textContent: `[${s.number}] ${s.heading}` }),
      s.explains ? el("p", { className: "why", textContent: `Added because a passage mentions “${s.explains}”.` }) : null,
      el("div", { className: "scores" }, ...Object.entries(names).filter(([k]) => k in s.stages)
        .map(([k, label]) => el("span", { textContent: `${label} ${s.stages[k].toFixed(k === "fused" ? 3 : 2)}` }))),
      el("p", { className: "passage", tabIndex: 0 }, ...markQuote(s.text, answer.check.quote)))));
}
