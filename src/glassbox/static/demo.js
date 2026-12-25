// The demo's stand-in for `backend.js`: recorded answers, and the small model running for real.

import { TinyLM } from "./tiny.js";

const read = async (path) => {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`Could not load ${path}`);
  return response.json();
};
const index = read("recorded/index.json");
const played = [];

export const status = async () => (await index).status;
export const tests = async () => (await index).tests;
export const runs = async () => [...played].reverse();
export const run = async (id) => played.find((r) => r.id === id);
export const forget = () => {};

// Playing back ----------------------------------------------------------------------------

const PLAY_MS = 4000; // a run that took longer is sped up to this. The steps show the real times.
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

export async function ask(question, mode, conversation, on) {
  const { questions } = await index;
  const ranked = closest(question, mode, questions);
  if (!ranked.length || ranked[0].score < 0.95) {
    on("answer", {
      text: "This page plays back recorded answers, and that question isn't one of them. Install glassbox to ask your own. The closest recorded ones:",
      status: "error", question, sources: [], check: { cited: [] }, suggestions: ranked.slice(0, 3),
    });
    return;
  }
  const recorded = await read(`recorded/${ranked[0].id}.json`);
  const { spans, answer } = recorded;
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const speed = still ? 0 : Math.min(1, PLAY_MS / recorded.ms);
  const last = spans.findLast((s) => s.attrs.output_tokens !== undefined);
  for (const span of spans) {
    if (span === last && answer.status === "answered" && speed) {
      const words = answer.text.split(/(?<=\s)/);
      for (const word of words) { on("token", word); await sleep((span.ms * speed) / words.length); }
    } else if (speed) await sleep(span.ms * speed);
    on("span", span);
  }
  on("answer", ranked[0].question === question ? answer : { ...answer, question: ranked[0].question });
  played.push({ ...recorded, id: String(played.length), title: ranked[0].question });
}

/** Recorded questions by how many of the words they share, rare words first. */
function closest(question, mode, questions) {
  const split = (text) => new Set(text.toLowerCase().match(/[\p{L}\p{N}]+/gu) || []);
  const all = questions.map((q) => ({ ...q, words: split(q.question) }));
  const weight = (word) => Math.log(1 + all.length / (1 + all.filter((q) => q.words.has(word)).length));
  const sum = (words) => [...words].reduce((total, word) => total + weight(word), 0);
  const asked = split(question);
  return all.map((q) => {
    const shared = sum([...q.words].filter((word) => asked.has(word)));
    const score = (2 * shared) / (sum(q.words) + sum(asked) || 1);
    return { id: q.id, question: q.question, mode: q.mode, score: score + (q.mode === mode ? 0.001 : 0) };
  }).filter((q) => q.score > 0.05).sort((a, b) => b.score - a.score);
}

// Model lab -------------------------------------------------------------------------------

const models = {};
const model = (name) => (models[name] ??= TinyLM.load(`models/${name}`));

export const lab = {
  tokens: async ({ text, model: name }) => {
    const { tokenizer } = await model(name), ids = tokenizer.encode(text);
    return { ids, pieces: ids.map((id) => tokenizer.decode([id])) };
  },
  next: async (body) => (await model(body.model)).next(body),
  generate: async (body) => ({ text: (await model(body.model)).generate(body) }),
};
