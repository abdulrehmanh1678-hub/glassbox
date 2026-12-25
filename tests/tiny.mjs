// Prints what the browser's version of the small model makes of a text. Used by test_demo.py.
import { readFile } from "node:fs/promises";
import { TinyLM } from "../src/glassbox/static/tiny.js";

const [folder, text] = process.argv.slice(2);
const model = await TinyLM.load(folder, async (path) => {
  const file = await readFile(path);
  return file.buffer.slice(file.byteOffset, file.byteOffset + file.byteLength);
});
const settings = { text, temperature: 0.8, top_k: 0, top_p: 0.95 };
console.log(JSON.stringify({
  ids: model.tokenizer.encode(text),
  next: model.next(settings),
  long: model.generate({ ...settings, tokens: 150 }).length,
  greedy: model.generate({ ...settings, temperature: 0, tokens: 20 }),
}));
