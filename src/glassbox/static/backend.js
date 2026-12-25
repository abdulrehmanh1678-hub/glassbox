// Everything the page asks of a server. The demo swaps this file for `demo.js`, which has the
// same functions and no server behind them.

async function api(path, body, signal) {
  const response = await fetch(`api/${path}`, body && {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal,
  });
  if (!response.ok) {
    const detail = (await response.json().catch(() => ({}))).detail;
    throw new Error(typeof detail === "string" ? detail : `The server answered ${response.status}`);
  }
  return response;
}
const json = async (...request) => (await api(...request)).json();

export const status = () => json("status");
export const runs = () => json("traces");
export const run = (id) => json(`traces/${id}`);
export const tests = () => json("tests");
export const forget = (conversation) => fetch(`api/conversations/${conversation}`, { method: "DELETE" });
export const lab = {
  tokens: (body, signal) => json("lab/tokens", body, signal),
  next: (body, signal) => json("lab/next", body, signal),
  generate: (body) => json("lab/generate", body),
};

/** Ask a question. Calls `on(kind, data)` for every event until the answer is finished. */
export async function ask(question, mode, conversation, on) {
  const response = await api("ask", { question, mode, conversation });
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) return;
    buffer += value;
    const blocks = buffer.split("\n\n");
    buffer = blocks.pop();
    for (const block of blocks) {
      const [, kind, data] = block.match(/^event: (\w+)\ndata: (.*)$/s);
      on(kind, JSON.parse(data));
    }
  }
}
