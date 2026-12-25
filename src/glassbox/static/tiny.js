// The small transformer again, in plain JavaScript, so that the demo page needs no server.
// It reads the same weights file as `lm/infer.py` and does the same arithmetic.

/** Unpack a NumPy .npz file: a zip of .npy arrays. */
export async function readNpz(buffer) {
  const view = new DataView(buffer), arrays = {};
  let at = buffer.byteLength - 22; // the end record, which points at the list of files
  while (view.getUint32(at, true) !== 0x06054b50) at--;
  const count = view.getUint16(at + 10, true);
  at = view.getUint32(at + 16, true);
  for (let i = 0; i < count; i++) {
    const packed = view.getUint16(at + 10, true) === 8;
    const size = view.getUint32(at + 20, true), nameSize = view.getUint16(at + 28, true);
    const name = new TextDecoder().decode(new Uint8Array(buffer, at + 46, nameSize));
    const local = view.getUint32(at + 42, true);
    const start = local + 30 + view.getUint16(local + 26, true) + view.getUint16(local + 28, true);
    let bytes = new Uint8Array(buffer, start, size);
    if (packed) {
      const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("deflate-raw"));
      bytes = new Uint8Array(await new Response(stream).arrayBuffer());
    }
    arrays[name.replace(/\.npy$/, "")] = readNpy(bytes);
    at += 46 + nameSize + view.getUint16(at + 30, true) + view.getUint16(at + 32, true);
  }
  return arrays;
}

function readNpy(bytes) {
  const size = new DataView(bytes.buffer, bytes.byteOffset).getUint16(8, true);
  const header = new TextDecoder().decode(bytes.subarray(10, 10 + size));
  const shape = header.match(/'shape': \(([^)]*)\)/)[1].split(",").filter((s) => s.trim()).map(Number);
  const body = bytes.slice(10 + size).buffer;
  return { shape, data: header.includes("'|i1'") ? new Int8Array(body) : new Float32Array(body) };
}

// Tokens ----------------------------------------------------------------------------------

const PIECES = / ?[\p{L}\p{Nl}\p{No}]+| ?\p{Nd}{1,3}| ?[^\p{L}\p{N}_\s]+|_+|\s+(?!\S)|\s+/gu;

export class Tokenizer {
  constructor(merges) {
    this.ranks = new Map(merges.map(([a, b], i) => [a * 65536 + b, 256 + i]));
    this.vocab = Array.from({ length: 256 }, (_, i) => [i]);
    for (const [a, b] of merges) this.vocab.push([...this.vocab[a], ...this.vocab[b]]);
  }

  encode(text) {
    return (text.match(PIECES) || []).flatMap((piece) => {
      let ids = [...new TextEncoder().encode(piece)];
      for (;;) {
        // Apply merges in the order they were learned.
        let best = Infinity;
        for (let i = 0; i + 1 < ids.length; i++) best = Math.min(best, this.ranks.get(ids[i] * 65536 + ids[i + 1]) ?? Infinity);
        if (best === Infinity) return ids;
        const merged = [];
        for (let i = 0; i < ids.length; i++) {
          if (i + 1 < ids.length && this.ranks.get(ids[i] * 65536 + ids[i + 1]) === best) { merged.push(best); i++; }
          else merged.push(ids[i]);
        }
        ids = merged;
      }
    });
  }

  decode(ids) {
    return new TextDecoder().decode(new Uint8Array(ids.flatMap((i) => this.vocab[i])));
  }
}

// The model -------------------------------------------------------------------------------

/** weight (rows x columns) times x */
function apply({ shape: [rows, columns], data }, x) {
  const out = new Float32Array(rows);
  for (let r = 0, at = 0; r < rows; r++) {
    let sum = 0;
    for (let c = 0; c < columns; c++) sum += data[at++] * x[c];
    out[r] = sum;
  }
  return out;
}

function norm(x, { data }) {
  let square = 0;
  for (const v of x) square += v * v;
  const scale = 1 / Math.sqrt(square / x.length + 1e-5);
  return x.map((v, i) => v * scale * data[i]);
}

export function softmax(x) {
  const top = x.reduce((a, b) => Math.max(a, b), -Infinity);
  const p = Float64Array.from(x, (v) => Math.exp(v - top));
  const sum = p.reduce((a, b) => a + b, 0);
  return p.map((v) => v / sum);
}

export class TinyLM {
  constructor(arrays, config, tokenizer) {
    this.config = config;
    this.tokenizer = tokenizer;
    this.weights = {};
    for (const [name, { shape, data }] of Object.entries(arrays)) {
      const scale = arrays[`${name}:scale`]?.data; // int8 weights carry one scale per row
      this.weights[name] = scale
        ? { shape, data: Float32Array.from(data, (v, i) => v * scale[Math.floor(i / shape[1])]) }
        : { shape, data };
    }
  }

  static async load(folder, get = (path) => fetch(path).then((r) => r.arrayBuffer())) {
    const read = async (name) => JSON.parse(new TextDecoder().decode(await get(`${folder}/${name}`)));
    const [weights, config, merges] = await Promise.all([get(`${folder}/weights.npz`), read("config.json"), read("tokenizer.json")]);
    return new TinyLM(await readNpz(weights), config, new Tokenizer(merges));
  }

  start() {
    return { keys: this.layers(() => []), values: this.layers(() => []), attention: this.layers(() => []), length: 0 };
  }

  layers(make) {
    return Array.from({ length: this.config.layers }, make);
  }

  /** Read one token. Returns the scores for the token after it. */
  step(id, state) {
    const { width, heads, layers, context } = this.config, w = this.weights, size = width / heads;
    const position = state.length++;
    if (position >= context) throw new Error(`The text doesn't fit a context of ${context} tokens`);
    let x = w["embed.weight"].data.slice(id * width, (id + 1) * width);

    const rotate = (vector) => {
      for (let i = 0; i < width; i += 2) {
        const angle = position / 10000 ** ((i % size) / size), cos = Math.cos(angle), sin = Math.sin(angle);
        const [a, b] = [vector[i], vector[i + 1]];
        vector[i] = a * cos - b * sin;
        vector[i + 1] = a * sin + b * cos;
      }
      return vector;
    };

    for (let layer = 0; layer < layers; layer++) {
      const p = `blocks.${layer}.`;
      let h = norm(x, w[`${p}norm1.weight`]);
      const query = rotate(apply(w[`${p}attention.query.weight`], h));
      state.keys[layer].push(rotate(apply(w[`${p}attention.key.weight`], h)));
      state.values[layer].push(apply(w[`${p}attention.value.weight`], h));
      const mixed = new Float32Array(width);
      state.attention[layer].push(Array.from({ length: heads }, (_, head) => {
        const from = head * size, to = from + size;
        const looks = softmax(state.keys[layer].map((key) => {
          let sum = 0;
          for (let i = from; i < to; i++) sum += query[i] * key[i];
          return sum / Math.sqrt(size);
        }));
        state.values[layer].forEach((value, t) => { for (let i = from; i < to; i++) mixed[i] += looks[t] * value[i]; });
        return looks;
      }));
      const out = apply(w[`${p}attention.out.weight`], mixed);
      x = x.map((v, i) => v + out[i]);
      h = norm(x, w[`${p}norm2.weight`]);
      const up = apply(w[`${p}feed.up.weight`], h);
      const gate = apply(w[`${p}feed.gate.weight`], h).map((g, i) => (g / (1 + Math.exp(-g))) * up[i]);
      const down = apply(w[`${p}feed.down.weight`], gate);
      x = x.map((v, i) => v + down[i]);
    }
    return apply(w["embed.weight"], norm(x, w["norm.weight"]));
  }

  read(ids, state) {
    let scores;
    for (const id of ids) scores = this.step(id, state);
    return scores;
  }

  /** The same answer as `/api/lab/next`. */
  next({ text, temperature, top_k, top_p }) {
    const ids = this.tokenizer.encode(text), state = this.start();
    const shown = (ids.length ? ids : [10]).slice(-32);
    const p = filterProbabilities(this.read(shown, state), temperature, top_k, top_p);
    const order = [...p.keys()].sort((a, b) => p[b] - p[a]).filter((i) => p[i] > 0);
    return {
      pieces: shown.map((i) => this.tokenizer.decode([i])),
      top: order.slice(0, 12).map((i) => ({ piece: this.tokenizer.decode([i]), p: p[i] })),
      kept: order.length,
      attention: state.attention.map((rows) => rows[0].map((_, head) => rows.map((row) => [...row[head]]))),
    };
  }

  generate({ text, tokens, temperature, top_k, top_p }, random = Math.random) {
    const half = this.config.context / 2, ids = this.tokenizer.encode(text).slice(-half), out = [];
    let state = this.start(), scores = this.read(ids.length ? ids : [10], state);
    while (out.length < tokens) {
      const p = filterProbabilities(scores, temperature, top_k, top_p);
      let left = random(), pick = p.length - 1;
      for (let i = 0; i < p.length; i++) if (p[i] > 0) { pick = i; left -= p[i]; if (left < 0) break; }
      out.push(pick);
      if (state.length === this.config.context) {
        // Out of room: start again from the recent half.
        state = this.start();
        scores = this.read([...ids, ...out].slice(-half), state);
      } else scores = this.step(pick, state);
    }
    return this.tokenizer.decode(out);
  }
}

/** Turn scores into probabilities, then cut off the unlikely tail. */
export function filterProbabilities(scores, temperature = 1, topK = 0, topP = 1) {
  const order = [...scores.keys()].sort((a, b) => scores[b] - scores[a]);
  if (temperature <= 0) return Float64Array.from(scores, (_, i) => (i === order[0] ? 1 : 0));
  const p = softmax(Float64Array.from(scores, (v) => v / temperature));
  let sum = 0, kept = 0;
  order.forEach((i, rank) => {
    // Keep the smallest set that reaches topP, so the token that crosses the line stays.
    const keep = (!topK || rank < topK) && (topP >= 1 || sum < topP);
    sum += p[i];
    if (keep) kept += p[i];
    else p[i] = 0;
  });
  return p.map((v) => v / kept);
}
