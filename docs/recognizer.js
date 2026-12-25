/* Letter and word-sign recognition in the browser.
   This is a port of the Python code used by the local app (app/main.py and
   app/word_signs.py). Keep the two in step: the models only work when the numbers
   are computed exactly like they were in training. */

export const BUFFER_SIZE = 11;
export const CONFIRM_THRESHOLD = 0.8;
export const RELEASE_FRAMES = 5;

const SEQ_LEN = 16, PER_HAND = 66, FRAME_DIM = 2 * PER_HAND, STEP_DIM = FRAME_DIM + 4;
const ACTIVE_BELOW_SHOULDERS = 1.3, END_GAP_MS = 450, MIN_FRAMES = 6, MAX_FRAMES = 150;

/* ---------- model files ---------- */
function bytesOf(b64) {
  const bin = atob(b64), out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out.buffer;
}
function halfToFloat(h) {
  const sign = h & 0x8000 ? -1 : 1, exp = (h >> 10) & 0x1f, frac = h & 0x3ff;
  if (exp === 0) return sign * 2 ** -14 * (frac / 1024);
  if (exp === 31) return frac ? NaN : sign * Infinity;
  return sign * 2 ** (exp - 15) * (1 + frac / 1024);
}

/* ---------- letters: KNN, k = 5, distance weighted (same as scikit-learn) ---------- */
export class LetterModel {
  constructor(info, buffer) {
    this.info = info;
    const { samples: n, features: d } = info;
    if (buffer.byteLength !== n * d * 2 + n) throw new Error("letters.bin does not match letters.json");
    const half = new Uint16Array(buffer, 0, n * d);
    this.X = Float32Array.from(half, halfToFloat);
    this.y = new Uint8Array(buffer, n * d * 2, n);
    this.n = n; this.d = d;
  }
  predict(f) {
    const { X, y, n, d } = this, k = this.info.k;
    const dist = new Float64Array(k).fill(Infinity), idx = new Int32Array(k).fill(-1);
    for (let i = 0, o = 0; i < n; i++, o += d) {
      let s = 0;
      const worst = dist[k - 1];
      for (let j = 0; j < d;) {
        for (const e = Math.min(j + 9, d); j < e; j++) { const t = X[o + j] - f[j]; s += t * t; }
        if (s >= worst) break;
      }
      if (s >= worst) continue;
      let p = k - 1;
      while (p > 0 && dist[p - 1] > s) { dist[p] = dist[p - 1]; idx[p] = idx[p - 1]; p--; }
      dist[p] = s; idx[p] = i;
    }
    const votes = new Float64Array(this.info.classes.length), exact = dist[0] === 0;
    for (let i = 0; i < k; i++) {
      if (idx[i] < 0) continue;
      votes[y[idx[i]]] += exact ? (dist[i] === 0 ? 1 : 0) : 1 / Math.sqrt(dist[i]);
    }
    return this.info.classes[votes.indexOf(Math.max(...votes))];
  }
  /* The training hand closest to the average of its letter, used to draw an example. */
  typical(letter) {
    const { X, y, n, d } = this, c = this.info.classes.indexOf(letter), mean = new Float64Array(d);
    let count = 0, best = -1, bestS = Infinity;
    for (let i = 0; i < n; i++) if (y[i] === c) { count++; for (let j = 0; j < d; j++) mean[j] += X[i * d + j]; }
    if (!count) return null;
    for (let i = 0; i < n; i++) if (y[i] === c) {
      let s = 0;
      for (let j = 0; j < d; j++) { const t = X[i * d + j] - mean[j] / count; s += t * t; }
      if (s < bestS) { bestS = s; best = i; }
    }
    return X.slice(best * d, best * d + d);
  }
}

export function letterFeatures(lm, aspect) {
  const out = new Float64Array(63), wx = lm[0].x * aspect, wy = lm[0].y;
  let scale = 0;
  for (let i = 0; i < 21; i++) {
    out[i * 3] = lm[i].x * aspect - wx; out[i * 3 + 1] = lm[i].y - wy; out[i * 3 + 2] = lm[i].z * aspect;
    scale = Math.max(scale, Math.hypot(out[i * 3], out[i * 3 + 1]));
  }
  for (let i = 0; i < 21; i++) for (const j of [0, 1]) out[i * 3 + j] = scale > 1e-6 ? out[i * 3 + j] / scale : 0;
  return out;
}

/* 11-frame voting, 80% agreement, lock released after 5 frames with no hand. */
export class LetterSession {
  constructor(model) { this.model = model; this.reset(); }
  reset() { this.buffer = []; this.last = null; this.missing = 0; }
  process(hands, aspect) {
    let raw = null, leading = null, agreement = 0, accepted = null;
    if (hands.length) {
      this.missing = 0;
      raw = this.model.predict(letterFeatures(hands[0].landmarks, this.model.info.aspect_correct ? aspect : 1));
      this.buffer.push(raw);
      if (this.buffer.length > BUFFER_SIZE) this.buffer.shift();
    } else {
      this.missing += 1; this.buffer = [];
      if (this.missing >= RELEASE_FRAMES) this.last = null;
    }
    if (this.buffer.length) {
      const counts = new Map();
      for (const l of this.buffer) counts.set(l, (counts.get(l) || 0) + 1);
      let top = 0;
      for (const [l, c] of counts) if (c > top) { leading = l; top = c; }
      agreement = top / BUFFER_SIZE;
    }
    if (this.buffer.length === BUFFER_SIZE && agreement >= CONFIRM_THRESHOLD && leading !== this.last) {
      accepted = this.last = leading; this.buffer = [];
    }
    return { hand: hands.length > 0, raw, leading, agreement, accepted };
  }
}

/* ---------- word signs ---------- */
export function handVector(lm, w, h, body) {
  const [cx, cy, width] = body, out = new Float64Array(PER_HAND);
  const wx = lm[0].x * w, wy = lm[0].y * h, wz = lm[0].z * w;
  let scale = 0;
  for (let i = 0; i < 21; i++) {
    out[i * 3] = lm[i].x * w - wx; out[i * 3 + 1] = lm[i].y * h - wy; out[i * 3 + 2] = lm[i].z * w - wz;
    scale = Math.max(scale, Math.hypot(out[i * 3], out[i * 3 + 1]));
  }
  if (scale > 1e-6) for (let i = 0; i < 63; i++) out[i] /= scale;
  out[63] = (wx - cx) / width; out[64] = (wy - cy) / width; out[65] = 1;
  return out;
}
export function frameVector(hands, w, h, body) {
  if (!hands.length) return { vec: null, raised: false };
  const vec = new Float64Array(FRAME_DIM), used = new Set();
  let raised = false;
  for (const hand of hands.slice(0, 2)) {
    let slot = hand.label === "Right" ? 0 : 1;
    if (used.has(slot)) slot = 1 - slot;
    used.add(slot);
    const v = handVector(hand.landmarks, w, h, body);
    vec.set(v, slot * PER_HAND);
    raised = raised || v[64] < ACTIVE_BELOW_SHOULDERS;
  }
  return { vec, raised };
}
export function sequenceVector(frames) {
  const src = frames.length === 1 ? [frames[0], frames[0]] : frames, L = src.length;
  const out = new Float64Array(SEQ_LEN * STEP_DIM);
  for (let s = 0; s < SEQ_LEN; s++) {
    const pos = (s / (SEQ_LEN - 1)) * (L - 1), a = Math.min(Math.floor(pos), L - 2), t = pos - a, o = s * STEP_DIM;
    for (let j = 0; j < FRAME_DIM; j++) out[o + j] = src[a][j] + (src[a + 1][j] - src[a][j]) * t;
  }
  [63, 64, PER_HAND + 63, PER_HAND + 64].forEach((j, v) => {   // wrist velocities
    for (let s = 1; s < SEQ_LEN; s++) out[s * STEP_DIM + FRAME_DIM + v] = (out[s * STEP_DIM + j] - out[(s - 1) * STEP_DIM + j]) * 3;
  });
  return out;
}
export function mirrorFrames(frames) {
  return frames.map((f) => {
    const g = new Float64Array(FRAME_DIM);
    for (const hand of [0, 1]) {
      const from = (1 - hand) * PER_HAND, to = hand * PER_HAND;
      for (let j = 0; j < PER_HAND; j++) g[to + j] = (j < 63 ? j % 3 === 0 : j === 63) ? -f[from + j] : f[from + j];
    }
    return g;
  });
}

/* Logistic regression on scaled features, averaged over the sign as made, mirrored
   and with both ends trimmed. */
export class WordModel {
  constructor(info) {
    this.info = info;
    for (const k of ["mean", "scale", "coef", "intercept"]) this[k] = new Float32Array(bytesOf(info[k]));
    if (this.mean.length !== SEQ_LEN * STEP_DIM || this.coef.length !== this.mean.length * info.signs.length) throw new Error("words.json has an unexpected size");
  }
  proba(x) {
    const d = x.length, C = this.info.signs.length, z = new Float64Array(C);
    for (let c = 0; c < C; c++) {
      let s = this.intercept[c];
      for (let j = 0; j < d; j++) s += this.coef[c * d + j] * ((x[j] - this.mean[j]) / this.scale[j]);
      z[c] = s;
    }
    const m = Math.max(...z), e = z.map((v) => Math.exp(v - m)), sum = e.reduce((a, b) => a + b, 0);
    return e.map((v) => v / sum);
  }
  top(frames, n = 5) {
    const views = [frames, mirrorFrames(frames)], k = Math.floor(frames.length / 10);
    if (k && frames.length - 2 * k >= 4) views.push(frames.slice(k, frames.length - k));
    const p = new Float64Array(this.info.signs.length);
    for (const v of views) this.proba(sequenceVector(v)).forEach((x, i) => { p[i] += x / views.length; });
    return [...p.keys()].sort((a, b) => p[b] - p[a]).slice(0, n).map((i) => ({ sign: this.info.signs[i], share: p[i] }));
  }
}

/* Collects frames while a hand is raised, then returns the whole sign. */
export class WordSession {
  constructor() { this.body = null; this.reset(); }
  reset() { this.frames = []; this.lastUp = 0; }
  process(hands, shoulders, w, h, now) {
    if (shoulders && Math.min(shoulders[0].visibility, shoulders[1].visibility) > 0.3) {
      const [l, r] = shoulders;
      this.body = [(l.x + r.x) / 2 * w, (l.y + r.y) / 2 * h, Math.max(Math.hypot((l.x - r.x) * w, (l.y - r.y) * h), 1)];
    }
    const { vec, raised } = frameVector(hands, w, h, this.body || [w / 2, h * 0.55, w * 0.3]);
    let finished = null;
    if (vec && raised) {
      this.frames.push(vec); this.lastUp = now;
      if (this.frames.length >= MAX_FRAMES) { finished = this.frames; this.frames = []; }
    } else if (this.frames.length && now - this.lastUp >= END_GAP_MS) {
      if (this.frames.length >= MIN_FRAMES) finished = this.frames;
      this.frames = [];
    }
    return { state: { hands: hands.length, raised, capturing: this.frames.length > 0, frames: this.frames.length }, finished };
  }
}

export async function loadModels(base) {
  const get = async (name, kind) => {
    const r = await fetch(new URL(name, base));
    if (!r.ok) throw new Error(`${name}: ${r.status}`);
    return r[kind]();
  };
  const attempt = async (job) => { try { return { model: await job(), error: null }; } catch (e) { console.warn("Model not loaded:", e.message); return { model: null, error: e.message }; } };
  const [letters, words] = await Promise.all([
    attempt(async () => { const [i, b] = await Promise.all([get("letters.json", "json"), get("letters.bin", "arrayBuffer")]); return new LetterModel(i, b); }),
    attempt(async () => new WordModel(await get("words.json", "json"))),
  ]);
  return { letters, words };
}
