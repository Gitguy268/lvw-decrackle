// LvW-DeCrackle: removes vinyl clicks, crackle, surface and tape hiss, and rumble. Apache-2.0.
// One self-contained file: AudioWorklet processor + the same kernel for whole buffers on the main thread.
//
//   await ctx.audioWorklet.addModule(url);  new AudioWorkletNode(ctx, "lvw-decrackle", { outputChannelCount: [2] })
//   import { processChannels } from "./decrackle.js";  const cleaned = processChannels([left, right], sampleRate)
//
// Latency: 384 samples (8 ms at 48 kHz) plus the 128-sample render quantum. Mono or stereo (channels 0 and 1).
// node.port.postMessage({ bypass: true }) passes audio through unchanged with the same delay.
/* eslint-disable */
const META = /*META*/null;
const WEIGHTS_B64 = /*WEIGHTS*/"";
const WASM_B64 = /*WASM*/"";

export const DECRACKLE_PROCESSOR = "lvw-decrackle";
export const DECRACKLE_LATENCY = 384;

const WIN = 512, HOP = 256, NB = 257, NERB = 32, NDF = 64, ORDER = 3, NIN = 160, H = 128;
const NHEAD = NERB + ORDER * NDF * 2 + 1;

// AudioWorkletGlobalScope has no atob, so base64 is decoded by hand
function b64(s) {
  const A = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/", T = new Uint8Array(128);
  for (let i = 0; i < 64; i++) T[A.charCodeAt(i)] = i;
  const n = s.length, pad = s.endsWith("==") ? 2 : s.endsWith("=") ? 1 : 0;
  const out = new Uint8Array((n * 3) / 4 - pad);
  for (let i = 0, j = 0; i < n; i += 4) {
    const v = (T[s.charCodeAt(i)] << 18) | (T[s.charCodeAt(i + 1)] << 12) | (T[s.charCodeAt(i + 2)] << 6) | T[s.charCodeAt(i + 3)];
    if (j < out.length) out[j++] = v >> 16;
    if (j < out.length) out[j++] = (v >> 8) & 255;
    if (j < out.length) out[j++] = v & 255;
  }
  return out;
}

function f16(u16) {
  const out = new Float32Array(u16.length);
  for (let i = 0; i < u16.length; i++) {
    const h = u16[i], s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, m = h & 1023;
    out[i] = e === 0 ? s * m * 2 ** -24 : e === 31 ? (m ? NaN : s * Infinity) : s * (1 + m / 1024) * 2 ** (e - 15);
  }
  return out;
}

// ---- radix-2 complex FFT, size 512, in place ----
const N = WIN, LOGN = 9;
const COS = new Float64Array(N / 2), SIN = new Float64Array(N / 2), REV = new Uint16Array(N);
for (let i = 0; i < N / 2; i++) { COS[i] = Math.cos(2 * Math.PI * i / N); SIN[i] = Math.sin(2 * Math.PI * i / N); }
for (let i = 0; i < N; i++) { let r = 0; for (let b = 0; b < LOGN; b++) r |= ((i >> b) & 1) << (LOGN - 1 - b); REV[i] = r; }
function fft(re, im, inverse) {
  for (let i = 0; i < N; i++) { const j = REV[i]; if (j > i) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; } }
  const sg = inverse ? 1 : -1;
  for (let size = 2; size <= N; size <<= 1) {
    const half = size >> 1, step = N / size;
    for (let s = 0; s < N; s += size) {
      for (let k = 0; k < half; k++) {
        const c = COS[k * step], sn = sg * SIN[k * step], a = s + k, b = a + half;
        const tr = re[b] * c - im[b] * sn, ti = re[b] * sn + im[b] * c;
        re[b] = re[a] - tr; im[b] = im[a] - ti; re[a] += tr; im[a] += ti;
      }
    }
  }
}

const WINDOW = new Float64Array(WIN);
for (let i = 0; i < WIN; i++) WINDOW[i] = Math.sqrt(0.5 - 0.5 * Math.cos(2 * Math.PI * i / WIN));
const sigmoid = (v) => 1 / (1 + Math.exp(-v));

// Butterworth 4th-order 30 Hz lowpass as two biquads (same as scipy.signal.butter, bilinear, prewarped)
function rumbleBiquads(sr) {
  return [0.5411961, 1.3065630].map((q) => {
    const w = 2 * Math.PI * 30 / sr, cw = Math.cos(w), al = Math.sin(w) / (2 * q), a0 = 1 + al;
    return { b0: (1 - cw) / 2 / a0, b1: (1 - cw) / a0, b2: (1 - cw) / 2 / a0, a1: -2 * cw / a0, a2: (1 - al) / a0, z1: 0, z2: 0 };
  });
}

class Model {
  // Weights and scratch live in one WASM memory; all matrix products go through the WASM SIMD kernel.
  constructor() {
    const w = f16(new Uint16Array(b64(WEIGHTS_B64).buffer));
    const inst = new WebAssembly.Instance(new WebAssembly.Module(b64(WASM_B64)), {});
    this.mv = inst.exports.matvec;
    const mem = inst.exports.memory;
    const need = w.length + 4096;
    mem.grow(Math.ceil(need * 4 / 65536));
    this.f = new Float32Array(mem.buffer);
    this.f.set(w, 0);
    let o = 0;
    const take = (n) => { const at = o; o += n; return at; };
    this.convW = take(H * NIN * 3); this.convB = take(H);
    this.gru = [0, 1].map(() => ({ ih: take(3 * H * H), bih: take(3 * H), hh: take(3 * H * H), bhh: take(3 * H) }));
    this.headW = take(NHEAD * H); this.headB = take(NHEAD);
    if (o !== w.length) throw new Error("weights size mismatch");
    o = (o + 3) & ~3;
    this.sIn = take(NIN * 3); this.sConv = take(H); this.sGi = take(3 * H); this.sGh = take(3 * H);
    this.sH = take(H); this.sX = take(H); this.sHead = take(NHEAD + 3);
    this.band = new Uint8Array(NB);
    for (let b = 0; b < NERB; b++) for (let k = META.edges[b]; k < META.edges[b + 1]; k++) this.band[k] = b;
  }
  matvec(W, x, b, y, rows, cols) { this.mv(W * 4, x * 4, b * 4, y * 4, rows, cols); }
}

let MODEL = null;

class Channel {
  constructor(sr) {
    const m = MODEL;
    this.m = m;
    this.inbuf = new Float32Array(WIN); this.lpbuf = new Float32Array(WIN);
    this.feat = [new Float32Array(NIN), new Float32Array(NIN), new Float32Array(NIN)]; // t-2, t-1, t
    this.h = [new Float32Array(H), new Float32Array(H)];
    this.hist = [0, 1, 2].map(() => ({ re: new Float32Array(NDF), im: new Float32Array(NDF) }));
    this.ola = new Float64Array(WIN);
    this.re = new Float64Array(WIN); this.im = new Float64Array(WIN);
    this.rPrev = 0;
    this.started = false;
    this.lp = rumbleBiquads(sr);
    this.out = new Float32Array(HOP);
    this.erb = new Float32Array(NERB); this.cnt = new Float32Array(NERB);
    for (let k = 0; k < NB; k++) this.cnt[m.band[k]]++;
  }

  lowpass(v) {
    for (const s of this.lp) {
      const y = s.b0 * v + s.z1;
      s.z1 = s.b1 * v - s.a1 * y + s.z2;
      s.z2 = s.b2 * v - s.a2 * y;
      v = y;
    }
    return v;
  }

  // Push HOP new samples x[tH, (t+1)H); runs frame t over x[(t-1)H, (t+1)H) and returns the finished
  // output for x[(t-1)H, tH). Frame 0 returns the output of the zero padding before the stream.
  push(x, bypass) {
    const { inbuf, lpbuf } = this;
    inbuf.copyWithin(0, HOP); lpbuf.copyWithin(0, HOP);
    for (let i = 0; i < HOP; i++) { inbuf[WIN - HOP + i] = x[i]; lpbuf[WIN - HOP + i] = this.lowpass(x[i]); }
    return this.frame(bypass);
  }

  frame(bypass) {
    const m = this.m, f = m.f, re = this.re, im = this.im;
    for (let i = 0; i < WIN; i++) { re[i] = this.inbuf[i] * WINDOW[i]; im[i] = 0; }
    fft(re, im, false);
    // features
    const ft = this.feat[0]; this.feat[0] = this.feat[1]; this.feat[1] = this.feat[2]; this.feat[2] = ft;
    const erb = this.erb; erb.fill(0);
    for (let k = 0; k < NB; k++) erb[m.band[k]] += re[k] * re[k] + im[k] * im[k];
    for (let b = 0; b < NERB; b++) ft[b] = (10 * Math.log10(erb[b] / this.cnt[b] + 1e-12) + 50) / 30;
    for (let k = 0; k < NDF; k++) {
      const s = Math.pow(Math.hypot(re[k], im[k]) + 1e-8, -0.7);
      ft[NERB + k] = re[k] * s; ft[NERB + NDF + k] = im[k] * s;
    }
    for (let t = 0; t < 3; t++) f.set(this.feat[t], m.sIn + t * NIN);
    // conv (weights pre-arranged to rows of [t-2 | t-1 | t]) + relu
    m.matvec(m.convW, m.sIn, m.convB, m.sConv, H, NIN * 3);
    for (let i = 0; i < H; i++) if (f[m.sConv + i] < 0) f[m.sConv + i] = 0;
    // two GRU layers (PyTorch gate order r, z, n)
    let xin = m.sConv;
    for (let l = 0; l < 2; l++) {
      const g = m.gru[l], h = this.h[l];
      f.set(h, m.sH);
      m.matvec(g.ih, xin, g.bih, m.sGi, 3 * H, H);
      m.matvec(g.hh, m.sH, g.bhh, m.sGh, 3 * H, H);
      for (let i = 0; i < H; i++) {
        const r = sigmoid(f[m.sGi + i] + f[m.sGh + i]);
        const z = sigmoid(f[m.sGi + H + i] + f[m.sGh + H + i]);
        const n = Math.tanh(f[m.sGi + 2 * H + i] + r * f[m.sGh + 2 * H + i]);
        h[i] = (1 - z) * n + z * h[i];
      }
      f.set(h, m.sX);           // the next layer's input; sH is reloaded with that layer's own state
      xin = m.sX;
    }
    m.matvec(m.headW, m.sX, m.headB, m.sHead, NHEAD, H);
    const hd = m.sHead;
    // history of the low bins: hist[0] = this frame, hist[1] = t-1, hist[2] = t-2
    const old = this.hist[2]; this.hist[2] = this.hist[1]; this.hist[1] = this.hist[0]; this.hist[0] = old;
    for (let k = 0; k < NDF; k++) { old.re[k] = re[k]; old.im[k] = im[k]; }
    let r = 0;
    if (!bypass) {
      for (let k = NB - 1; k >= NDF; k--) { const g = sigmoid(f[hd + m.band[k]]); re[k] *= g; im[k] *= g; }
      for (let k = 0; k < NDF; k++) {
        const g = sigmoid(f[hd + m.band[k]]);
        let yr = this.hist[0].re[k] * g, yi = this.hist[0].im[k] * g;
        for (let o = 0; o < ORDER; o++) {
          const base = hd + NERB + (o * NDF + k) * 2;
          const cr = 0.5 * Math.tanh(f[base]), ci = 0.5 * Math.tanh(f[base + 1]);
          const xr = this.hist[o].re[k], xi = this.hist[o].im[k];
          yr += cr * xr - ci * xi; yi += cr * xi + ci * xr;
        }
        re[k] = yr; im[k] = yi;
      }
      r = sigmoid(f[hd + NHEAD - 1]);
    }
    // inverse FFT of the half spectrum, window, overlap-add
    for (let k = 1; k < NB - 1; k++) { re[N - k] = re[k]; im[N - k] = -im[k]; }
    im[0] = 0; im[NB - 1] = 0;
    fft(re, im, true);
    const ola = this.ola;
    for (let i = 0; i < WIN; i++) ola[i] += re[i] / N * WINDOW[i];
    // the first HOP of the OLA buffer is final: subtract the switched rumble band
    const out = this.out;
    for (let i = 0; i < HOP; i++) {
      const ramp = this.rPrev + (r - this.rPrev) * (i + 1) / HOP;
      out[i] = ola[i] - ramp * this.lpbuf[i];
    }
    this.rPrev = r;
    ola.copyWithin(0, HOP); ola.fill(0, WIN - HOP);
    return out;
  }
}

function ensureModel() { if (!MODEL) MODEL = new Model(); return MODEL; }

// One streaming channel for workers or tests: push(256 samples) returns 256 samples, 256 behind.
export function createChannel(sampleRate) { ensureModel(); return new Channel(sampleRate); }

// Whole buffers (main thread or worker): same kernel, delay removed, same length out.
export function processChannels(channels, sampleRate) {
  ensureModel();
  return channels.map((x) => {
    const ch = new Channel(sampleRate);
    const n = x.length, frames = Math.ceil(n / HOP) + 1;
    const y = new Float32Array(frames * HOP);
    const buf = new Float32Array(HOP);
    for (let t = 0; t < frames; t++) {
      for (let i = 0; i < HOP; i++) { const j = t * HOP + i; buf[i] = j < n ? x[j] : 0; }
      y.set(ch.push(buf, false), t * HOP);
    }
    return y.slice(HOP, HOP + n);      // frame t's output belongs to x[(t-1)H, tH)
  });
}

if (typeof registerProcessor === "function") {
  class DeCrackleProcessor extends AudioWorkletProcessor {
    constructor() {
      super();
      ensureModel();
      this.ch = [];
      this.inq = [new Float32Array(HOP), new Float32Array(HOP)];
      this.outq = [new Float32Array(2 * HOP), new Float32Array(2 * HOP)];
      this.n = 0;          // samples queued in inq
      this.avail = 128;    // primed with one quantum of silence so the queue never runs dry
      this.bypass = false;
      this.port.onmessage = (e) => { if (e.data && "bypass" in e.data) this.bypass = !!e.data.bypass; };
    }
    process(inputs, outputs) {
      const input = inputs[0], output = outputs[0];
      const nch = Math.min(2, Math.max(input.length, 1));
      const q = output[0] ? output[0].length : 128;
      for (let c = 0; c < nch; c++) {
        if (!this.ch[c]) this.ch[c] = new Channel(sampleRate);
        this.inq[c].set(input[c] || input[0] || new Float32Array(q), this.n);
      }
      this.n += q;
      if (this.n === HOP) {
        for (let c = 0; c < nch; c++) {
          const o = this.ch[c].push(this.inq[c], this.bypass);
          this.outq[c].set(o, this.avail);
        }
        this.avail += HOP; this.n = 0;
      }
      for (let c = 0; c < output.length; c++) output[c].set(this.outq[Math.min(c, nch - 1)].subarray(0, q));
      for (let c = 0; c < nch; c++) this.outq[c].copyWithin(0, q);
      this.avail -= q;
      return true;
    }
  }
  registerProcessor(DECRACKLE_PROCESSOR, DeCrackleProcessor);
}
