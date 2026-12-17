// Per-hop cost of the kernel in V8 (the engine Chromium's AudioWorklet uses): 60 s of stereo at 48 kHz.
import { readFileSync } from "node:fs";
import { processChannels, createChannel } from "../decrackle.js";
const here = new URL(".", import.meta.url).pathname;
const x = new Float32Array(readFileSync(here + "../../export/ref_in.f32").buffer.slice(0));
const sec = 60, sr = 48000, n = sec * sr;
const a = new Float32Array(n), b = new Float32Array(n);
for (let i = 0; i < n; i++) { a[i] = x[i % x.length]; b[i] = x[(i + 12345) % x.length]; }
processChannels([a.subarray(0, sr)], sr); // warm up the JIT
const t0 = performance.now();
processChannels([a, b], sr);
const ms = performance.now() - t0;
// worst single hop: one stereo pair of frames must fit in one 128-sample quantum (2.67 ms at 48 kHz)
const L = createChannel(sr), R = createChannel(sr), times = [];
for (let i = 0; i + 256 <= n; i += 256) {
  const t = performance.now(); L.push(a.subarray(i, i + 256), false); R.push(b.subarray(i, i + 256), false);
  times.push(performance.now() - t);
}
times.sort((p, q) => p - q);
console.log(JSON.stringify({ seconds_audio: sec, ms, core_fraction: +(ms / (sec * 1000)).toFixed(4),
  hop_ms_median: +times[times.length >> 1].toFixed(3), hop_ms_p999: +times[Math.floor(times.length * 0.999)].toFixed(3),
  hop_ms_max: +times[times.length - 1].toFixed(3), quantum_ms: +(128 / sr * 1000).toFixed(3) }));
