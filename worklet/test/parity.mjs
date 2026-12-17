// The worklet kernel (processChannels) against PyTorch's streaming reference, on export/ref_in.f32.
import { readFileSync } from "node:fs";
import { processChannels } from "../decrackle.js";
const here = new URL(".", import.meta.url).pathname;
const f32 = (p) => new Float32Array(readFileSync(here + "../../export/" + p).buffer.slice(0));
const x = f32("ref_in.f32"), ref = f32("ref_out.f32");
const [y] = processChannels([x], 48000);
let maxAbs = 0, e = 0, s = 0;
for (let i = 0; i < ref.length; i++) { const d = y[i] - ref[i]; maxAbs = Math.max(maxAbs, Math.abs(d)); e += d * d; s += ref[i] * ref[i]; }
const snr = 10 * Math.log10(s / e);
console.log(JSON.stringify({ max_abs: maxAbs, snr_vs_torch_db: +snr.toFixed(1) }));
if (snr < 100) { console.error("parity FAILED"); process.exit(1); }
