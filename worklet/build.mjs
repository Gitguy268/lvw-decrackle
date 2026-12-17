// Builds worklet/decrackle.js: the template with the fp16 weights, ERB edges and WASM kernel inlined.
import { readFileSync, writeFileSync } from "node:fs";
import { execFileSync } from "node:child_process";
const here = new URL(".", import.meta.url).pathname;
execFileSync("wasm-opt", [here + "kernel/matvec.wat", "--enable-simd", "-O3", "-o", here + "kernel/matvec.wasm"]);
const meta = JSON.parse(readFileSync(here + "../export/meta.json", "utf8"));
const b64 = (p) => readFileSync(p).toString("base64");
let src = readFileSync(here + "src/decrackle.template.js", "utf8");
src = src.replace("/*META*/null", JSON.stringify({ edges: meta.edges }))
  .replace('/*WEIGHTS*/""', JSON.stringify(b64(here + "../export/weights.f16")))
  .replace('/*WASM*/""', JSON.stringify(b64(here + "kernel/matvec.wasm")));
writeFileSync(here + "decrackle.js", src);
console.log("worklet/decrackle.js", (src.length / 1024).toFixed(0), "KiB");
