// CPU of the real AudioWorklet in Playwright Chromium: render 60 s of stereo 48 kHz offline through the node,
// once with the model and once with a plain passthrough, and report the extra wall time per second of audio.
// The worst single hop is measured in test/bench.mjs (the worklet scope has no high-resolution clock).
import { chromium } from "playwright";
import { createServer } from "node:http";
import { readFileSync, writeFileSync } from "node:fs";
const root = new URL("..", import.meta.url).pathname;
const server = createServer((req, res) => {
  const p = req.url === "/" ? "test/cpu.html" : req.url.slice(1);
  try {
    const body = readFileSync(root + p);
    res.writeHead(200, { "content-type": p.endsWith(".js") ? "text/javascript" : "text/html" });
    res.end(body);
  } catch { res.writeHead(404); res.end(); }
}).listen(8741);
// CHROMIUM=<path> uses an already installed Chromium instead of Playwright's own download
const browser = await chromium.launch({ executablePath: process.env.CHROMIUM || undefined, args: ["--autoplay-policy=no-user-gesture-required"] });
const page = await browser.newPage();
page.on("console", (m) => console.error("[page]", m.text()));
await page.goto("http://127.0.0.1:8741/");
const r = await page.evaluate(() => window.run());
console.log(JSON.stringify(r));
writeFileSync(root + "../artifacts/worklet_cpu.json", JSON.stringify(r, null, 1) + "\n");
await browser.close();
server.close();
if (!(r.core_fraction < 0.15)) process.exitCode = 1;
