# Progress

## 2026-12-16, setup and data

- Plan approved by the user on 2026-12-16, including a mostly public-domain real test set (shellac, cylinders,
  a few tapes) and Freesound MP3 previews as training noise.
- Venv: Python 3.12 (uv), torch 2.15 with MPS. `source env.sh` keeps caches on SDrive.
- Clean music: audiocheck-transcode's raw/ reused (archive.org FLAC + GuitarSet). Licence filter: CC BY (any
  version), CC0, and Musopen public domain; CC BY-SA and field recordings left out; tracks with a lossy-source
  cutoff (audiocheck's native_cutoffs.jsonl) left out. 196 candidates.
- Screening for noise already in the "clean" music. The first click detector (AR(20) residual, 8 sigma) counted
  guitar plucks as clicks (GuitarSet: ~300/min) and dropped 156 of 196 tracks. The frozen detector now uses
  AR(32) on 1024-sample blocks, 12 sigma, and counts only residual bursts shorter than 1.5 ms. On 30 s of clean vs
  damaged music: GuitarSet 44/2813, 12/406, 22/3298; classical 0/418, 0/442; electronic 6/22, 574/692, 102/546.
  Screen: clicks < 250/min, hiss floor at least 45 dB under the track level, level above -45 dBFS.
  Kept 177: train 151 tracks (4.28 h), val 8 (0.21 h), test 18 (0.61 h), split by upload.
- Real noise: hazard records hr078 (CC0 FLAC, run-out grooves of 12 LPs). 10 for training (and the real click
  shapes), 2 held out (10_telarc, 12_) for the synthetic test. Freesound CC0 previews (tape hiss, crackle, surface
  noise), 20 % held out.
- Real test rips: Wikimedia Commons (public domain, CC0, CC BY; no BY-SA) and archive.org 78 rpm transfers of
  recordings from 1925 or earlier. archive.org "CC0 vinyl rips" were not used: nearly all are commercial albums
  with a false licence. Commons answers HTTP 429 to fast downloads; the fetcher waits between files.

## 2026-12-16, model and runtime

- Model (model.py): 313,505 parameters. STFT 512/256 sqrt-Hann; input 32 ERB band levels + compressed complex
  bins 0-63; causal conv over 3 frames -> 2 x GRU(128) -> 32 band gains, a 3-tap complex deep filter on bins
  0-63, and a switch for a fixed 30 Hz 4th-order lowpass (rumble). Starts as a pass-through (50.6 dB SI-SDR vs
  input at init). Streaming step == offline forward to 6e-8 (self-check with random heads).
- Worklet (worklet/src/decrackle.template.js -> worklet/decrackle.js): one self-contained file with fp16 weights
  and a hand-written WASM SIMD kernel (worklet/kernel/matvec.wat, 271 bytes) for every matrix product. Latency
  384 samples + one 128-sample quantum (10.7 ms at 48 kHz). The Rust route failed: rustup's rust-lld can't load
  libLLVM.dylib, so the kernel is WebAssembly text assembled with wasm-opt.

## 2026-12-16, frozen real test set and baselines (before training)

- Commons refuses most anonymous file downloads (HTTP 429), even paced at one file per 8 s with long
  back-offs, and the "phonograph cylinder" search is always refused. Used: the 22 Commons files that did
  download, 15 archive.org 78 rpm transfers of 1920-1925 recordings, and 2 Commons tapes (a found aerobics
  cassette, CC BY 3.0; a 1989 street-mix cassette, CC0). Two more "tape" titles were left out: their
  descriptions don't say they were played from tape.
- Split per file: dev 19 (18 shellac, 1 tape), test 20 (18 shellac, 1 cylinder, 1 tape; 54.8 min).
  data/real_test.sha256 frozen before training; eval.py checks it on every run.
- Freesound: 64 of the downloaded previews kept by title (steady hiss, crackle, surface noise). Noise: train
  60 files / 128 min, test 16 / 21 min. 41,361 real click shapes from the 10 training run-out grooves.
- Baselines (artifacts/eval_input_test.json, eval_baseline_test.json):

| | input | median-filter declicker |
|---|---|---|
| real test: clicks/min (mean of 20 files) | 29.7 | 148.3 |
| real test: hiss floor dB | -85.9 | -82.4 |
| real test: loud-level change dB | 0 | -0.24 |
| synthetic held-out: SI-SDR in -> out dB | 12.68 -> 12.68 | 12.68 -> 13.44 (+0.76) |
| transparency mean / worst dB | 162 / 150 | 26.0 / 15.8 |

  The median declicker raises the frozen detector's count on these transfers: its replaced samples are new
  short events. Many of the 78 transfers are already band-limited or cleaned, hence the low input hiss floor.

## 2026-12-16, training

- Speed: 0.30 s/step on MPS (batch 16 x 2 s), CPU 0.47 s/step. Smoke run (400 steps): data keeps up with 6
  workers, peak memory footprint 2.40 GB.
- Export path tested on the smoke checkpoint: ONNX fp32 == PyTorch (max 3e-8), fp16 73.6 dB, int8 52.8 dB.
  A worklet bug (the second GRU layer read its own state as input) hid behind a near-pass-through model at
  61.6 dB; with random heads parity was 14 dB. Fixed; parity 138 dB with random heads; test now needs 100 dB.
- Main run: 40,000 steps, AdamW 1e-3, 1k warm-up + cosine, started 2026-12-16 ~23:00.
- v0 stopped at step 8,000 (val SI-SDRi 1.28 -> 2.48 -> 3.00 -> 3.25 at 2k/4k/6k/8k, flattening). Cause: below
  5.9 kHz the output was X_t + learned taps with |1 + c0| >= 0.5, and no band gain, so the model could cut at most
  ~6 dB where most music and shellac surface noise sit (at 4k steps pink-hiss-only clips: -0.75 dB, tape-hiss-only
  +5.5 dB). Kept in runs/v0. Fix: the band gain also multiplies the current-frame term of the low bins (PyTorch
  offline, step(), worklet). Re-checked: stream == offline 5e-8, ONNX 135.5 dB, worklet parity 137.1 dB with
  random heads.
- train.py now also validates on 24 full-scale, full-band clean val clips (eval's transparency uses those; the
  old val clean clips are turned down and sometimes low-passed and read 52 dB while eval read 41.8 mean / 22.7
  worst at v0 step 4k). Score = val SI-SDRi + min(0, full mean - 34) + min(0, full worst - 28). A checkpoint is
  kept every 2,000 steps.
- v1 started 2026-12-16 23:58, 40,000 steps.

## 2026-12-17, baseline recalibration (dev only)

- The v1 baseline (median 11, k 6) raised clicks on real test 29.7 -> 148/min and left clean music at 26 dB, so
  the input beat it. scripts/calib_baseline.py sweeps width {5, 11}, k {6..40}, scale window {1001, 4001} on 60 s
  of each of the 19 real dev files and 20 clean val clips (artifacts/baseline_calibration.json). Dev input is
  46.4 clicks/min; no setting goes below it (best 59.3). A mean-absolute scale instead of the median one was
  also tried: worse (75-410/min). Each median repair leaves new short AR-residual events, which the frozen
  detector counts.
- Frozen v2 = the best dev setting with clean >= 30 dB: width 5, k 15, scale window 1001. Real test: 86.7
  clicks/min, hiss -85.0 dB, loud change -0.04 dB; synthetic +0.41 dB; transparency 32.4 / 19.2 dB.
  Because no median declicker beats the input on this detector, the card compares the model to both.

## 2026-12-17, v1 leaves real rips untouched -> v2 (transfer-chain low-pass)

- v1 trained 14,000 steps (6k-14k on CPU, 1.1 s/step, while another session held the GPU). The NaN guard
  skipped 5 steps of 8,000. Val SI-SDRi 0.70 / 2.52 / 3.41 / 3.83 / 4.00 / 4.31 / 4.28 at 2k..14k; full-scale
  clean val 49-53 dB mean, 30-44 worst.
- Full gate on v1 step 14,000 (artifacts/eval_v1-step14000_test.json): synthetic +5.14 dB, transparency
  48.0 / 26.8 dB, but real test clicks 29.71 -> 29.71/min and hiss -85.95 -> -86.15 dB. The change on real
  rips is a flat -33 dB in every band, a 0.98 gain: the model treated them as clean.
- Cause: example() adds damage at full bandwidth, even to a dulled target, so the model learned to spot damage
  by content above ~12 kHz. Real transfers are band-limited after the damage. Test on 40 synthetic clips
  low-passed (8th order) after damage: SI-SDRi 4.95 (none), 0.30 (12 kHz), 0.27 (7 kHz), 0.02 (5 kHz).
- Fix: data.transfer_chain low-passes input and target alike (8th order, 4-16 kHz) in half of the training and
  val examples. eval.py's frozen synthetic set is unchanged. v2 = v1 step 14,000 weights, fresh optimizer,
  500-step warm-up, 26,000 steps, runs/v2.
- This decision came from per-file results on the real TEST set. From here real-rip checks use the dev split;
  test is only run for the final gate.
- Hiss caveat for the card: several test files have no content above 5-8 kHz (codec cut), so their 4-16 kHz
  "hiss" floor (-98 to -120 dB) is the empty band and cannot move.
- v2 at 4,000 steps: val SI-SDRi 3.72 / 3.92 at 2k / 4k (new val set with the low-pass, not comparable to v1),
  full-scale clean 51.2 / 40.3 dB. Low-pass check (scripts/lowpass_check.py, artifacts/lowpass_step04000.json):
  4.29 (none), 3.82 (12 kHz), 3.08 (7 kHz), 2.79 (5 kHz), against v1's 4.95 / 0.30 / 0.27 / 0.02. Passed.
- Real DEV (19 files): input 50.8 clicks/min, hiss -86.3 dB; v2 4k 13.5 clicks/min, hiss -93.2 dB, loud parts
  -0.36 dB. Largest: one 78 from 624.7 to 13.9 clicks/min. Some hiss floors drop 20-25 dB; whether that is
  surface noise or dulled treble is for the listening test.
- v2 finished 2026-12-17 06:37: 26,000 steps on MPS (0.38-0.43 s/step), no skipped steps, peak footprint
  2.48 GB. Val SI-SDRi 3.72 at 2k rising to 4.76 at 24k/26k; full-scale clean val 57.5 mean / 39.0 worst at 26k.
  best.pt = step 26,000.

## 2026-12-17, export and final gate (frozen test, shipped fp16 weights, one run)

- Export (artifacts/parity.json): ONNX fp32 128.5 dB vs PyTorch, fp16 63.7 dB (668 KB). int8 first gave 22.6 dB:
  quantizing the fixed power-to-ERB MatMul shifts every band level; one node at a time showed it was that node.
  It is now excluded, and onnxruntime has no dynamic int8 GRU, so int8 = conv + heads: 46.7 dB, 1.15 MB.
  Worklet 134.3 dB vs PyTorch, 829 KiB.
- Gate (artifacts/eval_lvw-decrackle-f16_test.json, real_test_table.md):

| | input | baseline v2 | model | gate |
|---|---|---|---|---|
| real clicks/min (20 files) | 29.7 | 86.7 | 20.2 | pass |
| real hiss floor dB | -85.9 | -85.0 | -90.3 | pass |
| synthetic SI-SDRi dB | 0 | +0.41 | +5.35 | fail (6) |
| clean mean / worst dB | 162 / 150 | 32.4 / 19.2 | 49.2 / 12.5 | fail per clip: 8 of 60 under 30, median 54.1 |
| CPU, Chromium AudioWorklet | | | 1.55% of a core | pass |
| ABX (user) | | | pending | |

- The failing clean clips are quiet in the treble: the error above 2 kHz is close to the music level there (the
  model takes it for hiss). Worst clip (12.5 dB): error under 200 Hz at -4 dB, the rumble switch on bass.
- 44.1 kHz context: synthetic +5.21 dB, clean 44.9 / 12.1 dB. Low-pass after damage: 5.00 / 4.60 / 4.02 / 3.89 dB
  (none / 12 / 7 / 5 kHz).
- ABX page built: abx/index.html, 12 clips from 12 test files, works from file:// (checked in Chromium).
- Apps: trained decrackle.js copied into all three branches. The click tests measured whole-signal SNR on a pure
  two-tone, where the model's own shaping (-27 dB) hid a 9 dB click cut; they now measure the error within 2 ms of
  each click (must drop 6 dB). Vinyl: npm run verify passes (607 tests, single-file build) + new
  scripts/check-clean-rip.js 3/3 in Chromium (10 s file cleaned in 642 ms). Cassette: lint, format, tsc, spec,
  379 tests, builds + check-clean-rip.js 3/3. bumva: tsc, 41 tests, build.

## 2026-12-17, published (gate FAILED: synthetic 5.35 < 6, 8/60 clean clips under 30 dB; ABX pending)

- Hugging Face: https://huggingface.co/Lucasgitguy-co/LvW-DeCrackle (public; safetensors, 3 ONNX, worklet,
  reference audio, eval JSON, ATTRIBUTION, NOTICE). GitHub: https://github.com/Gitguy268/lvw-decrackle (public,
  CI green on main: py_compile, model self-check, worklet parity against the HF reference audio).
- PRs (not merged), branches `decrackle` rebased on the current main:
  vinyl https://github.com/Gitguy268/ultra-realistic-vinyl-player/pull/40,
  cassette https://github.com/Gitguy268/ultra-realistic-cassette-deck/pull/29,
  bumva https://github.com/Gitguy268/bumva/pull/8.
  Vinyl and cassette main already fail tsc (music-metadata `genre` -> `genres`); the cassette main also fails 13
  NOTICE tests after dependency bumps. Both are noted in the PRs and are not from this work.
- Still open: the blind listening test (abx/index.html, local only: open it, answer 12, download the JSON).
