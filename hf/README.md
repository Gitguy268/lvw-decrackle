---
license: apache-2.0
library_name: onnx
pipeline_tag: audio-to-audio
tags:
- audio
- audio-restoration
- declicking
- denoising
- vinyl
- tape
- audioworklet
- webassembly
- onnx
model-index:
- name: LvW-DeCrackle
  results:
  - task:
      type: audio-to-audio
      name: Vinyl and tape restoration
    dataset:
      type: synthetic-damage-on-cc-music
      name: Held-out CC music with synthetic and CC0 real damage (200 clips)
    metrics:
    - type: si-sdr-improvement
      value: 5.35
      name: SI-SDR improvement (dB, gate 6, FAILED)
---

# LvW-DeCrackle

A small streaming model that takes clicks, crackle, surface noise, rumble and hiss out of digitized records and
tapes. It runs inside a Web Audio AudioWorklet with 10.7 ms of latency, from one JavaScript file with the
weights and a hand-written WebAssembly kernel inside.

It is built for "Clean my rip" in the [ultra-realistic vinyl player](https://github.com/Gitguy268/ultra-realistic-vinyl-player)
and the [cassette deck](https://github.com/Gitguy268/ultra-realistic-cassette-deck), and as the "Clean vinyl/tape"
track effect in [bumva](https://github.com/Gitguy268/bumva). The model is on Hugging Face as
[Lucasgitguy-co/LvW-DeCrackle](https://huggingface.co/Lucasgitguy-co/LvW-DeCrackle).

The model failed its gate. It cleans real 78 rpm transfers better than a median-filter declicker and better than
doing nothing. It misses the synthetic target (+5.35 dB against 6 dB). On 8 of 60 clean clips it changes the
music more than allowed (worst 12.5 dB against 30 dB). The listening test has not been taken yet.

## Results

All numbers are from the final fp16 weights (`model.safetensors` here, the ones the worklet ships). Code, scripts and the full log are on [GitHub](https://github.com/Gitguy268/lvw-decrackle); the eval JSON files are in `eval/`. The run and test
set are described below.

| Gate | Target | Result | |
|---|---|---|---|
| Real rips: clicks per minute (20 frozen test files) | lower than the median-filter baseline | 20.2 (baseline 86.7, input 29.7) | pass |
| Real rips: hiss floor, 4-16 kHz | lower than the median-filter baseline | -90.3 dB (baseline -85.0, input -85.9) | pass |
| Blind listening test, 12 real clips | model picked over the input in 9 or more | not taken yet | pending |
| Synthetic damage on held-out music, 200 clips | SI-SDR gain of 6 dB or more | +5.35 dB (12.68 to 18.04) | fail |
| Clean music passes through, 60 clips of 10 s | 30 dB SI-SDR or more | mean 49.2 dB, median 54.1, 8 clips under 30, worst 12.5 | fail |
| CPU in Chromium's AudioWorklet, stereo 48 kHz | under 15% of one M4 core | 1.55% | pass |
| Latency | 20 ms or less | 384 + 128 samples, 10.7 ms at 48 kHz | pass |

The real test set is not fully blind. The v2 fix (training on examples low-passed after the damage) was chosen
after looking once at v1's per-file results on it. The fix is generic and nothing was tuned on test, but the set
had been seen. Part of the lower hiss floor on real rips may be treble the model took for hiss: the same mistake
shows up on clean music below. The listening test is what can tell the two apart.

Some of the 12 listening-test clips come from files the model barely changes (few clicks, or nothing above
4-5 kHz), so on those clips a choice is close to a coin flip.

The clean clips that fail are quiet in the treble. The model takes part of that treble for hiss (error close to the
music level above 2 kHz). In the worst clip the rumble filter switches on under bass. Turn the option on for rips
that need it, not for music that is already clean.

The median-filter baseline was tuned on the 19 real dev files (`scripts/calib_baseline.py`). No setting of it
lowered the click count on dev: every repair it makes leaves new short events that the frozen click detector
counts. That is why the model is also compared to the unprocessed input.

<details>
<summary>Every real test file</summary>

Top frequency is the highest frequency within 60 dB of the file's spectral peak. Above it, the codec or the
transfer has already cut everything. Where it is under 8 kHz, the 4-16 kHz hiss floor is the empty band and cannot
move, so a hiss result that stays the same there does not mean the model missed anything.

| Recording | Kind | Top frequency | Clicks/min in / baseline / model | Hiss dB in / baseline / model |
|---|---|---|---|---|
| ["Margie" (1920), performed by Max Fells' Della Robbia Orches](https://commons.wikimedia.org/wiki/File:%22Margie%22_(1920),_performed_by_Max_Fells%27_Della_Robbia_Orchestra.oga) | shellac | 8.4 kHz | 27.2 / 35.3 / 27.0 | -85.0 / -84.4 / -85.5 |
| [Going Some by Mabel G. Harrison (1907)](https://commons.wikimedia.org/wiki/File:Going_Some_by_Mabel_G._Harrison_(1907).opus) | shellac | 7.7 kHz | 0.8 / 3.2 / 0.8 | -98.7 / -97.3 / -99.1 |
| [Marechiare (1902) - Words S. Di Giacomo - Voice Ferdinando D](https://commons.wikimedia.org/wiki/File:Marechiare_(1902)_-_Words_S._Di_Giacomo_-_Voice_Ferdinando_De_Lucia.ogg) | shellac | 8.7 kHz | 25.2 / 53.8 / 25.2 | -75.0 / -76.5 / -75.5 |
| [Musica della R. Marina Italiana Aida (Verdi) Gran Marcia tri](https://commons.wikimedia.org/wiki/File:Musica_della_R._Marina_Italiana_Aida_(Verdi)_Gran_Marcia_trionfale.mp3) | shellac | 16.9 kHz | 0.0 / 24.5 / 1.6 | -72.2 / -74.1 / -77.0 |
| [Spencer - I am the Edison Phonograph](https://commons.wikimedia.org/wiki/File:Spencer_-_I_am_the_Edison_Phonograph.ogg) | cylinder | 5.8 kHz | 3.7 / 1.4 / 2.8 | -88.4 / -89.3 / -89.6 |
| [That Funny Jas Band from Dixieland (1916)](https://commons.wikimedia.org/wiki/File:That_Funny_Jas_Band_from_Dixieland_(1916).ogg) | shellac | 4.1 kHz | 0.0 / 3.3 / 0.0 | -120.0 / -102.0 / -120.0 |
| [卖对联](https://commons.wikimedia.org/wiki/File:%E5%8D%96%E5%AF%B9%E8%81%94.ogg) | shellac | 5.3 kHz | 0.0 / 0.7 / 0.0 | -113.7 / -100.6 / -114.0 |
| [Maha Chai (Traditional rendition) - RTAF Pi Phat Band - Rabb](https://commons.wikimedia.org/wiki/File:Maha_Chai_(Traditional_rendition)_-_RTAF_Pi_Phat_Band_-_Rabbit_Gramophone_Record.ogg) | shellac | 6.9 kHz | 7.9 / 10.2 / 8.2 | -83.0 / -81.5 / -83.4 |
| [Maha Roek (Traditional rendition) - RTAF Pi Phat Band - Rabb](https://commons.wikimedia.org/wiki/File:Maha_Roek_(Traditional_rendition)_-_RTAF_Pi_Phat_Band_-_Rabbit_Gramophone_Record.ogg) | shellac | 9.1 kHz | 2.2 / 5.6 / 2.6 | -78.7 / -77.5 / -79.1 |
| [Phleng Chat Siam 1934-1939 (Vocal by Miss Pratum) - Rabbit G](https://commons.wikimedia.org/wiki/File:Phleng_Chat_Siam_1934-1939_(Vocal_by_Miss_Pratum)_-_Rabbit_Gramophone_record_HA_6003.ogg) | shellac | 7.1 kHz | 0.2 / 0.9 / 0.2 | -86.2 / -84.4 / -86.6 |
| [MC Shadow - What Im sayin streetmix](https://commons.wikimedia.org/wiki/File:MC_Shadow_-_What_Im_sayin_streetmix.ogg) | tape | 10.5 kHz | 148.6 / 207.2 / 146.1 | -78.2 / -79.7 / -78.7 |
| [ALittleBungalow1925RogerWolfeKahnOrchestra-Victor19868](https://archive.org/details/RogerWolfeKahnCollection1925-1932) | shellac | 16.0 kHz | 47.3 / 316.4 / 23.3 | -73.7 / -76.1 / -84.1 |
| [DownAndOutBlues1925RogerWolfeKahnOrchestra-Victor19866](https://archive.org/details/RogerWolfeKahnCollection1925-1932) | shellac | 12.2 kHz | 32.5 / 91.4 / 51.4 | -76.7 / -78.7 / -88.5 |
| [DreamingOfTomorrow1925RogerWolfeKahnOrchestraAsDeauvilleDoze](https://archive.org/details/RogerWolfeKahnCollection1925-1932) | shellac | 6.4 kHz | 58.7 / 79.1 / 26.0 | -85.9 / -86.2 / -88.3 |
| [INeverKnew1925RogerWolfeKahnOrchestra-Victor19845](https://archive.org/details/RogerWolfeKahnCollection1925-1932) | shellac | 16.0 kHz | 28.2 / 114.5 / 8.4 | -75.3 / -77.5 / -89.7 |
| [LookWhosHere1925RogerWolfeKahnOrchestra-Victor19808](https://archive.org/details/RogerWolfeKahnCollection1925-1932) | shellac | 16.0 kHz | 124.6 / 545.9 / 37.7 | -74.4 / -77.1 / -98.9 |
| [Pep1925RogerWolfeKahnOrchestraAsDeauvilleDozen-Perfect14519](https://archive.org/details/RogerWolfeKahnCollection1925-1932) | shellac | 8.9 kHz | 0.0 / 1.4 / 0.0 | -87.4 / -88.1 / -87.9 |
| [SongOfTheFlame1925RogerWolfeKahnOrchestra-Victor19935](https://archive.org/details/RogerWolfeKahnCollection1925-1932) | shellac | 16.0 kHz | 64.0 / 204.8 / 21.1 | -73.3 / -75.6 / -87.1 |
| [YearningjustForYou1925RogerWolfeKahnOrchestra-Victor19616](https://archive.org/details/RogerWolfeKahnCollection1925-1932) | shellac | 6.0 kHz | 14.9 / 20.6 / 14.9 | -94.8 / -94.9 / -95.2 |
| [YouToldMeToGo1925RogerWolfeKahnOrchestra-Victor19851](https://archive.org/details/RogerWolfeKahnCollection1925-1932) | shellac | 12.2 kHz | 8.0 / 13.6 / 7.7 | -98.5 / -99.2 / -99.0 |

The detector (`dsp.click_count`) fits an AR(32) model to 1024-sample blocks and counts residual bursts above 12
robust sigma that are shorter than 1.5 ms. Mean loudness of the loud parts (90th percentile of frame power)
changes by -0.40 dB with the model and -0.04 dB with the baseline.

</details>

<details>
<summary>More measurements</summary>

| What | Result |
|---|---|
| Synthetic damage low-passed after the damage, as in a real transfer (40 clips) | +5.00 dB no low-pass, +4.60 at 12 kHz, +4.02 at 7 kHz, +3.89 at 5 kHz |
| The same tests at a 44.1 kHz context (the model is trained at 48 kHz) | synthetic +5.21 dB; clean mean 44.9 dB, worst 12.1 dB |
| Median-filter baseline, synthetic and clean | +0.41 dB; clean mean 32.4 dB, worst 19.2 dB |
| Worklet in Node, 60 s stereo | 1.65% of a core; per hop median 0.087 ms, max 0.151 ms against a 2.667 ms quantum |
| Worklet output against PyTorch (6 s of damaged music) | 134.3 dB SNR, max difference 5.8e-8 |

The first two versions are in [PROGRESS.md](https://github.com/Gitguy268/lvw-decrackle/blob/main/PROGRESS.md). v1 learned to find damage by its content above
about 12 kHz, so it left real transfers untouched (a flat 0.98 gain). v2 trains on examples that are low-passed
after the damage.

</details>

## Formats

| File | Size | Matches PyTorch | Use |
|---|---|---|---|
| `worklet/decrackle.js` | 829 KiB | 134.3 dB | Browser: AudioWorklet module and ES module, fp16 weights, WebAssembly SIMD |
| `lvw-decrackle.onnx` | 1.30 MB | 128.5 dB | onnxruntime, one frame (256 samples) per call |
| `lvw-decrackle-fp16.onnx` | 668 KB | 63.7 dB | the same, fp16 weights |
| `lvw-decrackle-int8.onnx` | 1.15 MB | 46.7 dB | conv and heads in int8; onnxruntime has no dynamic int8 GRU, and the fixed band matrix stays fp32 |
| `model.safetensors` | 1.25 MB | the reference | PyTorch, with `model.py` |

GGUF and MLX are not made: the targets are browser apps, and the model is a 313,505-parameter audio network, not a
language model.

## Use it

In the browser, copy `worklet/decrackle.js` into your app:

```js
import { DECRACKLE_PROCESSOR, DECRACKLE_LATENCY } from "./decrackle.js";

await ctx.audioWorklet.addModule(new URL("./decrackle.js", import.meta.url));
const node = new AudioWorkletNode(ctx, DECRACKLE_PROCESSOR, { outputChannelCount: [2] });
source.connect(node).connect(ctx.destination);
node.port.postMessage({ bypass: true }); // and false to switch it back on
```

The node delays the sound by `DECRACKLE_LATENCY` (384) samples plus one 128-sample render quantum. To clean a
whole decoded file instead, use `processChannels(channels, sampleRate)`; it returns new channels lined up with the
input. `createChannel()` gives one streaming channel for your own block loop.

From Python:

```sh
git clone https://github.com/Gitguy268/lvw-decrackle.git && cd lvw-decrackle
uv venv --python 3.12 && source .venv/bin/activate && uv pip install -r requirements.txt
hf download Lucasgitguy-co/LvW-DeCrackle model.safetensors --local-dir export
python -c "
import torch, soundfile as sf, numpy as np
from safetensors.torch import load_file
from model import DeCrackle, lowpass
m = DeCrackle(); m.load_state_dict(load_file('export/model.safetensors'), strict=False); m.eval()
x, sr = sf.read('rip.wav', dtype='float32', always_2d=True)   # 48 kHz
xc = torch.tensor(np.pad(x.T, ((0, 0), (0, -len(x) % 256))))
with torch.no_grad(): y, _ = m(xc, torch.tensor(lowpass(xc.numpy()), dtype=torch.float32))
sf.write('clean.wav', y.numpy()[:, :len(x)].T, sr)"
```

## Train it

Everything runs on a 16 GB M4 Mac; ffmpeg and Node 24 are needed. `run.sh` has one stage per step, and each can be
run again:

```sh
bash run.sh data       # download sources, screen clean music, build noise, freeze the real test set
bash run.sh baseline   # tune the median declicker on dev, score input and baseline
bash run.sh train      # 40,000 steps; --resume continues; DEVICE=cpu if the GPU is busy
bash run.sh eval       # full gate + the listening-test page in abx/
bash run.sh export     # ONNX fp32/fp16/int8, worklet weights, parity
bash run.sh worklet    # worklet parity, speed in Node and in Chromium
bash run.sh publish
```

The published model is v1 for 14,000 steps, then v2 from those weights for 26,000 steps on the low-passed data
(`python train.py --init runs/main/step14000.pt --steps 26000 --warmup 500 --out runs/v2`). v2 took about 3 hours
on the M4 GPU at about 0.4 s per step, with a peak memory footprint of 2.48 GB.

<details>
<summary>The model</summary>

STFT with a 512-sample sqrt-Hann window and 256-sample hop at 48 kHz. The input is 32 ERB band levels plus the
compressed complex spectrum of bins 0-63 (0-5.9 kHz). A causal convolution over 3 frames feeds two GRU layers of
128. The outputs are:

- 32 band gains;
- a 3-tap complex deep filter on bins 0-63, added to the band-gained current frame;
- a switch that subtracts a fixed 30 Hz 4th-order lowpass, for rumble.

At the start the model passes audio through unchanged. The loss is multi-resolution compressed spectral
magnitude and complex error, minus 0.01 times SI-SDR.

</details>

## Data

None of the audio is in this repository or in the model. `fetch_sources.py` downloads it, and
[ATTRIBUTION.md](https://github.com/Gitguy268/lvw-decrackle/blob/main/ATTRIBUTION.md) lists every recording with its creator and licence.

| Set | Source | Licence | Size |
|---|---|---|---|
| Clean music | archive.org uploads, Musopen, GuitarSet, as selected in [audiocheck-transcode](https://github.com/Gitguy268/audiocheck-transcode), screened for noise of their own | CC BY 2.5/3.0/4.0, CC0, public domain mark | 177 tracks: train 151 (4.28 h), val 8 (0.21 h), test 18 (0.61 h) |
| Real vinyl noise | hazard records hr078, run-out grooves of 12 LPs | CC0 | 10 for training, 2 held out; 41,361 click shapes |
| Tape hiss, crackle, surface noise | Freesound previews, hand-checked by title | CC0 | train 60 files (128 min), test 16 (21 min), split with hr078 |
| Synthetic damage | `dsp.py`: Poisson clicks, crackle bursts, pink and tape hiss, 10-30 Hz rumble, scratches | Apache-2.0 | made per example |
| Real test and dev (evaluation only) | Wikimedia Commons, The Popular Jazz Archive 78 rpm transfers on archive.org | public domain, CC0, CC BY | test 20 files (54.8 min: 18 shellac, 1 cylinder, 1 tape), dev 19 |

Wikimedia Commons refuses most anonymous file downloads, so only 2 tape rips made it into the real sets. The real
test set is mostly shellac transfers, and many of them were already filtered or cleaned before upload.

## Not tested

| What | Why it matters |
|---|---|
| The blind listening test | it is the gate that real listeners care about; the page is built (`bash run.sh eval`) |
| Real cassette rips beyond one test file | the hiss model was trained on synthetic and Freesound tape hiss |
| Firefox and Safari | only Chromium and Node ran the worklet |
| Sample rates other than 44.1 and 48 kHz | the model is applied to the samples as they come |
| Vinyl LP rips | the real test set is 78s, one cylinder and one tape |

## Licence

Apache License 2.0. See [LICENSE](https://github.com/Gitguy268/lvw-decrackle/blob/main/LICENSE), [NOTICE](https://github.com/Gitguy268/lvw-decrackle/blob/main/NOTICE) and [ATTRIBUTION.md](https://github.com/Gitguy268/lvw-decrackle/blob/main/ATTRIBUTION.md).
