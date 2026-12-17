"""Build the blind listening test: 12 clips of 10 s from the frozen real test set, input vs model.

python abx.py export/model-f16.pt  ->  abx/index.html + abx/clips/*.wav (open index.html by double-click)
Each clip comes from a different test file, starting 30 % into it. Both versions are level-matched on their
loud frames, so "louder" can't win. The page randomizes which is 1 and which is 2 per clip.
"""
import json, sys
from pathlib import Path

import numpy as np
import soundfile as sf

import dsp
from data import DATA
from eval import load_system, loud_level, verify_frozen

ROOT = Path(__file__).parent
ABX = ROOT / "abx"
CLIPS, SEC, PRE = 12, 10.0, 2.0


def main(ck):
    verify_frozen()
    run = load_system(ck)
    rows = [json.loads(l) for l in open(DATA / "real_index.jsonl")]
    test = sorted((r for r in rows if r["split"] == "test" and r["seconds"] >= 30), key=lambda r: r["id"])
    rng = np.random.default_rng(12)
    pick = [test[i] for i in sorted(rng.choice(len(test), min(CLIPS, len(test)), replace=False))]
    (ABX / "clips").mkdir(parents=True, exist_ok=True)
    trials = []
    for i, r in enumerate(pick):
        x, _ = sf.read(DATA / r["wav"], dtype="float64", always_2d=True)
        s = int(len(x) * 0.3)
        seg = x[s - int(PRE * dsp.SR):s + int(SEC * dsp.SR)]          # pre-roll lets the model settle
        y = run(seg)[int(PRE * dsp.SR):]
        seg = seg[int(PRE * dsp.SR):]
        y *= 10 ** ((loud_level(seg.mean(1)) - loud_level(y.mean(1))) / 20)
        peak = max(np.abs(seg).max(), np.abs(y).max())
        g = 0.89 / peak if peak > 0.89 else 1.0
        fade = np.minimum(1, np.minimum(np.arange(len(seg)), np.arange(len(seg))[::-1]) / (0.02 * dsp.SR))[:, None]
        for tag, a in (("in", seg), ("model", y)):
            sf.write(ABX / "clips" / f"{i:02d}_{tag}.wav", (a * g * fade).astype(np.float32), dsp.SR, subtype="PCM_16")
        trials.append({"n": i, "id": r["id"], "kind": r["kind"], "licence": r["licence"], "source": r["url"]})
    (ABX / "trials.json").write_text(json.dumps(trials, indent=1, ensure_ascii=False))
    html = (ROOT / "abx_template.html").read_text().replace("/*TRIALS*/[]", json.dumps(trials, ensure_ascii=False))
    (ABX / "index.html").write_text(html)
    print("abx/index.html", len(trials), "clips")


if __name__ == "__main__":
    main(sys.argv[1])
