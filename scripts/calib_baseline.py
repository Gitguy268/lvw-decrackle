"""Tune the median-filter baseline on the real DEV files and clean val music (never on test).

Picks the setting with the fewest dev clicks/min among those that keep clean val music >= 30 dB SI-SDR.
Writes artifacts/baseline_calibration.json; dsp.median_declick defaults are then set to the winner by hand.
"""
import itertools, json, sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dsp
from data import Source

ROOT = Path(__file__).resolve().parents[1]
rows = [json.loads(l) for l in open(ROOT / "data/real_index.jsonl") if '"dev"' in l]
dev = []
for r in rows:
    x, _ = sf.read(ROOT / "data" / r["wav"], dtype="float64", always_2d=True)
    s = int(len(x) * 0.2)
    dev.append(x[s: s + 60 * dsp.SR, 0])  # 60 s from each dev file, left channel
src, rng = Source("val", "train"), np.random.default_rng(7)
clean = []
for _ in range(20):
    c = src.segment(10 * dsp.SR, rng)
    clean.append(c / (np.abs(c).max() + 1e-9) * 0.9)

base = float(np.mean([dsp.click_count(x) for x in dev]))
print("dev input clicks/min", round(base, 1), flush=True)
res = []
for width, k, win in itertools.product((5, 11), (6, 10, 15, 25, 40), (1001, 4001)):
    f = lambda x: dsp.median_declick(x, width=width, k=k, scale_win=win)
    cl = float(np.mean([dsp.click_count(f(x)) for x in dev]))
    tr = [dsp.si_sdr(f(c), c) for c in clean]
    res.append({"width": width, "k": k, "scale_win": win, "dev_clicks_per_min": cl,
                "clean_si_sdr_mean": float(np.mean(tr)), "clean_si_sdr_worst": float(np.min(tr))})
    print(res[-1], flush=True)
ok = [r for r in res if r["clean_si_sdr_mean"] >= 30] or res
best = min(ok, key=lambda r: r["dev_clicks_per_min"])
(ROOT / "artifacts/baseline_calibration.json").write_text(json.dumps({"dev_input_clicks_per_min": base, "chosen": best, "sweep": res}, indent=1))
print("chosen", best)
