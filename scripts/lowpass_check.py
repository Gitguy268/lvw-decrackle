"""SI-SDR gain on synthetic test damage that is low-passed after the damage, as real transfers are.

python scripts/lowpass_check.py <checkpoint> -> artifacts/lowpass_<name>.json
"""
import json, sys
from pathlib import Path

import numpy as np
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dsp
from data import Source
from eval import load_system

ck = sys.argv[1]
run = load_system(ck)
src = Source("test", "test")
res = {}
for lp in (0, 12000, 7000, 5000):
    rng = np.random.default_rng(5)
    imp = []
    for _ in range(40):
        x, c, _ = src.example(4 * dsp.SR, rng, p_clean=0)
        if lp:
            sos = signal.butter(8, lp, "low", fs=dsp.SR, output="sos")
            x, c = signal.sosfilt(sos, x), signal.sosfilt(sos, c)
        imp.append(dsp.si_sdr(run(x[:, None])[:, 0], c) - dsp.si_sdr(x, c))
    res[str(lp or "none")] = float(np.mean(imp))
    print("low-pass after damage", lp or "none", "SI-SDRi", round(res[str(lp or "none")], 2), flush=True)
out = Path(__file__).resolve().parents[1] / "artifacts" / f"lowpass_{Path(ck).stem}.json"
out.write_text(json.dumps(res, indent=1))
