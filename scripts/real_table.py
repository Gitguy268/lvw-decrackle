"""Per-file table of the frozen real test: input, baseline and model, with each file's top frequency.

python scripts/real_table.py <model eval json> -> artifacts/real_test_table.md
"""
import json, sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
ev = {k: {r["id"]: r for r in json.load(open(ART / f))["real"]}
      for k, f in (("in", "eval_input_test.json"), ("base", "eval_baseline_test.json"), ("model", sys.argv[1]))}
idx = {r["id"]: r for r in map(json.loads, open(ROOT / "data/real_index.jsonl"))}


def top_hz(path):
    """Highest frequency within 60 dB of the spectrum's peak (a codec or transfer cut shows up here)."""
    x, sr = sf.read(path, dtype="float64", always_2d=True)
    f, p = signal.welch(x.mean(1), sr, nperseg=4096)
    db = 10 * np.log10(p + 1e-20)
    return float(f[np.where(db > db.max() - 60)[0].max()])


rows = ["| Recording | Kind | Top frequency | Clicks/min in / baseline / model | Hiss dB in / baseline / model |",
        "|---|---|---|---|---|"]
for k, r in ev["in"].items():
    b, m = ev["base"][k], ev["model"][k]
    title = k.split("/", 1)[1].rsplit(".", 1)[0][:60]
    rows.append(f"| [{title}]({idx[k]['url']}) | {r['kind']} | {top_hz(ROOT / 'data' / idx[k]['wav']) / 1000:.1f} kHz | "
                f"{r['clicks_per_min']:.1f} / {b['clicks_per_min']:.1f} / {m['clicks_per_min']:.1f} | "
                f"{r['hiss_db']:.1f} / {b['hiss_db']:.1f} / {m['hiss_db']:.1f} |")
(ART / "real_test_table.md").write_text("\n".join(rows) + "\n")
print("\n".join(rows))
