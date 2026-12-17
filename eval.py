"""Gate evaluation. python eval.py SYSTEM [--split test|dev]

SYSTEM: input (no processing), baseline (median-filter declicker), or a checkpoint path.
Writes artifacts/eval_<name>.json with:
  real:         clicks/min (frozen AR detector), hiss floor dB, loud-level change dB per real rip
  synthetic:    SI-SDR improvement on 200 x 4 s held-out clips (test music + held-out real noise)
  transparency: SI-SDR output vs input on 60 x 10 s clean test clips
"""
import argparse, hashlib, json, sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy import signal

import dsp
from data import DATA, Source

ART = Path(__file__).parent / "artifacts"


def verify_frozen():
    for line in (DATA / "real_test.sha256").read_text().split("\n"):
        if line:
            h, p = line.split("  ", 1)
            assert hashlib.sha256((DATA / p).read_bytes()).hexdigest() == h, f"frozen test file changed: {p}"


def load_system(name):
    if name == "input":
        return lambda x: x
    if name == "baseline":
        return lambda x: np.stack([dsp.median_declick(c) for c in x.T], 1)
    from model import DeCrackle
    m = DeCrackle()
    m.load_state_dict(torch.load(name, map_location="cpu")["model"])
    m.eval()
    sos = dsp.rumble_sos()

    def run(x):  # x (N, C) -> (N, C); channels go through as a batch, like the worklet
        n = len(x)
        pad = -n % dsp.HOP
        xc = np.pad(x.T, ((0, 0), (0, pad)))
        with torch.no_grad():
            y, _ = m(torch.tensor(xc, dtype=torch.float32), torch.tensor(signal.sosfilt(sos, xc), dtype=torch.float32))
        return y.numpy()[:, :n].T.astype(np.float64)
    return run


def loud_level(x):
    f, t, S = signal.stft(x, dsp.SR, nperseg=2048, noverlap=1024)
    p = 10 * np.log10(np.mean(np.abs(S) ** 2, 0) + 1e-12)
    return np.percentile(p, 90)


def real_metrics(run, split):
    rows = [json.loads(l) for l in open(DATA / "real_index.jsonl")]
    out = []
    for r in rows:
        if r["split"] != split:
            continue
        x, sr = sf.read(DATA / r["wav"], dtype="float64", always_2d=True)
        y = run(x)
        out.append({"id": r["id"], "kind": r["kind"],
                    "clicks_per_min": float(np.mean([dsp.click_count(y[:, c]) for c in range(y.shape[1])])),
                    "hiss_db": dsp.hiss_floor(y.mean(1)),
                    "loud_change_db": float(loud_level(y.mean(1)) - loud_level(x.mean(1)))})
        print(out[-1], flush=True)
    return out


def at_rate(run, sr):
    """Play 48 kHz test audio at another context rate: resample first, then the model sees those samples as-is."""
    if sr == dsp.SR:
        return run, lambda v: v
    from math import gcd
    g = gcd(sr, dsp.SR)
    rs = lambda v: signal.resample_poly(v, sr // g, dsp.SR // g)
    return run, rs


def synthetic(run, n=200, sec=4.0, rs=lambda v: v):
    src = Source("test", "test")
    rng = np.random.default_rng(1234)  # fixed: the same 200 clips for every system
    res = []
    for _ in range(n):
        x, c, used = src.example(int(sec * dsp.SR), rng, p_clean=0)
        x, c = rs(x), rs(c)
        y = run(x[:, None])[:, 0]
        res.append({"in": dsp.si_sdr(x, c), "out": dsp.si_sdr(y, c), "damage": used})
    return res


def transparency(run, n=60, sec=10.0, rs=lambda v: v):
    src = Source("test", "test")
    rng = np.random.default_rng(99)
    res = []
    for _ in range(n):
        c = src.segment(int(sec * dsp.SR), rng)
        c = rs(c / (np.abs(c).max() + 1e-9) * 0.9)
        y = run(c[:, None])[:, 0]
        res.append(dsp.si_sdr(y, c))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("system")
    ap.add_argument("--split", default="test")
    ap.add_argument("--skip-real", action="store_true")
    ap.add_argument("--rate", type=int, default=dsp.SR, help="context rate for the synthetic and clean tests (e.g. 44100)")
    a = ap.parse_args()
    if a.rate != dsp.SR:
        a.skip_real = True  # the real set is the gate at 48 kHz; other rates only re-run the two synthetic tests
    if not a.skip_real:
        verify_frozen()
    run = load_system(a.system)
    name = Path(a.system).stem if a.system not in ("input", "baseline") else a.system
    rep = {"system": a.system, "split": a.split}
    if not a.skip_real:
        rep["real"] = real_metrics(run, a.split)
        rep["real_mean"] = {k: float(np.mean([r[k] for r in rep["real"]])) for k in ("clicks_per_min", "hiss_db", "loud_change_db")}
    _, rs = at_rate(run, a.rate)
    syn = synthetic(run, rs=rs)
    rep["synthetic"] = syn
    rep["si_sdr_in"] = float(np.mean([s["in"] for s in syn]))
    rep["si_sdr_out"] = float(np.mean([s["out"] for s in syn]))
    rep["si_sdr_improvement"] = rep["si_sdr_out"] - rep["si_sdr_in"]
    tr = transparency(run, rs=rs)
    rep["transparency_mean"], rep["transparency_worst"] = float(np.mean(tr)), float(np.min(tr))
    ART.mkdir(exist_ok=True)
    (ART / f"eval_{name}_{a.split}{'_noreal' if a.skip_real else ''}{'' if a.rate == dsp.SR else f'_{a.rate}'}.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k not in ("real", "synthetic")}, indent=1))


if __name__ == "__main__":
    sys.exit(main())
