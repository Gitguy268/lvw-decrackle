"""Training/eval examples: clean music segments + synthetic and real damage, made on the fly."""
import json
from pathlib import Path

import numpy as np
import torch
from scipy import signal

import dsp

DATA = Path(__file__).parent / "data"


class Source:
    def __init__(self, split, noise_split):
        self.clean = np.load(DATA / f"clean_{split}.npy", mmap_mode="r")
        self.index = json.loads((DATA / f"clean_{split}_index.json").read_text())
        self.noise = np.load(DATA / f"noise_{noise_split}.npy", mmap_mode="r")
        self.nindex = json.loads((DATA / f"noise_{noise_split}_index.json").read_text())
        self.shapes = np.load(DATA / "clicks.npy")
        w = np.array([t["len"] for t in self.index], float)
        self.p = w / w.sum()

    def real_noise(self, n, rng):
        t = self.nindex[rng.integers(len(self.nindex))]
        ch = rng.integers(2)
        if t["len"] <= n:
            x = np.resize(np.asarray(self.noise[t["start"]:t["start"] + t["len"], ch], np.float64), n)
        else:
            s = t["start"] + rng.integers(t["len"] - n)
            x = np.asarray(self.noise[s:s + n, ch], np.float64)
        return x / (np.std(x) + 1e-9)

    def segment(self, n, rng):
        while True:
            t = self.index[rng.choice(len(self.index), p=self.p)]
            if t["len"] <= n:
                continue
            s = t["start"] + rng.integers(t["len"] - n)
            seg = np.asarray(self.clean[s:s + n], np.float64) / 32768
            c = seg[:, rng.integers(2)] if rng.random() < 0.7 else seg.mean(1)
            if np.sqrt(np.mean(c ** 2)) > 10 ** (-50 / 20):
                return c

    def example(self, n, rng, p_clean=0.2):
        c = self.segment(n, rng)
        if rng.random() < 0.3:  # old, dull recordings: the target is band-limited too
            c = signal.sosfilt(signal.butter(4, rng.uniform(3500, 14000), "low", fs=dsp.SR, output="sos"), c)
        c = c * 10 ** (rng.uniform(-24, 0) / 20) / (np.abs(c).max() + 1e-9) * 0.9
        x, used = dsp.damage(c, rng, self.real_noise, self.shapes, p_clean)
        peak = np.abs(x).max()
        if peak > 0.99:
            c, x = c / peak * 0.99, x / peak * 0.99
        return x, c, used


def transfer_chain(x, c, rng, p=0.5):
    """Real rips are band-limited after the damage (transfer chain, lossy codec): low-pass input and target alike.
    Without this the model learned to spot damage by its content above ~12 kHz and left real rips untouched."""
    if rng.random() >= p:
        return x, c
    sos = signal.butter(8, rng.uniform(4000, 16000), "low", fs=dsp.SR, output="sos")
    return signal.sosfilt(sos, x), signal.sosfilt(sos, c)


class TrainSet(torch.utils.data.IterableDataset):
    def __init__(self, seconds=2.0, seed=0):
        self.n = int(seconds * dsp.SR) // dsp.HOP * dsp.HOP
        self.seed = seed

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([self.seed, info.id if info else 0])
        src = Source("train", "train")
        sos = dsp.rumble_sos()
        while True:
            x, c, _ = src.example(self.n, rng)
            x, c = transfer_chain(x, c, rng)
            yield (torch.tensor(x, dtype=torch.float32), torch.tensor(signal.sosfilt(sos, x), dtype=torch.float32),
                   torch.tensor(c, dtype=torch.float32))
