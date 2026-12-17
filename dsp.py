"""Shared signal code: STFT layout, ERB bands, synthetic damage, metrics and the baseline declicker.

Everything here runs at 48 kHz. The worklet runs the same frame layout at the context rate (44.1 or 48 kHz).
"""
import numpy as np
from scipy import signal
from scipy.linalg import solve_toeplitz

SR = 48000
WIN, HOP = 512, 256          # 10.7 ms window, 50 % overlap, sqrt-Hann analysis and synthesis
NB = WIN // 2 + 1            # 257 bins
NERB = 32                    # ERB bands for the gains
NDF, DF_ORDER = 64, 3        # deep filter on bins 0..63 (0-6 kHz at 48 kHz), current + 2 past frames
RUMBLE_HZ = 30.0


def window():
    return np.sqrt(np.hanning(WIN + 1)[:WIN]).astype(np.float32)  # periodic sqrt-Hann, sums to 1 at 50 %


def erb_edges(nb=NB, nerb=NERB, sr=SR, min_width=2):
    """Band start bins (length nerb+1): ERB-spaced, each band at least min_width bins wide."""
    hz = lambda e: (10 ** (e / 21.4) - 1) / 0.00437
    erb = lambda f: 21.4 * np.log10(1 + 0.00437 * f)
    edges = [0]
    targets = hz(np.linspace(0, erb(sr / 2), nerb + 1))[1:] / (sr / 2) * (nb - 1)
    for i, t in enumerate(targets):
        left = nerb - i - 1                    # bands still to place after this one
        e = int(round(t))
        e = max(e, edges[-1] + min_width)
        e = min(e, nb - left * min_width)
        edges.append(e)
    edges[-1] = nb
    return np.array(edges)


def erb_matrix():
    """(NERB, NB) band-average matrix; its 0/1 pattern also spreads band gains back to bins."""
    e = erb_edges()
    m = np.zeros((NERB, NB), np.float32)
    for b in range(NERB):
        m[b, e[b]:e[b + 1]] = 1.0 / (e[b + 1] - e[b])
    return m


def rumble_sos(sr=SR):
    return signal.butter(4, RUMBLE_HZ, "low", fs=sr, output="sos").astype(np.float64)


# ---------- synthetic damage ----------

def pink(n, rng):
    f = np.fft.rfftfreq(n, 1 / SR)
    spec = (rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f))) / np.sqrt(np.maximum(f, 20.0))
    x = np.fft.irfft(spec, n)
    return x / (np.std(x) + 1e-12)


def tape_hiss(n, rng):
    """White noise with the treble lift of tape hiss (high shelf around 3-8 kHz)."""
    x = rng.standard_normal(n)
    fc = rng.uniform(2500, 8000)
    b, a = signal.butter(1, fc, "high", fs=SR)
    x = x * rng.uniform(0.2, 0.6) + signal.lfilter(b, a, x)
    if rng.random() < 0.5:  # tape and playback bandwidth
        x = signal.sosfilt(signal.butter(2, rng.uniform(12000, 20000), "low", fs=SR, output="sos"), x)
    return x / (np.std(x) + 1e-12)


def parametric_click(rng):
    """A short wideband pulse: damped oscillation or bipolar spike, 0.05-2 ms."""
    w = int(rng.uniform(0.05e-3, 2e-3) * SR) + 2
    t = np.arange(w)
    if rng.random() < 0.5:
        x = np.exp(-t / max(1, w / rng.uniform(2, 6))) * np.cos(2 * np.pi * rng.uniform(500, 12000) / SR * t + rng.uniform(0, 6.3))
    else:
        x = np.zeros(w)
        x[0] = 1
        x[1:] = -rng.uniform(0.2, 1.0) * np.exp(-t[1:] / max(1, w / 3))
    return x / (np.abs(x).max() + 1e-12)


def add_impulses(n, rate, amp_db, shapes, rng, burst=None):
    """Poisson impulses at `rate` per second; amplitudes log-uniform in amp_db (peak dBFS)."""
    out = np.zeros(n)
    k = rng.poisson(rate * n / SR)
    if burst is not None:
        pos = burst[rng.integers(0, len(burst), k)] if len(burst) else np.array([], int)
    else:
        pos = rng.integers(0, n, k)
    for p in pos:
        s = shapes[rng.integers(len(shapes))] if shapes is not None and rng.random() < 0.7 else parametric_click(rng)
        a = 10 ** (rng.uniform(*amp_db) / 20) * rng.choice([-1, 1])
        m = min(len(s), n - p)
        out[p:p + m] += a * s[:m]
    return out


def rumble(n, rng):
    x = signal.sosfilt(signal.butter(2, [rng.uniform(8, 12), rng.uniform(22, 32)], "band", fs=SR, output="sos"),
                       rng.standard_normal(n + SR))[SR:]
    t = np.arange(n) / SR
    for f in rng.uniform(10, 30, rng.integers(0, 3)):  # motor and arm resonance tones
        x += rng.uniform(0.3, 1.5) * np.std(x) * np.sin(2 * np.pi * f * t + rng.uniform(0, 6.3))
    return x / (np.std(x) + 1e-12)


def scratch(n, rng, shapes):
    """A scratch: a big click repeating once per revolution (33 1/3 or 45 rpm), with a low thump."""
    period = int(SR * (60 / rng.choice([33.333, 45.0, 78.0])))
    out = np.zeros(n)
    amp = 10 ** (rng.uniform(-24, -3) / 20)
    thump_b, thump_a = signal.butter(2, rng.uniform(60, 300), "low", fs=SR)
    for p in range(int(rng.integers(0, period)), n, period):
        c = np.concatenate([parametric_click(rng), np.zeros(int(0.004 * SR))])
        c = c + rng.uniform(1, 4) * signal.lfilter(thump_b, thump_a, c)
        c = np.concatenate([c] * int(rng.integers(1, 4)))  # scratches often give a short run of ticks
        m = min(len(c), n - p)
        out[p:p + m] += amp * rng.uniform(0.6, 1.0) * c[:m] / (np.abs(c).max() + 1e-12)
    return out


def damage(clean, rng, real_noise=None, shapes=None, p_clean=0.2):
    """Return (noisy, components) for a mono clean segment at 48 kHz. clean is not changed.

    real_noise: optional callable (n, rng) -> unit-std real noise segment (vinyl run-out, tape).
    """
    n = len(clean)
    rms = np.sqrt(np.mean(clean ** 2)) + 1e-5
    d = np.zeros(n)
    used = []
    if rng.random() < p_clean:
        return clean.copy(), used
    while not used:
        if rng.random() < 0.6:   # clicks
            d += add_impulses(n, rng.uniform(0.3, 30), (-45, -6), shapes, rng); used.append("clicks")
        if rng.random() < 0.4:   # crackle bursts: dense small ticks in short bursts
            starts = rng.integers(0, n, rng.integers(1, 6))
            idx = np.concatenate([np.arange(s, min(n, s + int(rng.uniform(0.05, 1.5) * SR))) for s in starts])
            d += add_impulses(n, rng.uniform(100, 3000) * len(idx) / n, (-55, -25), shapes, rng, burst=idx)
            used.append("crackle")
        if rng.random() < 0.25:  # steady fine crackle (worn record)
            d += add_impulses(n, rng.uniform(50, 800), (-60, -32), shapes, rng); used.append("fine_crackle")
        if rng.random() < 0.4:
            d += pink(n, rng) * rms * 10 ** (-rng.uniform(12, 45) / 20); used.append("pink")
        if rng.random() < 0.4:
            d += tape_hiss(n, rng) * rms * 10 ** (-rng.uniform(12, 45) / 20); used.append("tape_hiss")
        if rng.random() < 0.25:
            d += rumble(n, rng) * rms * 10 ** (-rng.uniform(0, 30) / 20); used.append("rumble")
        if rng.random() < 0.15:
            d += scratch(n, rng, shapes); used.append("scratch")
        if real_noise is not None and rng.random() < 0.5:
            d += real_noise(n, rng) * rms * 10 ** (-rng.uniform(6, 40) / 20); used.append("real")
    return clean + d, used


# ---------- metrics ----------

def si_sdr(est, ref):
    ref = ref - ref.mean()
    est = est - est.mean()
    a = np.dot(est, ref) / (np.dot(ref, ref) + 1e-12)
    t = a * ref
    return 10 * np.log10((t @ t + 1e-12) / ((est - t) @ (est - t) + 1e-12))


def click_count(x, sr=SR, order=32, block=1024, k=12.0, max_ms=1.5, gap_ms=4.0):
    """Clicks per minute on a mono signal, from the residual of a block-wise AR model (Vaseghi/Godsill).

    Residual samples above k robust sigmas are grouped (gaps under gap_ms join); only groups shorter than
    max_ms count, so musical onsets (longer residual bursts) are not counted as clicks.
    Frozen evaluation detector: neither the model nor the baseline uses it.
    """
    x = np.asarray(x, np.float64)
    events = 0
    for s in range(0, len(x) - block, block):
        b = x[s:s + block]
        if np.max(np.abs(b)) < 1e-4:
            continue
        r = np.correlate(b, b, "full")[block - 1:block + order]
        if r[0] <= 0:
            continue
        r[0] *= 1.0001
        a = solve_toeplitz(r[:order], r[1:order + 1])
        e = b[order:] - signal.lfilter(np.r_[0, a], [1], b)[order:]
        hot = np.flatnonzero(np.abs(e) > k * (np.median(np.abs(e)) / 0.6745 + 1e-9))
        if len(hot):
            groups = np.split(hot, np.flatnonzero(np.diff(hot) > gap_ms * 1e-3 * sr) + 1)
            events += sum(g[-1] - g[0] <= max_ms * 1e-3 * sr for g in groups)
    return events / (len(x) / sr / 60)


def hiss_floor(x, sr=SR, lo=4000, hi=16000):
    """dBFS of the 4-16 kHz band in the quietest 10 % of 2048-sample frames (the noise floor)."""
    f, t, S = signal.stft(x, sr, nperseg=2048, noverlap=1024)
    band = (f >= lo) & (f < min(hi, sr / 2))
    p = np.mean(np.abs(S[band]) ** 2, axis=0) * 2  # x2: one-sided
    loud = np.mean(np.abs(S) ** 2, axis=0) > 1e-10  # skip digital silence
    return float(10 * np.log10(np.percentile(p[loud], 10) + 1e-12)) if loud.any() else -120.0


# ---------- baseline ----------

def median_declick(x, width=5, k=15.0, scale_win=1001):  # v2: tuned on real dev, scripts/calib_baseline.py
    """Standard median-filter declicker: samples far from the running median are replaced by it."""
    from scipy import ndimage
    x = np.asarray(x, np.float64)
    m = ndimage.median_filter(x, width, mode="constant")  # == signal.medfilt, much faster for wide windows
    d = x - m
    sig = ndimage.median_filter(np.abs(d), scale_win, mode="constant") / 0.6745 + 1e-9  # local robust scale
    bad = np.abs(d) > k * sig
    bad = np.convolve(bad, np.ones(5), "same") > 0  # widen each detection by 2 samples
    y = x.copy()
    y[bad] = m[bad]
    return y
