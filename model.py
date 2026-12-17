"""LvW-DeCrackle: a small causal STFT-domain network (ERB gains + deep filter + rumble switch).

forward() runs a whole clip offline; step() runs one frame with explicit state, exactly what the worklet does.
Frame t covers input samples [(t-1)*HOP, (t+1)*HOP); the output segment [(t-1)*HOP, t*HOP) is final after
frame t, so the streaming delay is WIN - 1 samples.
"""
import numpy as np
import torch
from torch import nn

import dsp

NIN = dsp.NERB + 2 * dsp.NDF   # 160 features per frame
KT = 3                          # causal conv over the current and 2 past frames


class DeCrackle(nn.Module):
    def __init__(self, hidden=128):
        super().__init__()
        self.hidden = hidden
        self.register_buffer("win", torch.from_numpy(dsp.window()))
        m = torch.from_numpy(dsp.erb_matrix())
        self.register_buffer("erb", m)                                  # (32, 257) band average
        self.register_buffer("band_of_bin", m.argmax(0))                # (257,) bin -> band
        self.conv = nn.Conv1d(NIN, hidden, KT)
        self.gru = nn.GRU(hidden, hidden, 2, batch_first=True)
        self.head_g = nn.Linear(hidden, dsp.NERB)
        self.head_df = nn.Linear(hidden, dsp.DF_ORDER * dsp.NDF * 2)
        self.head_r = nn.Linear(hidden, 1)
        # start as a pass-through: gains ~0.993, identity deep filter, rumble switch off
        for h, b in ((self.head_g, 5.0), (self.head_df, 0.0), (self.head_r, -5.0)):
            nn.init.normal_(h.weight, std=1e-3)
            nn.init.constant_(h.bias, b)

    # ---- shared pieces ----
    def features(self, X):
        """X: complex (..., 257) -> (..., 160)."""
        p = X.real ** 2 + X.imag ** 2
        e = (10 * torch.log10(p @ self.erb.T + 1e-12) + 50) / 30
        lo = X[..., : dsp.NDF]
        c = lo * (lo.abs() + 1e-8) ** -0.7          # magnitude compressed to |X|^0.3, phase kept
        return torch.cat([e, c.real, c.imag], -1)

    def heads(self, h):
        g = torch.sigmoid(self.head_g(h))[..., self.band_of_bin]                    # (..., 257)
        d = self.head_df(h).unflatten(-1, (dsp.DF_ORDER, dsp.NDF, 2))
        d = 0.5 * torch.tanh(d)
        coef = torch.complex(d[..., 0], d[..., 1])                                    # (..., ORDER, NDF)
        r = torch.sigmoid(self.head_r(h))[..., 0]
        return g, coef, r

    @staticmethod
    def apply(X, g, coef, Xhist):
        """X (..., 257) current frame, Xhist (..., ORDER, NDF) = low bins of frames t, t-1, t-2.
        Low bins: band gain on the current frame plus learned taps, so they can be cut as deep as the rest."""
        Y = X * g
        low = Xhist[..., 0, :] * g[..., : dsp.NDF] + (coef * Xhist).sum(-2)
        return torch.cat([low, Y[..., dsp.NDF:]], -1)

    # ---- offline ----
    def forward(self, x, x_lp):
        """x, x_lp (B, L), L a multiple of HOP; x_lp = causal 30 Hz lowpass of x. Returns y (B, L)."""
        B, L = x.shape
        H, W = dsp.HOP, dsp.WIN
        xp = nn.functional.pad(x, (H, H))
        X = torch.fft.rfft(xp.unfold(-1, W, H) * self.win, dim=-1)                  # (B, T, 257), T = L/H + 1
        T = X.shape[1]
        f = self.features(X).transpose(1, 2)
        f = self.conv(nn.functional.pad(f, (KT - 1, 0))).relu().transpose(1, 2)
        h, _ = self.gru(f)
        g, coef, r = self.heads(h)
        lo = X[..., : dsp.NDF]
        hist = torch.stack([nn.functional.pad(lo, (0, 0, i, 0))[:, :T] for i in range(dsp.DF_ORDER)], 2)
        Y = self.apply(X, g, coef, hist)
        fr = torch.fft.irfft(Y, n=W, dim=-1) * self.win                               # (B, T, W)
        y = nn.functional.fold(fr.transpose(1, 2), (1, (T - 1) * H + W), (1, W), stride=(1, H))[:, 0, 0]
        y = y[:, H:H + L]
        # rumble switch: r of frame t ramps over the segment [(t-1)H, tH) that frame t completes
        rp = torch.cat([r[:, :1] * 0, r], 1)                                          # r_{-1} = 0
        ramp = torch.arange(1, H + 1, device=x.device) / H
        seg = rp[:, :-1, None] + (rp[:, 1:, None] - rp[:, :-1, None]) * ramp          # (B, T, H)
        rs = seg[:, 1:].reshape(B, -1)[:, :L]
        return y - rs * x_lp, (g, r)

    # ---- streaming (exported to ONNX; mirrored by the worklet kernel) ----
    def init_state(self, batch=1):
        z = lambda *s: torch.zeros(batch, *s)
        return z(KT - 1, NIN), z(2, self.hidden), z(dsp.DF_ORDER - 1, dsp.NDF, 2)

    def step(self, Xri, fhist, hgru, lohist):
        """One frame, real-valued throughout (ONNX has no complex type).
        Xri (B, 257, 2); fhist (B, 2, 160) features of t-2, t-1; hgru (B, 2, H); lohist (B, 2, 64, 2) low bins of t-1, t-2.
        Returns Yri (B, 257, 2), r (B,), new fhist, hgru, lohist."""
        re, im = Xri[..., 0], Xri[..., 1]
        p = re * re + im * im
        e = (10 * torch.log10(p @ self.erb.T + 1e-12) + 50) / 30
        lr, li = re[:, : dsp.NDF], im[:, : dsp.NDF]
        s = (torch.sqrt(lr * lr + li * li) + 1e-8) ** -0.7
        f = torch.cat([e, lr * s, li * s], -1)
        fw = torch.cat([fhist, f[:, None]], 1)                                        # (B, 3, 160)
        c = (fw.flatten(1) @ self.conv.weight.permute(0, 2, 1).flatten(1).T + self.conv.bias).relu()
        h, hn = self.gru(c[:, None], hgru.transpose(0, 1).contiguous())
        h = h[:, 0]
        g = torch.sigmoid(self.head_g(h))[:, self.band_of_bin]
        d = 0.5 * torch.tanh(self.head_df(h)).unflatten(-1, (dsp.DF_ORDER, dsp.NDF, 2))
        r = torch.sigmoid(self.head_r(h))[:, 0]
        hist = torch.cat([Xri[:, None, : dsp.NDF], lohist], 1)                       # (B, 3, 64, 2): t, t-1, t-2
        hr, hi = hist[..., 0], hist[..., 1]
        cr, ci = d[..., 0], d[..., 1]
        gl = g[:, : dsp.NDF]
        yr = hr[:, 0] * gl + (cr * hr - ci * hi).sum(1)
        yi = hi[:, 0] * gl + (cr * hi + ci * hr).sum(1)
        Yr = torch.cat([yr, re[:, dsp.NDF:] * g[:, dsp.NDF:]], 1)
        Yi = torch.cat([yi, im[:, dsp.NDF:] * g[:, dsp.NDF:]], 1)
        return torch.stack([Yr, Yi], -1), r, fw[:, 1:], hn.transpose(0, 1), hist[:, :-1]


def stream(model, x, x_lp):
    """Run step() over a mono clip exactly like the worklet does; the output is aligned with x."""
    H, W = dsp.HOP, dsp.WIN
    win = model.win.numpy()
    L = len(x)
    xp = np.concatenate([np.zeros(H), x, np.zeros(H)])
    st = model.init_state()
    ola = np.zeros(L + 2 * H + W)
    out = np.zeros(L)
    r_prev = 0.0
    with torch.no_grad():
        for t in range(L // H + 1):
            fr = xp[t * H:t * H + W] * win
            X = np.fft.rfft(fr)
            Xri = torch.tensor(np.stack([X.real, X.imag], -1), dtype=torch.float32)[None]
            Yri, r, *st = model.step(Xri, *st)
            Y = Yri[0, :, 0].numpy() + 1j * Yri[0, :, 1].numpy()
            ola[t * H:t * H + W] += np.fft.irfft(Y, W) * win
            r = float(r[0])
            if t >= 1:
                s = (t - 1) * H
                ramp = r_prev + (r - r_prev) * np.arange(1, H + 1) / H
                out[s:s + H] = ola[t * H:t * H + H] - ramp * x_lp[s:s + H]
            r_prev = r
    return out


def lowpass(x):
    from scipy import signal
    return signal.sosfilt(dsp.rumble_sos(), x, axis=-1)


if __name__ == "__main__":  # self-check: pass-through at init, and offline == streaming
    torch.manual_seed(0)
    m = DeCrackle().eval()
    print("params", sum(p.numel() for p in m.parameters()))
    x = np.random.default_rng(0).standard_normal(dsp.HOP * 40) * 0.1
    xl = lowpass(x)
    with torch.no_grad():
        y, _ = m(torch.tensor(x, dtype=torch.float32)[None], torch.tensor(xl, dtype=torch.float32)[None])
    y = y[0].numpy()
    print("init SI-SDR vs input", dsp.si_sdr(y, x))
    for h in (m.head_g, m.head_df, m.head_r):  # parity must hold away from the pass-through start too
        torch.nn.init.normal_(h.weight, std=0.3); torch.nn.init.normal_(h.bias, std=1.0)
    with torch.no_grad():
        y, _ = m(torch.tensor(x, dtype=torch.float32)[None], torch.tensor(xl, dtype=torch.float32)[None])
    y = y[0].numpy()
    print("random heads SI-SDR vs input", dsp.si_sdr(y, x))
    ys = stream(m, x, xl)
    err = np.abs(ys - y).max()
    print("stream vs offline max err", err)
    assert err < 1e-4
