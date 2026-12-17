"""Train LvW-DeCrackle on the M4. python train.py [--steps N] [--out runs/main]"""
import argparse, json, math, os, time
from pathlib import Path

import numpy as np
import torch
from scipy import signal

import dsp
from data import Source, TrainSet, transfer_chain
from model import DeCrackle

RES = (256, 512, 1024, 2048)


def spec_loss(y, c):
    loss = 0
    for n in RES:
        w = torch.hann_window(n, device=y.device)
        Y = torch.stft(y, n, n // 4, window=w, return_complex=True)
        C = torch.stft(c, n, n // 4, window=w, return_complex=True)
        ym, cm = (Y.abs() + 1e-8) ** 0.3, (C.abs() + 1e-8) ** 0.3
        loss = loss + (ym - cm).pow(2).mean() + (ym * Y / (Y.abs() + 1e-8) - cm * C / (C.abs() + 1e-8)).abs().pow(2).mean()
    return loss / len(RES)


def si_sdr_t(y, c):
    c = c - c.mean(-1, keepdim=True)
    y = y - y.mean(-1, keepdim=True)
    t = (y * c).sum(-1, keepdim=True) / (c.pow(2).sum(-1, keepdim=True) + 1e-8) * c
    return 10 * torch.log10(t.pow(2).sum(-1) / ((y - t).pow(2).sum(-1) + 1e-10) + 1e-10)


def val_set(n=96, sec=4.0):
    src = Source("val", "train")
    rng = np.random.default_rng(7)
    sos = dsp.rumble_sos()
    out = []
    for i in range(n):
        x, c, used = src.example(int(sec * dsp.SR) // dsp.HOP * dsp.HOP, rng, p_clean=0.25)
        x, c = transfer_chain(x, c, rng)
        out.append((x, signal.sosfilt(sos, x), c, not used))
    return out


def val_clean(n=24, sec=4.0):
    """Full-scale, full-band clean val music: what eval's transparency gate sees (val_set's clean clips are
    turned down and sometimes low-passed, so they flatter transparency)."""
    src = Source("val", "train")
    rng = np.random.default_rng(11)
    sos = dsp.rumble_sos()
    out = []
    for _ in range(n):
        c = src.segment(int(sec * dsp.SR) // dsp.HOP * dsp.HOP, rng)
        c = c / (np.abs(c).max() + 1e-9) * 0.9
        out.append((c, signal.sosfilt(sos, c), c, True))
    return out


@torch.no_grad()
def validate(model, vs, dev):
    model.eval()
    imp, tr = [], []
    for x, xl, c, clean in vs:
        y, _ = model(torch.tensor(x, dtype=torch.float32, device=dev)[None], torch.tensor(xl, dtype=torch.float32, device=dev)[None])
        y = y[0].cpu().numpy()
        if clean:
            tr.append(dsp.si_sdr(y, c))
        else:
            imp.append(dsp.si_sdr(y, c) - dsp.si_sdr(x, c))
    model.train()
    return (float(np.mean(imp)) if imp else 0.0), float(np.mean(tr)), float(np.min(tr))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default="runs/main")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--init", help="start from these weights with a fresh optimizer (a new run on changed data)")
    ap.add_argument("--warmup", type=int, default=1000)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    # DEVICE=cpu when another job holds the GPU (CPU is 0.47 s/step against MPS 0.30 alone)
    dev = os.environ.get("DEVICE") or ("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(0)
    model = DeCrackle().to(dev)
    opt = torch.optim.AdamW(model.parameters(), a.lr, weight_decay=1e-4)
    step, best = 0, -1e9
    if a.resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=dev)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); step, best = ck["step"], ck["best"]
    elif a.init:
        model.load_state_dict(torch.load(a.init, map_location=dev)["model"])
    sched = lambda s: min(1, s / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps))
    dl = torch.utils.data.DataLoader(TrainSet(seed=step), batch_size=a.batch, num_workers=6, persistent_workers=True,
                                     prefetch_factor=4)
    vs, vc = val_set(), val_clean()
    log = open(out / "log.jsonl", "a")
    t0, run_loss, skipped = time.time(), [], 0
    for x, xl, c in dl:
        if step >= a.steps:
            break
        x, xl, c = x.to(dev), xl.to(dev), c.to(dev)
        for g in opt.param_groups:
            g["lr"] = a.lr * sched(step)
        y, _ = model(x, xl)
        sdr = si_sdr_t(y, c).clamp(max=50)
        loss = spec_loss(y, c) - 0.01 * sdr.mean()
        opt.zero_grad()
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not (torch.isfinite(loss) and torch.isfinite(gn)):
            # v1 went NaN once at step ~6100 on clean data; one bad step must not poison the weights
            skipped += 1
            print(f"step {step}: non-finite loss/grad, skipped ({skipped} so far)", flush=True)
            opt.zero_grad()
            continue
        opt.step()
        step += 1
        run_loss.append(loss.item())
        if step % 200 == 0:
            print(f"step {step} loss {np.mean(run_loss):.4f} {(time.time() - t0) / 200:.3f}s/step", flush=True)
            run_loss, t0 = [], time.time()
        if step % 2000 == 0 or step == a.steps:
            imp, tm, tw = validate(model, vs, dev)
            _, fm, fw = validate(model, vc, dev)
            # pick checkpoints by damage removed, but only those that leave full-scale clean music alone
            score = imp + min(0.0, fm - 34.0) + min(0.0, fw - 28.0)
            rec = {"step": step, "val_si_sdr_impr": imp, "val_transp_mean": tm, "val_transp_worst": tw,
                   "val_full_transp_mean": fm, "val_full_transp_worst": fw, "score": score}
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(rec, flush=True)
            ck = {"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "best": max(best, score)}
            if score > best:
                best = score
                torch.save({"model": model.state_dict(), "step": step, "val": rec}, out / "best.pt")
            torch.save(ck, out / "last.pt")
            torch.save({"model": model.state_dict(), "step": step, "val": rec}, out / f"step{step:05d}.pt")
            t0 = time.time()


if __name__ == "__main__":
    main()
