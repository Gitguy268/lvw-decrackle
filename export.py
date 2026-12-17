"""Export a checkpoint: ONNX step model (fp32, fp16, int8), worklet weights, parity checks, worklet build.

python export.py runs/main/best.pt
  export/lvw-decrackle.onnx, -fp16.onnx, -int8.onnx   one frame per call, state in/out
  export/weights.f16 + meta.json                       worklet weights (fp16)
  export/model-f16.pt                                  the checkpoint with fp16-rounded weights (what ships)
  export/ref_in.f32, ref_out.f32                       reference audio for the worklet parity test
  export/parity.json                                   every format against PyTorch
"""
import json, subprocess, sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

import dsp
from data import Source
from model import DeCrackle, lowpass, stream

ROOT = Path(__file__).parent
OUT = ROOT / "export"


def worklet_weights(m):
    sd = {k: v.detach().float() for k, v in m.state_dict().items()}
    parts = [sd["conv.weight"].permute(0, 2, 1).reshape(m.hidden, -1), sd["conv.bias"]]  # rows [t-2 | t-1 | t]
    for l in (0, 1):
        parts += [sd[f"gru.weight_ih_l{l}"], sd[f"gru.bias_ih_l{l}"], sd[f"gru.weight_hh_l{l}"], sd[f"gru.bias_hh_l{l}"]]
    parts += [torch.cat([sd["head_g.weight"], sd["head_df.weight"], sd["head_r.weight"]]),
              torch.cat([sd["head_g.bias"], sd["head_df.bias"], sd["head_r.bias"]])]
    return torch.cat([p.flatten() for p in parts]).numpy()


def onnx_stream(sess, x, xl, win):
    """The same loop as model.stream, but each frame through an ONNX session."""
    H, W = dsp.HOP, dsp.WIN
    xp = np.concatenate([np.zeros(H), x, np.zeros(H)])
    st = [np.zeros((1, 2, 160), np.float32), np.zeros((1, 2, 128), np.float32), np.zeros((1, 2, 64, 2), np.float32)]
    ola, out, rp = np.zeros(len(x) + 2 * H + W), np.zeros(len(x)), 0.0
    for t in range(len(x) // H + 1):
        X = np.fft.rfft(xp[t * H:t * H + W] * win)
        Y, r, *st = sess.run(None, {"spec": np.stack([X.real, X.imag], -1)[None].astype(np.float32),
                                     "feat_hist": st[0], "gru_state": st[1], "low_hist": st[2]})
        ola[t * H:t * H + W] += np.fft.irfft(Y[0, :, 0] + 1j * Y[0, :, 1], W) * win
        r = float(r[0])
        if t:
            s = (t - 1) * H
            out[s:s + H] = ola[t * H:t * H + H] - (rp + (r - rp) * np.arange(1, H + 1) / H) * xl[s:s + H]
        rp = r
    return out


def main(ck):
    OUT.mkdir(exist_ok=True)
    m = DeCrackle()
    m.load_state_dict(torch.load(ck, map_location="cpu")["model"])
    with torch.no_grad():  # ship fp16 weights; every check below uses the rounded model
        for p in m.parameters():
            p.copy_(p.half().float())
    m.eval()
    torch.save({"model": m.state_dict(), "source": str(ck)}, OUT / "model-f16.pt")

    w = worklet_weights(m)
    w.astype(np.float16).tofile(OUT / "weights.f16")
    (OUT / "meta.json").write_text(json.dumps({"edges": dsp.erb_edges().tolist(), "params": int(w.size)}))

    # ONNX: one frame
    st = m.init_state()
    args = (torch.zeros(1, dsp.NB, 2), *st)
    names_in = ["spec", "feat_hist", "gru_state", "low_hist"]
    names_out = ["spec_out", "rumble", "feat_hist_out", "gru_state_out", "low_hist_out"]
    f32 = OUT / "lvw-decrackle.onnx"
    torch.onnx.export(_Step(m), args, str(f32), input_names=names_in, output_names=names_out, opset_version=17,
                      dynamo=False)
    from onnxconverter_common import float16
    import onnx
    onnx.save(float16.convert_float_to_float16(onnx.load(f32), keep_io_types=True), OUT / "lvw-decrackle-fp16.onnx")
    from onnxruntime.quantization import QuantType, quantize_dynamic
    # /MatMul is the fixed power -> ERB band matrix: in int8 it shifts every band level (22.6 dB parity).
    # GRU has no dynamic int8 kernel in onnxruntime, so only the conv and heads are int8.
    quantize_dynamic(f32, OUT / "lvw-decrackle-int8.onnx", weight_type=QuantType.QInt8, nodes_to_exclude=["/MatMul"])

    # reference audio: 6 s of held-out music with damage
    rng = np.random.default_rng(5)
    x, c, used = Source("test", "test").example(6 * dsp.SR // dsp.HOP * dsp.HOP, rng, p_clean=0)
    xl = lowpass(x)
    ref = stream(m, x, xl)
    with torch.no_grad():
        off = m(torch.tensor(x, dtype=torch.float32)[None], torch.tensor(xl, dtype=torch.float32)[None])[0][0].numpy()
    x.astype(np.float32).tofile(OUT / "ref_in.f32")
    ref.astype(np.float32).tofile(OUT / "ref_out.f32")
    win = dsp.window()
    par = {"damage": used, "offline_vs_stream_max_abs": float(np.abs(off - ref).max())}
    for name in ("lvw-decrackle.onnx", "lvw-decrackle-fp16.onnx", "lvw-decrackle-int8.onnx"):
        sess = ort.InferenceSession(str(OUT / name), providers=["CPUExecutionProvider"])
        y = onnx_stream(sess, x, xl, win)
        par[name] = {"max_abs": float(np.abs(y - ref).max()), "si_sdr_vs_torch_db": float(dsp.si_sdr(y, ref)),
                     "size_bytes": (OUT / name).stat().st_size}
    (OUT / "parity.json").write_text(json.dumps(par, indent=1))
    print(json.dumps(par, indent=1))
    subprocess.run(["node", str(ROOT / "worklet/build.mjs")], check=True)


class _Step(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, spec, fh, hg, lh):
        return self.m.step(spec, fh, hg, lh)


if __name__ == "__main__":
    main(sys.argv[1])
