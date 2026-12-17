"""Decode, screen and split every source into data/ (48 kHz).

  data/clean_{train,val,test}.npy   int16 (N, 2) concatenated clean music + *_index.json
  data/noise_{train,test}.npy       float16 (N, 2) real vinyl/tape noise + *_index.json
  data/clicks.npy                   real click shapes cut from the training run-out grooves
  data/real/{dev,test}/*.wav        real rips; test is frozen by data/real_test.sha256
python build_data.py [clean|noise|real]
"""
import hashlib, json, os, subprocess, sys, zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

import dsp

ROOT = Path(__file__).parent
RAW, DATA = ROOT / "raw", ROOT / "data"
# lossless, licence-checked music from a checkout of github.com/Gitguy268/audiocheck-transcode with its raw/ fetched
AUDIOCHECK = Path(os.environ.get("AUDIOCHECK", Path(__file__).resolve().parent.parent / "audiocheck-transcode"))
MAX_SEC = 150


def decode(path, sr=dsp.SR, ch=2):
    out = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", str(ch), "-ar", str(sr),
                          "-af", "aresample=resampler=swr:filter_size=128", "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(out, np.float32).reshape(-1, ch)


def split_of(key, val=0.05, test=0.10):
    h = zlib.crc32(key.encode()) / 2 ** 32
    return "test" if h < test else "val" if h < test + val else "train"


# ---------- clean ----------

def clean_manifest():
    rows = [json.loads(l) for l in open(AUDIOCHECK / "raw/manifest.jsonl")]
    dropped = {json.loads(l)["id"] for l in open(AUDIOCHECK / "data/dropped.jsonl")}
    cut = {}
    for l in open(AUDIOCHECK / "data/native_cutoffs.jsonl"):
        j = json.loads(l)
        cut[j["id"]] = j["cutoff"]
    ok = []
    for r in rows:
        lic = r["licence"]
        good = "publicdomain/zero" in lic or "/licenses/by/" in lic or ("publicdomain/mark" in lic and r["item"].lower().startswith("musopen"))
        if good and r["tag"] != "field" and r["id"] not in dropped and cut.get(r["id"]) is None:
            ok.append(r)
    return ok


def screen_clean(r):
    try:
        x = decode(AUDIOCHECK / "raw" / r["path"])
    except subprocess.CalledProcessError:
        return r, None, {}
    if len(x) > MAX_SEC * dsp.SR:
        s = (len(x) - MAX_SEC * dsp.SR) // 2
        x = x[s:s + MAX_SEC * dsp.SR]
    mid = x.mean(1)
    seg = mid[: 60 * dsp.SR]
    stats = {"clicks_per_min": float(dsp.click_count(seg)), "hiss_db": dsp.hiss_floor(seg),
             "rms_db": float(10 * np.log10(np.mean(seg ** 2) + 1e-12))}
    return r, x, stats


def build_clean():
    rows = clean_manifest()
    print("clean candidates", len(rows))
    buf = {s: [] for s in ("train", "val", "test")}
    idx = {s: [] for s in buf}
    pos = {s: 0 for s in buf}
    log = []
    with ProcessPoolExecutor(6) as ex:
        for r, x, st in ex.map(screen_clean, rows):
            if x is None:
                continue
            key = r["id"] if r["tag"] == "guitarset" or "Musopen" in r["item"] else r["item"]
            s = split_of(key)
            # existing surface noise or hiss in a "clean" target would teach the model to keep it
            # a hiss floor relative to the level: dense mixes have HF music even in their quietest frames;
            # electronic hi-hats count as short events, so the click limit is loose
            keep = bool(st["clicks_per_min"] < 250 and st["hiss_db"] - st["rms_db"] < -45 and st["rms_db"] > -45)
            log.append({"id": r["id"], "split": s, "keep": keep, **st})
            if not keep:
                continue
            q = np.clip(x * 32767, -32768, 32767).astype(np.int16)
            buf[s].append(q)
            idx[s].append({"id": r["id"], "start": pos[s], "len": len(q), "tag": r["tag"], "licence": r["licence"],
                           "creator": r.get("creator"), "url": r["url"]})
            pos[s] += len(q)
    DATA.mkdir(exist_ok=True)
    (DATA / "clean_screen.jsonl").write_text("".join(json.dumps(l) + "\n" for l in log))
    for s in buf:
        np.save(DATA / f"clean_{s}.npy", np.concatenate(buf[s]))
        (DATA / f"clean_{s}_index.json").write_text(json.dumps(idx[s], indent=0))
        print(s, len(idx[s]), "tracks", round(pos[s] / dsp.SR / 3600, 2), "h")


# ---------- noise ----------

NOISE_TEST = ("10_telarc", "12_")  # two run-out grooves held out for the synthetic test
# Freesound search results checked by title: only steady hiss, crackle and surface noise. Left out: drums, crowds,
# traffic, hum, needle drops, start/stop and button sounds, scratching, processed or unclear titles.
FREESOUND_KEEP = {
    452911, 430975, 567300, 241415, 859227, 443338, 375985, 179026, 871027, 150005, 171097, 768959, 68400, 815869,
    242209, 719880, 572531, 837986, 875930, 459700, 856262, 330928, 651862, 701692, 586204,
    531438, 398817, 682193, 464396, 263996, 652624, 266786, 838458, 637931, 493122, 532159, 545287, 545283, 515130,
    515129, 515128, 515127, 505173, 614342, 434822, 500975, 341761, 173934, 456285, 575238, 719879, 725597, 520147,
    670287, 156340, 423897, 57746, 449549, 737438, 737437, 44972, 343758, 343757, 875011,
}


def click_shapes(x, n_max=4000):
    """Cut real click shapes (3 ms) out of run-out groove noise."""
    shapes = []
    for ch in range(x.shape[1]):
        hp = signal.sosfilt(signal.butter(4, 1500, "high", fs=dsp.SR, output="sos"), x[:, ch])
        sig = np.median(np.abs(hp)) / 0.6745
        peaks, _ = signal.find_peaks(np.abs(hp), height=10 * sig, distance=int(0.01 * dsp.SR))
        w = int(0.003 * dsp.SR)
        for p in peaks:
            if w // 4 <= p < len(hp) - w:
                s = hp[p - w // 4:p - w // 4 + w]
                shapes.append(s / (np.abs(s).max() + 1e-12))
    shapes = np.array(shapes, np.float32)
    rng = np.random.default_rng(0)
    return shapes[rng.permutation(len(shapes))[:n_max]]


def build_noise():
    rows = [json.loads(l) for l in open(RAW / "noise_manifest.jsonl")]
    buf = {"train": [], "test": []}
    idx = {"train": [], "test": []}
    pos = {"train": 0, "test": 0}
    shapes = []
    for r in rows:
        if r["id"].startswith("freesound/") and int(r["id"].split("/")[1]) not in FREESOUND_KEEP:
            continue
        try:
            x = decode(RAW / r["path"])
        except subprocess.CalledProcessError:
            print("skip", r["id"]); continue
        if len(x) < dsp.SR:
            continue
        x = x - x.mean(0)
        if r["id"].startswith("hr078"):
            s = "test" if any(k in r["id"] for k in NOISE_TEST) else "train"
            x = x[int(2 * dsp.SR):-int(2 * dsp.SR)]  # skip needle drop / lift
            if s == "train":
                shapes.append(click_shapes(x))
        else:
            s = split_of(r["id"], val=0, test=0.2)
        x = x / (np.std(x) + 1e-9)
        buf[s].append(x.astype(np.float16))
        idx[s].append({"id": r["id"], "kind": r["kind"], "start": pos[s], "len": len(x)})
        pos[s] += len(x)
    for s in buf:
        np.save(DATA / f"noise_{s}.npy", np.concatenate(buf[s]))
        (DATA / f"noise_{s}_index.json").write_text(json.dumps(idx[s], indent=0))
        print("noise", s, len(idx[s]), round(pos[s] / dsp.SR / 60, 1), "min")
    sh = np.concatenate(shapes)
    np.save(DATA / "clicks.npy", sh)
    print("click shapes", len(sh))


# ---------- real rips ----------

def build_real():
    rows = [json.loads(l) for l in open(RAW / "real_manifest.jsonl")]
    out = []
    for r in rows:
        group = r["source"] + ("/" + r["id"].split("/")[0] if r["source"] == "archive.org" else "")
        if "Kolessa" in r["id"]:
            group = "kolessa"
        s = "test" if zlib.crc32(r["id"].encode()) % 2 == 0 else "dev"  # per file; the ABX clips come from test
        if group == "kolessa" and zlib.crc32(r["id"].encode()) % 4:   # 60+ cylinders would swamp the set
            continue
        try:
            x = decode(RAW / r["path"])
        except subprocess.CalledProcessError:
            print("skip", r["id"]); continue
        d = DATA / "real" / s
        d.mkdir(parents=True, exist_ok=True)
        name = Path(r["path"]).stem[:80] + ".wav"
        sf.write(d / name, x, dsp.SR, subtype="FLOAT")
        out.append({**r, "split": s, "wav": f"real/{s}/{name}", "seconds": round(len(x) / dsp.SR, 1)})
    (DATA / "real_index.jsonl").write_text("".join(json.dumps(o, ensure_ascii=False) + "\n" for o in out))
    lines = [f"{hashlib.sha256((DATA / o['wav']).read_bytes()).hexdigest()}  {o['wav']}" for o in out if o["split"] == "test"]
    (DATA / "real_test.sha256").write_text("\n".join(sorted(lines)) + "\n")
    print("real", {s: sum(o["split"] == s for o in out) for s in ("dev", "test")})


if __name__ == "__main__":
    what = sys.argv[1:] or ["clean", "noise", "real"]
    for w in what:
        {"clean": build_clean, "noise": build_noise, "real": build_real}[w]()
