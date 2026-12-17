"""Publish the exported model to Hugging Face (Lucasgitguy-co/LvW-DeCrackle). The GitHub repo is pushed by hand.

python publish.py [--stage-only]   (after export.py and eval.py; reads hf/README.md as the model card)
"""
import json, shutil, sys
from pathlib import Path

import torch
from huggingface_hub import HfApi
from safetensors.torch import save_file

ROOT = Path(__file__).parent
EXP, HF = ROOT / "export", ROOT / "hf"
REPO = "Lucasgitguy-co/LvW-DeCrackle"


def main():
    stage = HF / "stage"
    if stage.exists():
        shutil.rmtree(stage)
    (stage / "reference").mkdir(parents=True)
    (stage / "worklet").mkdir()
    (stage / "eval").mkdir()
    sd = torch.load(EXP / "model-f16.pt", map_location="cpu")["model"]
    save_file({k: v.contiguous() for k, v in sd.items() if k not in ("win", "erb", "band_of_bin")}, stage / "model.safetensors")
    (stage / "config.json").write_text(json.dumps({
        "architecture": "DeCrackle", "parameters": int(sum(v.numel() for k, v in sd.items() if k not in ("win", "erb", "band_of_bin"))),
        "sample_rate": 48000, "win": 512, "hop": 256, "erb_bands": 32, "deep_filter_bins": 64, "deep_filter_order": 3,
        "gru_hidden": 128, "gru_layers": 2, "rumble_lowpass_hz": 30, "weights": "fp16 values stored as fp32",
        "code": "https://github.com/Gitguy268/lvw-decrackle"}, indent=1))
    for f in ("lvw-decrackle.onnx", "lvw-decrackle-fp16.onnx", "lvw-decrackle-int8.onnx", "weights.f16", "meta.json", "parity.json"):
        shutil.copy(EXP / f, stage / f)
    for f in ("ref_in.f32", "ref_out.f32"):
        shutil.copy(EXP / f, stage / "reference" / f)
    shutil.copy(ROOT / "worklet/decrackle.js", stage / "worklet/decrackle.js")
    for f in (ROOT / "artifacts").glob("*.json"):
        shutil.copy(f, stage / "eval" / f.name)
    shutil.copy(HF / "README.md", stage / "README.md")
    shutil.copy(ROOT / "ATTRIBUTION.md", stage / "ATTRIBUTION.md")
    shutil.copy(ROOT / "NOTICE", stage / "NOTICE")
    if "--stage-only" in sys.argv:
        print("staged in", stage)
        return
    api = HfApi()
    api.create_repo(REPO, exist_ok=True, private=False)
    api.upload_folder(repo_id=REPO, folder_path=str(stage), commit_message="LvW-DeCrackle v1")
    print("https://huggingface.co/" + REPO)


if __name__ == "__main__":
    main()
