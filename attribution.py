"""Write ATTRIBUTION.md: every recording used for training or evaluation, with creator, source and licence."""
import json
from pathlib import Path

from build_data import FREESOUND_KEEP

ROOT = Path(__file__).parent
DATA, RAW = ROOT / "data", ROOT / "raw"


def cell(v):
    return str(v or "").replace("|", "\\|").replace("\n", " ")[:120]


def main():
    out = ["# Attribution", "",
           "Every recording used to train or evaluate LvW-DeCrackle. None of them is in this repository or in the model.", ""]
    out += ["## Clean music (training, validation, synthetic test)", "", "| Split | Recording | Creator | Licence |", "|---|---|---|---|"]
    for split in ("train", "val", "test"):
        for t in json.loads((DATA / f"clean_{split}_index.json").read_text()):
            out.append(f"| {split} | [{cell(t['id'])}]({t['url']}) | {cell(t['creator'])} | {cell(t['licence'])} |")
    out += ["", "## Noise recordings (training, synthetic test)", "", "| Recording | Creator | Licence |", "|---|---|---|"]
    for r in map(json.loads, open(RAW / "noise_manifest.jsonl")):
        if r["id"].startswith("freesound/") and int(r["id"].split("/")[1]) not in FREESOUND_KEEP:
            continue
        out.append(f"| [{cell(r.get('title') or r['id'])}]({r['url']}) | {cell(r['creator'])} | {cell(r['licence'])} |")
    out += ["", "## Real digitized records and tapes (evaluation only)", "", "| Split | Recording | Kind | Date | Creator | Licence |", "|---|---|---|---|---|---|"]
    for r in map(json.loads, open(DATA / "real_index.jsonl")):
        out.append(f"| {r['split']} | [{cell(r['title'])}]({r['url']}) | {r['kind']} | {cell(r.get('date'))} | {cell(r['creator'])} | {cell(r['licence'])} |")
    (ROOT / "ATTRIBUTION.md").write_text("\n".join(out) + "\n")
    print("ATTRIBUTION.md", len(out), "lines")


if __name__ == "__main__":
    main()
