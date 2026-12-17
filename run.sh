#!/usr/bin/env bash
# One stage per step; each can be re-run: bash run.sh data|baseline|train|eval|export|worklet|publish
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
CK=${CK:-runs/main/best.pt}
case "${1:-}" in
  data)     python fetch_sources.py && python build_data.py ;;
  baseline) python scripts/calib_baseline.py && python eval.py input && python eval.py baseline ;;  # tuned on dev only
  train)    python train.py --steps 40000 --out runs/main "${@:2}" ;;  # --resume continues; DEVICE=cpu if the GPU is busy
  eval)     python eval.py "$CK" && python abx.py "$CK" ;;
  export)   python export.py "$CK" ;;
  worklet)  node worklet/test/parity.mjs && node worklet/test/bench.mjs && node worklet/test/cpu.mjs ;;
  publish)  python attribution.py && python publish.py ;;
  *) echo "usage: bash run.sh data|baseline|train|eval|export|worklet|publish"; exit 1 ;;
esac
