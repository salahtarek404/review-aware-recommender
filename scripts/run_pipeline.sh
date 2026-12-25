#!/usr/bin/env bash
# Run the whole pipeline. Each step can also be run on its own.
# Quick trial on 10% of the data:  SAMPLE_FRACTION=0.1 QUICK=1 bash scripts/run_pipeline.sh
set -euo pipefail
cd "$(dirname "$0")/.."
python -m src.p01_ingest
python -m src.p02_preprocess
python -m src.p03_sentiment
python -m src.p04_recommender
python -m src.p05_hybrid
python -m src.p07_scaling
python -m src.p06_figures
echo "Done. Metrics: output/metrics   Figures: output/figures   Tables: output/tables"
