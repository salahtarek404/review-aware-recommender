#!/usr/bin/env bash
# Download one category of Amazon Reviews 2023 (McAuley Lab, UCSD).
# Usage: bash scripts/download_data.sh [Category]     e.g. Video_Games, Electronics
set -euo pipefail
CATEGORY="${1:-${CATEGORY:-Video_Games}}"
RAW_DIR="${RAW_DIR:-data/raw}"
BASE="https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw"
mkdir -p "$RAW_DIR"
for url in "$BASE/review_categories/${CATEGORY}.jsonl.gz" "$BASE/meta_categories/meta_${CATEGORY}.jsonl.gz"; do
  out="$RAW_DIR/$(basename "$url")"
  if [ -s "$out" ]; then echo "already have $out"; continue; fi
  echo "downloading $url"
  curl -L --fail --retry 5 -C - -o "$out.part" "$url" && mv "$out.part" "$out"
done
ls -lh "$RAW_DIR"
