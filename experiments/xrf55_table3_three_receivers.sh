#!/bin/bash
# Table III, TriFi rows on XRF55: three receivers, view types per-receiver (V=3), single-image (V=9) and
# image-pair (V=36, the final model); seeds 0-2. Run from the repository root after tools/extract_xrf55_dfs.py.
set -e
source "$(dirname "$0")/xrf55_common.sh"
T=$RUNS/table3
xrf55_row "$T/per-receiver" --views per-receiver
xrf55_row "$T/single-image" --views single-image
xrf55_row "$T/image-pairs"  --views image-pairs
python tools/summarize_xrf55.py --rows "$T/per-receiver" "$T/single-image" "$T/image-pairs"
