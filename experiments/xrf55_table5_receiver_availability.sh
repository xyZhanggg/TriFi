#!/bin/bash
# Table V (XRF55): TriFi with two available receivers (1 = lb and 2 = lf; the 15 image pairs of their six
# DFS images) and with all three (the final model, Table III); seeds 0-2. Run from the repository root.
set -e
source "$(dirname "$0")/xrf55_common.sh"
T=$RUNS/table5
xrf55_row "$T/rx12-image-pairs" --receivers 1,2
xrf55_row "$RUNS/table3/image-pairs"                                         # receivers 1,2,3: final model
python tools/summarize_xrf55.py --rows "$T/rx12-image-pairs" "$RUNS/table3/image-pairs"
