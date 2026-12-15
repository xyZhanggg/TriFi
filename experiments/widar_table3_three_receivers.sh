#!/bin/bash
# Table III, TriFi rows: three receivers {2,3,6}, view types per-receiver (V=3), single-image (V=9)
# and image-pair (V=36, the final model); seeds 3407-3409. Run from the repository root.
set -e
source "$(dirname "$0")/widar_common.sh"
T=$RUNS/table3
cross_scenario_row "$T/per-receiver" --receivers 2,3,6 --views per-receiver
cross_scenario_row "$T/single-image" --receivers 2,3,6 --views single-image
cross_scenario_row "$T/image-pairs"  --receivers 2,3,6 --views image-pairs
python tools/summarize_widar.py --rows "$T/per-receiver" "$T/single-image" "$T/image-pairs"
