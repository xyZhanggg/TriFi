#!/bin/bash
# Table V (Widar 3.0): TriFi with different sets of available receivers, seeds 3407-3409.
# Image-pair views over all DFS images of the available receivers (15 pairs for two receivers,
# 36 for three); all six receivers use the 36-pair list of Table II. Run from the repository root.
set -e
source "$(dirname "$0")/widar_common.sh"
T=$RUNS/table5
for rx in 3,6 2,5 1,4 3,5,6; do
  cross_scenario_row "$T/rx${rx//,/}-image-pairs" --receivers $rx
done
cross_scenario_row "$RUNS/table3/image-pairs" --receivers 2,3,6         # {2,3,6}: final model
cross_scenario_row "$RUNS/table2/trifi" --receivers 1,2,3,4,5,6 --view-list pairs36-six-receivers
python tools/summarize_widar.py --rows "$T/rx36-image-pairs" "$T/rx25-image-pairs" "$T/rx14-image-pairs" \
  "$RUNS/table3/image-pairs" "$T/rx356-image-pairs" "$RUNS/table2/trifi"
