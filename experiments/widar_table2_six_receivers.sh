#!/bin/bash
# Table II, TriFi row: Widar 3.0 with all six receivers, the 36-pair view list over the 18 DFS images,
# In-Domain and the five cross-scenario settings, seeds 3407-3409. Run from the repository root.
set -e
source "$(dirname "$0")/widar_common.sh"
ROW=$RUNS/table2/trifi
ARGS="--receivers 1,2,3,4,5,6 --view-list pairs36-six-receivers"
for seed in $SEEDS; do
  train_and_eval "$ROW" in-domain - "$seed" $ARGS
done
cross_scenario_row "$ROW" $ARGS
python tools/summarize_widar.py --avg-with-in-domain --rows "$ROW"
