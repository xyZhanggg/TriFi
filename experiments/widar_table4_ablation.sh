#!/bin/bash
# Table IV (Widar 3.0): ablations of TriFi on receivers {2,3,6}, seeds 3407-3409.
# Run from the repository root. The full-model and single-image rows are the Table III rows; their runs
# are reused if that script ran first with the same RUNS directory.
set -e
source "$(dirname "$0")/widar_common.sh"
T=$RUNS/table4
R="--receivers 2,3,6"
# view construction
cross_scenario_row "$RUNS/table3/image-pairs" $R                                  # TriFi (full model, 36 pairs)
cross_scenario_row "$RUNS/table3/single-image" $R --views single-image          # 9 single images
cross_scenario_row "$T/duplicated-single-image" $R --views duplicated-single-image  # 36 views, each image 4x
cross_scenario_row "$T/pairs9"                  $R --view-list pairs9
cross_scenario_row "$T/pairs18"                 $R --view-list pairs18
cross_scenario_row "$T/pairs27"                 $R --view-list pairs27
# training objective
cross_scenario_row "$T/without-L_is"            $R --lambda-is 0
cross_scenario_row "$T/without-L_ca"            $R --lambda-ca 0
cross_scenario_row "$T/L_CE-only"               $R --lambda-is 0 --lambda-ca 0
# fusion of the nine DFS images into one view (L_is is zero with a single view)
cross_scenario_row "$T/fused"                   $R --views fused --lambda-is 0
# CSI ratios: pairs over the images of ratio 1 only, and of ratios 1 and 2
cross_scenario_row "$T/ratio1"                  $R --csi-ratios 1
cross_scenario_row "$T/ratios12"                $R --csi-ratios 1,2
python tools/summarize_widar.py --rows "$RUNS/table3/image-pairs" "$RUNS/table3/single-image" \
  "$T/duplicated-single-image" "$T/pairs9" "$T/pairs18" "$T/pairs27" "$T/without-L_is" "$T/without-L_ca" \
  "$T/L_CE-only" "$T/fused" "$T/ratio1" "$T/ratios12"
