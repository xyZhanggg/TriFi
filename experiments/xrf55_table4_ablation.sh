#!/bin/bash
# Table IV (XRF55): ablations of TriFi on the three receivers, seeds 0-2. Run from the repository root.
# The full-model and single-image rows are the Table III rows; their runs are reused if that script ran first
# with the same RUNS directory.
set -e
source "$(dirname "$0")/xrf55_common.sh"
T=$RUNS/table4
# view construction
xrf55_row "$RUNS/table3/image-pairs"                                         # TriFi (full model, 36 pairs)
xrf55_row "$RUNS/table3/single-image"  --views single-image                  # 9 single images
xrf55_row "$T/duplicated-single-image" --views duplicated-single-image       # 36 views, each image 4x
xrf55_row "$T/pairs9"                  --view-list pairs9
xrf55_row "$T/pairs18"                 --view-list pairs18
xrf55_row "$T/pairs27"                 --view-list pairs27
# training objective
xrf55_row "$T/without-L_is"            --lambda-is 0
xrf55_row "$T/without-L_ca"            --lambda-ca 0
xrf55_row "$T/L_CE-only"               --lambda-is 0 --lambda-ca 0
# fusion of the nine DFS images into one view (L_is is zero with a single view)
xrf55_row "$T/fused"                   --views fused --lambda-is 0
# CSI ratios: pairs over the images of ratio 1 only (3 pairs), and of ratios 1 and 2 (15 pairs)
xrf55_row "$T/ratio1"                  --csi-ratios 1
xrf55_row "$T/ratios12"                --csi-ratios 1,2
python tools/summarize_xrf55.py --rows "$RUNS/table3/image-pairs" "$RUNS/table3/single-image" \
  "$T/duplicated-single-image" "$T/pairs9" "$T/pairs18" "$T/pairs27" "$T/without-L_is" "$T/without-L_ca" \
  "$T/L_CE-only" "$T/fused" "$T/ratio1" "$T/ratios12"
