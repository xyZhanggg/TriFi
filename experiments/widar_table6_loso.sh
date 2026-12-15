#!/bin/bash
# Table VI, TriFi row: leave-one-subject-out (Cross-User) in Room 1, nine folds (fold k holds out
# user 5, 10, 11, 12, 13, 14, 15, 16, 17 for k = 1..9), all six receivers with the 36-pair view list,
# seed 3407. Run from the repository root.
set -e
source "$(dirname "$0")/widar_common.sh"
ROW=$RUNS/table6/trifi
for fold in 1 2 3 4 5 6 7 8 9; do
  train_and_eval "$ROW" loso "$fold" 3407 --receivers 1,2,3,4,5,6 --view-list pairs36-six-receivers
done
python tools/summarize_widar.py --rows "$ROW"
