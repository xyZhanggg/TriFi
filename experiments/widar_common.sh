# Shared helpers of the Widar 3.0 experiment scripts (sourced, not run).
# Environment: DATA (default data/widar3/packet, from tools/convert_widar_raw.py), CACHE (cache/widar3),
# RUNS (runs/widar3), SEEDS ("3407 3408 3409").
DATA=${DATA:-data/widar3/packet}
CACHE=${CACHE:-cache/widar3}
RUNS=${RUNS:-runs/widar3}
SEEDS=${SEEDS:-"3407 3408 3409"}

# train_and_eval ROW_DIR SETTING FOLD SEED [train_widar.py view/loss arguments...]
# Trains one run (skipped if it finished before) and evaluates its minvalloss checkpoint.
train_and_eval() {
  local row=$1 setting=$2 fold=$3 seed=$4; shift 4
  local fold_arg="" tag=$setting
  if [ "$fold" != "-" ]; then fold_arg="--fold $fold"; tag=${setting}_f${fold}; fi
  local out=$row/$tag/seed$seed
  if [ ! -f "$out/last_model.pth" ]; then
    python tools/train_widar.py --setting "$setting" $fold_arg --seed "$seed" \
      --data-root "$DATA" --cache-dir "$CACHE" --out-dir "$out" "$@"
  fi
  python tools/eval_widar.py --run-dir "$out" --data-root "$DATA" --cache-dir "$CACHE"
}

# cross_scenario_row ROW_DIR [train_widar.py arguments...]
# CL and CO folds 1-5 and CR, for every seed: 11 trainings per seed. The CLR and COR cells are the
# evaluations of the CL / CO fold models on Rooms 2 and 3, and CR reports Room 2 and Room 3 with the
# same Room-1 model, so no further training is needed.
cross_scenario_row() {
  local row=$1; shift
  for seed in $SEEDS; do
    for fold in 1 2 3 4 5; do
      train_and_eval "$row" cl "$fold" "$seed" "$@"
      train_and_eval "$row" co "$fold" "$seed" "$@"
    done
    train_and_eval "$row" cr - "$seed" "$@"
  done
}
