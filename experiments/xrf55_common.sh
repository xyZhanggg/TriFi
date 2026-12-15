# Shared helpers of the XRF55 experiment scripts (sourced, not run).
# Environment: CACHE (default cache/xrf55, from tools/extract_xrf55_dfs.py), RUNS (runs/xrf55), SEEDS ("0 1 2").
CACHE=${CACHE:-cache/xrf55}
RUNS=${RUNS:-runs/xrf55}
SEEDS=${SEEDS:-"0 1 2"}

# xrf55_row ROW_DIR [train_xrf55.py view/loss arguments...]
# One training per seed (skipped if it finished before); train_xrf55.py evaluates all three saved checkpoints.
xrf55_row() {
  local row=$1; shift
  for seed in $SEEDS; do
    if [ ! -f "$row/seed$seed/eval_last.json" ]; then
      python tools/train_xrf55.py --seed "$seed" --cache-dir "$CACHE" --out-dir "$row/seed$seed" "$@"
    fi
  done
}
