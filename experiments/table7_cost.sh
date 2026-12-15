#!/bin/bash
# Table VII: parameters, GMACs, GPU latency and peak GPU memory of the TriFi view types on XRF55
# (three receivers, batch size 1, FP32). Run from the repository root on an otherwise idle GPU.
# The XRF55 accuracy column of Table VII reuses rows of Tables III and IV.
set -e
RUNS=${RUNS:-runs/xrf55}
mkdir -p "$RUNS"
python tools/measure_cost.py --out "$RUNS/table7_cost.json"
