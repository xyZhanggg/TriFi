"""Aggregate evaluated XRF55 runs into the table cells of the paper.

    python tools/summarize_xrf55.py --rows runs/xrf55/image-pairs runs/xrf55/single-image

Every --rows directory is one table row; all runs below it (directories with config.json and
eval_<checkpoint>.json written by tools/train_xrf55.py, normally one per seed) are used. Cells, in %:

* S2, S3, S4: accuracy over all 20 repetitions of Scene 2, 3 and 4;
* Avg: mean of S2, S3 and S4 (computed per seed, then averaged);
* S1: In-Scene accuracy (Scene 1 repetitions 15-20), not printed in the tables;
* every cell is the mean +- sample standard deviation (ddof = 1) over the seeds (the paper: seeds 0, 1, 2).
"""
import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trifi.training import CHECKPOINTS  # noqa: E402
from trifi.xrf55 import CROSS_SCENE  # noqa: E402

COLUMNS = ("S2", "S3", "S4", "Avg", "S1")


def mean_std(values):
    values = np.asarray(values, dtype=np.float64)
    std = float(values.std(ddof=1)) if len(values) > 1 else float("nan")
    return float(values.mean()), std


def summarize_row(root, checkpoint):
    """{column: {"mean", "std", "per_seed"}} of one row directory."""
    per_seed = {}
    for cfg_path in sorted(glob.glob(os.path.join(root, "**", "config.json"), recursive=True)):
        run = os.path.dirname(cfg_path)
        eval_path = os.path.join(run, f"eval_{checkpoint}.json")
        if not os.path.exists(eval_path):
            print(f"[summary] not evaluated, skipped: {run}", file=sys.stderr)
            continue
        with open(eval_path) as f:
            ev = json.load(f)
        acc = {f"S{name[-1]}": 100.0 * ev["targets"][name]["acc"] for name in ("scene1",) + CROSS_SCENE}
        acc["Avg"] = float(np.mean([acc[f"S{name[-1]}"] for name in CROSS_SCENE]))
        per_seed[ev["seed"]] = acc
    cells = {}
    for column in COLUMNS:
        values = [per_seed[s][column] for s in sorted(per_seed)]
        if values:
            m, s = mean_std(values)
            cells[column] = {"mean": m, "std": s, "per_seed": dict(zip(sorted(per_seed), values))}
    return cells


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows", nargs="+", required=True, help="one directory per table row")
    parser.add_argument("--checkpoint", default="minvalloss", choices=CHECKPOINTS,
                        help="which saved checkpoint to summarise (default: minvalloss, lowest source-validation loss)")
    parser.add_argument("--out", default=None, help="optional JSON output file")
    args = parser.parse_args()

    summary = {}
    print(f"checkpoint: {args.checkpoint}")
    print(f"{'row':32s}" + "".join(f"{c:>14s}" for c in COLUMNS) + f"{'seeds':>7s}")
    for root in args.rows:
        cells = summarize_row(root, args.checkpoint)
        summary[root] = cells
        line = f"{os.path.basename(os.path.normpath(root)):32s}"
        for c in COLUMNS:
            line += f"{cells[c]['mean']:8.1f}±{cells[c]['std']:<5.1f}" if c in cells else f"{'-':>14s}"
        line += f"{len(cells['Avg']['per_seed']) if 'Avg' in cells else 0:7d}"
        print(line)
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"checkpoint": args.checkpoint, "rows": summary}, f, indent=1)


if __name__ == "__main__":
    main()
