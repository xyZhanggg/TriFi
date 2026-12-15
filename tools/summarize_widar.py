"""Aggregate evaluated Widar 3.0 runs into the table cells of the paper.

    python tools/summarize_widar.py --rows runs/widar3/table3/image-pairs runs/widar3/table3/single-image

Every --rows directory is one table row; all runs below it (directories with config.json and
eval_<checkpoint>.json written by tools/eval_widar.py) are used. Aggregation, in accuracy %:

* a unit is one (target set, fold): CL / CO have 5 units (folds), CR has 2 (Room 2, Room 3),
  CLR / COR have 10 (5 folds x Rooms 2 and 3), LOSO has 9 (users);
* the accuracy of a unit is the mean over the seeds;
* a cell is the mean +- sample standard deviation (ddof = 1) over the units; In-Domain has a single unit,
  so its spread is the standard deviation over the seeds;
* Avg is the mean of the five cross-scenario cells (CL, CO, CR, CLR, COR); with --avg-with-in-domain
  (Table II) the In-Domain cell is included as well.
LOSO additionally reports every user and the mean +- std without the last user (U17).
"""
import argparse
import glob
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trifi.training import CHECKPOINTS  # noqa: E402
from trifi.widar import ROOM1_USERS  # noqa: E402

COLUMNS = ("in-domain", "cl", "co", "cr", "clr", "cor")
CROSS = ("cl", "co", "cr", "clr", "cor")


def column_and_unit(setting, fold, target):
    """Table column and unit of one evaluated target set."""
    if target in ("in-domain", "cl", "co", "loso"):
        return target, fold
    if target.startswith(("clr-", "cor-")):
        return target[:3], (fold, target[-1])
    if target.startswith("cr-"):
        return "cr", target[-1]
    raise ValueError(f"unknown target {target!r}")


def mean_std(values):
    values = np.asarray(values, dtype=np.float64)
    std = float(values.std(ddof=1)) if len(values) > 1 else float("nan")
    return float(values.mean()), std


def summarize_row(root, checkpoint):
    """{column: (mean, std, number of units, seeds per unit)} plus LOSO details."""
    acc = defaultdict(lambda: defaultdict(dict))       # column -> unit -> seed -> acc
    for cfg_path in sorted(glob.glob(os.path.join(root, "**", "config.json"), recursive=True)):
        run = os.path.dirname(cfg_path)
        eval_path = os.path.join(run, f"eval_{checkpoint}.json")
        if not os.path.exists(eval_path):
            print(f"[summary] not evaluated, skipped: {run}", file=sys.stderr)
            continue
        with open(eval_path) as f:
            ev = json.load(f)
        for target, res in ev["targets"].items():
            column, unit = column_and_unit(ev["setting"], ev["fold"], target)
            acc[column][unit][ev["seed"]] = 100.0 * res["acc"]

    cells = {}
    for column, units in acc.items():
        unit_means = {u: float(np.mean(list(s.values()))) for u, s in units.items()}
        seeds = sorted({len(s) for s in units.values()})
        if column == "in-domain":
            (only,) = units.values()
            m, s = mean_std(list(only.values()))
        else:
            m, s = mean_std(list(unit_means.values()))
        cells[column] = {"mean": m, "std": s, "units": len(units), "seeds_per_unit": seeds}
        if column == "loso":
            per_user = {f"U{ROOM1_USERS[k - 1]}": unit_means[k] for k in sorted(unit_means)}
            cells[column]["per_user"] = per_user
            last = f"U{ROOM1_USERS[-1]}"
            if last in per_user and len(per_user) > 2:
                m2, s2 = mean_std([v for u, v in per_user.items() if u != last])
                cells[column][f"without_{last}"] = {"mean": m2, "std": s2}
    return cells


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows", nargs="+", required=True, help="one directory per table row")
    parser.add_argument("--checkpoint", default="minvalloss", choices=CHECKPOINTS,
                        help="which saved checkpoint to summarise (default: minvalloss, lowest source-validation loss)")
    parser.add_argument("--avg-with-in-domain", action="store_true",
                        help="include the In-Domain cell in Avg (Table II)")
    parser.add_argument("--out", default=None, help="optional JSON output file")
    args = parser.parse_args()

    summary = {}
    header = f"{'row':32s}" + "".join(f"{c.upper():>14s}" for c in COLUMNS) + f"{'Avg':>8s}"
    print(f"checkpoint: {args.checkpoint}")
    print(header)
    for root in args.rows:
        cells = summarize_row(root, args.checkpoint)
        avg_cols = (("in-domain",) if args.avg_with_in_domain else ()) + CROSS
        if all(c in cells for c in avg_cols):
            cells["avg"] = float(np.mean([cells[c]["mean"] for c in avg_cols]))
        summary[root] = cells
        line = f"{os.path.basename(os.path.normpath(root)):32s}"
        for c in COLUMNS:
            line += f"{cells[c]['mean']:8.1f}±{cells[c]['std']:<5.1f}" if c in cells else f"{'-':>14s}"
        line += f"{cells['avg']:8.2f}" if "avg" in cells else f"{'-':>8s}"
        print(line)
        if "loso" in cells:
            lo = cells["loso"]
            users = " ".join(f"{u} {v:.1f}" for u, v in lo["per_user"].items())
            extra = "".join(f" | {k.replace('_', ' ')}: {v['mean']:.2f}±{v['std']:.2f}"
                            for k, v in lo.items() if k.startswith("without_"))
            print(f"  LOSO {users} | mean {lo['mean']:.2f}±{lo['std']:.2f}{extra}")
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"checkpoint": args.checkpoint, "rows": summary}, f, indent=1)


if __name__ == "__main__":
    main()
