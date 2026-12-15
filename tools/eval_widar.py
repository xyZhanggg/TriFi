"""Evaluate a TriFi run on Widar 3.0 on every target set of its setting.

    python tools/eval_widar.py --run-dir runs/widar3/cl_f1/seed3407

Target sets per training setting:

    in-domain   in-domain                      the 20 % Room 1 test split
    cl, fold k  cl, clr-room2, clr-room3       location k of Room 1 (CL) and of Rooms 2 and 3 (CLR):
                                               the CLR results are the CL fold-k model on the other rooms
    co, fold k  co, cor-room2, cor-room3       the same for orientation k (CO / COR)
    cr          cr-room2, cr-room3             the Room 1 model on Room 2 and on Room 3 (CR has two units)
    loso, fold k  loso                         the held-out user

Writes <run-dir>/eval_<checkpoint>.json with accuracy, confusion matrix and predictions per target set.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.train_widar import PROFILE, build_model                 # noqa: E402
from trifi import training as TR                                    # noqa: E402
from trifi.views import parse_view_list                             # noqa: E402
from trifi.widar import GESTURES, NUM_CLASSES, DFSCache, make_dataset, protocol_split  # noqa: E402


def load_model(run_dir: str, checkpoint: str, device: torch.device):
    """The model of a training run (views from its config.json) with the weights of one checkpoint."""
    with open(os.path.join(run_dir, "config.json")) as f:
        cfg = json.load(f)
    model = build_model(parse_view_list(cfg["views"]), torch.device("cpu"))
    model.load_state_dict(torch.load(TR.checkpoint_path(run_dir, checkpoint), map_location="cpu", weights_only=True))
    return model.to(device), cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True, help="output directory of tools/train_widar.py")
    parser.add_argument("--checkpoint", choices=TR.CHECKPOINTS, default="minvalloss",
                        help="which saved checkpoint to evaluate: minvalloss (lowest source-validation loss, "
                             "default), bestval (highest source-validation accuracy) or last (last epoch)")
    parser.add_argument("--data-root", default="data/widar3/packet",
                        help="Widar 3.0 per-recording CSI files (tools/convert_widar_raw.py)")
    parser.add_argument("--cache-dir", default="cache/widar3", help="DFS image cache (one file per room)")
    parser.add_argument("--num-workers", type=int, default=4, help="data-loader workers")
    parser.add_argument("--preprocess-workers", type=int, default=16, help="processes that build the DFS cache")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_model(args.run_dir, args.checkpoint, device)
    split = protocol_split(args.data_root, cfg["setting"], cfg["fold"])
    cache = DFSCache(args.data_root, args.cache_dir, args.preprocess_workers)

    results = {}
    for name, recordings in split.tests.items():
        loader = torch.utils.data.DataLoader(make_dataset(cache, recordings, cfg["receivers"]),
                                             batch_size=PROFILE.test_batch, shuffle=False,
                                             num_workers=args.num_workers)
        logits, labels = TR.predict(model, loader, device)
        results[name] = TR.target_result(logits, labels, [r.path for r in recordings], NUM_CLASSES)
        print(f"[eval] {name:10s} n={len(labels):5d} acc={100 * results[name]['acc']:.2f}", flush=True)

    out = os.path.join(args.run_dir, f"eval_{args.checkpoint}.json")
    TR.save_json(out, {"checkpoint": args.checkpoint, "epoch": TR.read_checkpoint_meta(args.run_dir, args.checkpoint)["epoch"],
                       "seed": cfg["seed"], "setting": cfg["setting"], "fold": cfg["fold"],
                       "class_names": list(GESTURES), "targets": results})
    print(f"[eval] wrote {out}")


if __name__ == "__main__":
    main()
