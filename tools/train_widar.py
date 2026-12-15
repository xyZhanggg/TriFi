"""Train TriFi on Widar 3.0 for one setting, fold and seed (Widar 3.0 rows of Tables II-VI).

Example (final model, three receivers, Cross-Location fold 1):

    python tools/train_widar.py --setting cl --fold 1 --seed 3407 --receivers 2,3,6 --out-dir runs/widar3/cl_f1/seed3407

The output directory receives config.json, history.json and three checkpoints with their
<checkpoint>_meta.json: minvalloss_model.pth (lowest source-validation cross-entropy; the checkpoint
selection of the paper), bestval_model.pth (highest source-validation accuracy) and last_model.pth (last
epoch). Evaluate them with tools/eval_widar.py. The training settings that differ from XRF55 are listed
in trifi/training.py (WIDAR3).
"""
import argparse
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trifi import training as TR                                    # noqa: E402
from trifi.model import TriFiNet                                    # noqa: E402
from trifi.widar import (NUM_CLASSES, NUM_FREQ_BINS, NUM_RECEIVERS, SETTINGS, WIDAR_DFS, DFSCache,  # noqa: E402
                         make_dataset, protocol_split)

PROFILE = TR.WIDAR3


def build_model(views, device: torch.device) -> TriFiNet:
    """The TriFi model of a Widar 3.0 run."""
    return TriFiNet(views, NUM_CLASSES, num_freq_bins=NUM_FREQ_BINS, num_time_frames=WIDAR_DFS.out_len,
                    classifier_dropout=TR.CLASSIFIER_DROPOUT, view_dropout=PROFILE.view_dropout).to(device)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--setting", choices=SETTINGS, required=True,
                        help="in-domain, cl (Cross-Location), co (Cross-Orientation), cr (Cross-Room), "
                             "loso (leave-one-subject-out, Cross-User). CLR / COR need no training of their "
                             "own: tools/eval_widar.py evaluates the cl / co fold-k model on location / "
                             "orientation k of Rooms 2 and 3. The cr model is evaluated on Room 2 and on "
                             "Room 3")
    parser.add_argument("--fold", type=int, default=None, help="fold of cl / co (1-5) and loso (1-9)")
    parser.add_argument("--seed", type=int, default=3407, help="run seed (the paper uses 3407, 3408, 3409)")
    TR.add_model_arguments(parser, NUM_RECEIVERS, "2,3,6", "1-6; all six: 1,2,3,4,5,6")
    parser.add_argument("--data-root", default="data/widar3/packet",
                        help="Widar 3.0 per-recording CSI files (tools/convert_widar_raw.py)")
    parser.add_argument("--cache-dir", default="cache/widar3", help="DFS image cache (one file per room)")
    parser.add_argument("--out-dir", required=True, help="output directory of this run")
    parser.add_argument("--num-workers", type=int, default=4, help="data-loader workers")
    parser.add_argument("--preprocess-workers", type=int, default=16, help="processes that build the DFS cache")
    args = parser.parse_args()

    views = TR.resolve_views(args)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    TR.seed_everything(args.seed, PROFILE.deterministic_cudnn)
    os.makedirs(args.out_dir, exist_ok=True)

    split = protocol_split(args.data_root, args.setting, args.fold)
    cache = DFSCache(args.data_root, args.cache_dir, args.preprocess_workers)
    train_ds = make_dataset(cache, split.train, args.receivers)
    val_ds = make_dataset(cache, split.val, args.receivers)
    print(f"[data] {args.setting} fold {args.fold}: train {len(train_ds)} val {len(val_ds)} | "
          f"receivers {args.receivers} | {len(views)} views", flush=True)

    loader_kw = TR.loader_kwargs(args.num_workers)
    sampler = TR.PKBatchSampler(train_ds.tensors[1].numpy(), PROFILE.pk_classes, PROFILE.pk_per_class, args.seed)
    train_loader = torch.utils.data.DataLoader(train_ds, batch_sampler=sampler, **loader_kw)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=PROFILE.val_batch, shuffle=False, **loader_kw)

    model = build_model(views, device)
    config = TR.run_config(PROFILE, args, model, len(train_ds), len(val_ds))
    config.update(setting=args.setting, fold=args.fold)
    TR.save_json(os.path.join(args.out_dir, "config.json"), config)
    TR.fit(model, train_loader, sampler, val_loader, PROFILE, args, device, args.out_dir)


if __name__ == "__main__":
    main()
