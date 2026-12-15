"""Train and evaluate TriFi on XRF55 (WiFi) for one seed (XRF55 rows of Tables III, IV, V and VII).

Example (final model: three receivers, 36 image pairs):

    python tools/train_xrf55.py --seed 0 --cache-dir cache/xrf55 --out-dir runs/xrf55/image-pairs/seed0

Protocol (trifi/xrf55.py): train on Scene 1 repetitions 1-12, select on Scene 1 repetitions 13-14,
test on Scene 1 repetitions 15-20 (In-Scene) and on all repetitions of Scenes 2-4. The DFS images come
from tools/extract_xrf55_dfs.py. The training settings that differ from Widar 3.0 (batch of 8 classes x
4 recordings, training-time view dropout with p = 0.15, ...) are listed in trifi/training.py (XRF55).

The output directory receives config.json, history.json and three checkpoints with their
<checkpoint>_meta.json: minvalloss_model.pth (lowest source-validation cross-entropy; the checkpoint
selection of the paper), bestval_model.pth (highest source-validation accuracy) and last_model.pth (last
epoch). After training, every checkpoint is evaluated on the test sets (eval_<checkpoint>.json, accuracy
and predictions per set); tools/summarize_xrf55.py turns these into table cells.
"""
import argparse
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trifi import training as TR                                    # noqa: E402
from trifi.model import TriFiNet                                    # noqa: E402
from trifi.xrf55 import (NUM_CLASSES, NUM_FREQ_BINS, RECEIVERS, TEST_SETS, XRF55_DFS, XRF55DFS,  # noqa: E402
                         protocol_sets)

PROFILE = TR.XRF55


def build_model(views, device: torch.device) -> TriFiNet:
    """The TriFi model of an XRF55 run."""
    return TriFiNet(views, NUM_CLASSES, num_freq_bins=NUM_FREQ_BINS, num_time_frames=XRF55_DFS.out_len,
                    classifier_dropout=TR.CLASSIFIER_DROPOUT, view_dropout=PROFILE.view_dropout).to(device)


def evaluate_checkpoints(model, sets, args, num_workers: int, device: torch.device) -> None:
    """Write eval_<checkpoint>.json for every saved checkpoint: accuracy and predictions per test set."""
    loaders = {name: torch.utils.data.DataLoader(XRF55DFS(sets[name], args.receivers), batch_size=PROFILE.test_batch,
                                                 shuffle=False, **dict(TR.loader_kwargs(num_workers),
                                                                       persistent_workers=False))
               for name in TEST_SETS}
    for ckpt in TR.CHECKPOINTS:
        model.load_state_dict(torch.load(TR.checkpoint_path(args.out_dir, ckpt), map_location=device,
                                         weights_only=True))
        results = {}
        for name, loader in loaders.items():
            logits, labels = TR.predict(model, loader, device)
            files = [os.path.basename(s.path) for s in loader.dataset.samples]
            results[name] = TR.target_result(logits, labels, files, NUM_CLASSES)
        epoch = TR.read_checkpoint_meta(args.out_dir, ckpt)["epoch"]
        TR.save_json(os.path.join(args.out_dir, f"eval_{ckpt}.json"),
                     {"checkpoint": ckpt, "epoch": epoch, "seed": args.seed, "targets": results})
        print(f"[eval] {ckpt:10s} epoch {epoch:3d} | " + " ".join(
            f"{k} {100 * v['acc']:.2f}" for k, v in results.items()), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=0, help="run seed (the paper uses 0, 1, 2)")
    TR.add_model_arguments(parser, len(RECEIVERS), "1,2,3", "1 = lb, 2 = lf, 3 = rb")
    parser.add_argument("--cache-dir", default="cache/xrf55", help="DFS images of tools/extract_xrf55_dfs.py")
    parser.add_argument("--out-dir", required=True, help="output directory of this run")
    parser.add_argument("--num-workers", type=int, default=6, help="data-loader workers")
    args = parser.parse_args()

    views = TR.resolve_views(args)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    TR.seed_everything(args.seed, PROFILE.deterministic_cudnn)
    os.makedirs(args.out_dir, exist_ok=True)

    sets = protocol_sets(args.cache_dir)
    train_ds = XRF55DFS(sets["train"], args.receivers)
    val_ds = XRF55DFS(sets["val"], args.receivers)
    print(f"[data] train {len(train_ds)} val {len(val_ds)} | " + " ".join(
        f"{k} {len(sets[k])}" for k in TEST_SETS) + f" | receivers {args.receivers} | {len(views)} views", flush=True)

    loader_kw = TR.loader_kwargs(args.num_workers)
    sampler = TR.PKBatchSampler(train_ds.labels, PROFILE.pk_classes, PROFILE.pk_per_class, args.seed)
    train_loader = torch.utils.data.DataLoader(train_ds, batch_sampler=sampler, **loader_kw)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=PROFILE.val_batch, shuffle=False, **loader_kw)

    model = build_model(views, device)
    TR.save_json(os.path.join(args.out_dir, "config.json"), TR.run_config(PROFILE, args, model, len(train_ds),
                                                                          len(val_ds)))
    TR.fit(model, train_loader, sampler, val_loader, PROFILE, args, device, args.out_dir)
    evaluate_checkpoints(model, sets, args, args.num_workers, device)


if __name__ == "__main__":
    main()
