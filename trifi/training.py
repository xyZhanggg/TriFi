"""Training and evaluation utilities shared by tools/train_widar.py and tools/train_xrf55.py (paper section
"Experimental Setup", implementation details).

Both datasets use the same hyperparameters (module constants below), the same class-balanced batch
sampler, optimizer, learning-rate schedule, mixed-precision training step and checkpoint selection. The
settings in which the runs of the paper differ between the two datasets are collected in
:class:`DatasetTraining` (WIDAR3 and XRF55 below).
"""
import argparse
import json
import os
import random
from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from . import views as V
from .dfs import NUM_RATIOS
from .losses import ramp_weight, total_loss

# Hyperparameters of the paper, shared by both datasets (the ablation rows of Table IV set LAMBDA_IS or
# LAMBDA_CA to zero).
EPOCHS = 150
WARMUP_EPOCHS = 10          # linear warm-up from 1 % of the learning rate, then cosine decay
LR = 3e-4
MIN_LR = 1e-6
WEIGHT_DECAY = 0.05
LABEL_SMOOTHING = 0.15
CLASSIFIER_DROPOUT = 0.4
TAU = 0.1                   # temperature of L_ca
LAMBDA_IS = 0.5             # weight of L_is
LAMBDA_CA = 0.3             # weight of L_ca
RAMP_EPOCHS = 10            # linear ramp of the consistency weights
GRAD_CLIP = 1.0

# lowest source-validation cross-entropy (the checkpoint reported in the paper), highest
# source-validation accuracy, last epoch
CHECKPOINTS = ("minvalloss", "bestval", "last")


@dataclass(frozen=True)
class DatasetTraining:
    """Training settings in which the Widar 3.0 and XRF55 runs of the paper differ.

    pk_classes, pk_per_class: every batch holds pk_classes classes x pk_per_class recordings.
    sampler_epoch_offset: epoch e (0-based) draws its batches with seed + e + offset.
    deterministic_cudnn: cuDNN in deterministic mode (benchmark off).
    view_dropout: probability p of the training-time view dropout (trifi/model.py).
    val_batch, test_batch: batch sizes of the source validation and the test sets.
    whole_set_val_ce: the source-validation cross-entropy is computed over the logits of the whole set
        (XRF55) instead of as the size-weighted mean of the per-batch values (Widar 3.0, which also
        records the validation L_total).
    """

    name: str
    pk_classes: int
    pk_per_class: int
    sampler_epoch_offset: int
    deterministic_cudnn: bool
    view_dropout: float
    val_batch: int
    test_batch: int
    whole_set_val_ce: bool


WIDAR3 = DatasetTraining("widar3", pk_classes=6, pk_per_class=4, sampler_epoch_offset=0, deterministic_cudnn=True,
                         view_dropout=0.0, val_batch=32, test_batch=64, whole_set_val_ce=False)
XRF55 = DatasetTraining("xrf55", pk_classes=8, pk_per_class=4, sampler_epoch_offset=1, deterministic_cudnn=False,
                        view_dropout=0.15, val_batch=128, test_batch=128, whole_set_val_ce=True)


# ---------------------------------------------------------------------------------------------------
# Command line: receivers and views
# ---------------------------------------------------------------------------------------------------

def receiver_list(num_receivers: int) -> Callable[[str], List[int]]:
    """argparse type: "2,3,6" -> [2, 3, 6], 1-based receivers in 1..num_receivers."""
    def parse(spec: str) -> List[int]:
        receivers = sorted({int(r) for r in spec.split(",") if r.strip()})
        if not receivers or receivers[0] < 1 or receivers[-1] > num_receivers:
            raise argparse.ArgumentTypeError(f"receivers must be in 1..{num_receivers}, got {spec!r}")
        return receivers
    return parse


def add_model_arguments(parser: argparse.ArgumentParser, num_receivers: int, default_receivers: str,
                        receiver_help: str) -> None:
    """Add the options of the available receivers, the views and the loss weights."""
    parser.add_argument("--receivers", type=receiver_list(num_receivers),
                        default=receiver_list(num_receivers)(default_receivers),
                        help=f"available receivers, 1-based ({receiver_help}; default {default_receivers})")
    parser.add_argument("--views", choices=V.VIEW_TYPES, default="image-pairs",
                        help="view type: image-pairs (all pairs of the DFS images, at most 36; with six receivers "
                             "the fixed 36-pair list pairs36-six-receivers; default), single-image, "
                             "per-receiver (one view per receiver with its three images), "
                             "duplicated-single-image (each single image four times), "
                             "fused (one view with all images)")
    parser.add_argument("--csi-ratios", default="1,2,3",
                        help="CSI ratios (1-based) whose images form the image pairs, e.g. 1 or 1,2 "
                             "(ratios 1 and 2: non-reference / reference antenna; 3: between the two "
                             "non-reference antennas)")
    parser.add_argument("--view-list", default=None,
                        help="explicit view list instead of --views: a name (" + ", ".join(V.NAMED_VIEW_LISTS)
                             + ") or image indices 'a-b,c-d,...' with image index = 3 * (position of the "
                               "receiver among the sorted --receivers) + (CSI ratio - 1)")
    parser.add_argument("--lambda-is", type=float, default=LAMBDA_IS, help="weight of L_is (0 = without L_is)")
    parser.add_argument("--lambda-ca", type=float, default=LAMBDA_CA, help="weight of L_ca (0 = without L_ca)")


def resolve_views(args: argparse.Namespace) -> List[V.View]:
    """The view list given by --receivers, --views, --csi-ratios and --view-list."""
    num_images = NUM_RATIOS * len(args.receivers)
    if args.view_list:
        if args.views != "image-pairs" or args.csi_ratios != "1,2,3":
            raise ValueError("--view-list cannot be combined with --views or --csi-ratios")
        return V.resolve_view_list(args.view_list, num_images)
    ratios = sorted({int(a) - 1 for a in args.csi_ratios.split(",") if a.strip()})
    if not ratios or ratios[0] < 0 or ratios[-1] >= NUM_RATIOS:
        raise ValueError(f"--csi-ratios must be in 1..{NUM_RATIOS}, got {args.csi_ratios!r}")
    return V.build_views(args.views, len(args.receivers), ratios)


# ---------------------------------------------------------------------------------------------------
# Data loading, seeding, optimization
# ---------------------------------------------------------------------------------------------------

class PKBatchSampler(torch.utils.data.Sampler):
    """Class-balanced batches: P classes x K recordings, drawn anew every epoch.

    Epoch e uses numpy's default_rng(seed + e) (set with set_epoch); there are len(labels) // (P * K)
    batches per epoch. Classes with fewer than K recordings are sampled with replacement.
    """

    def __init__(self, labels: Sequence[int], p_classes: int, k_per_class: int, seed: int):
        labels = np.asarray(labels, dtype=np.int64)
        self.by_class = {c: np.flatnonzero(labels == c) for c in np.unique(labels)}
        self.classes = sorted(self.by_class)
        self.p, self.k, self.seed, self.epoch = min(p_classes, len(self.classes)), k_per_class, seed, 0
        self.num_batches = max(1, len(labels) // (self.p * self.k))

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self):
        return self.num_batches

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        for _ in range(self.num_batches):
            batch = []
            for c in rng.choice(self.classes, size=self.p, replace=False):
                pool = self.by_class[c]
                batch.extend(rng.choice(pool, size=self.k, replace=len(pool) < self.k).tolist())
            rng.shuffle(batch)
            yield [int(i) for i in batch]


def loader_kwargs(num_workers: int) -> dict:
    """DataLoader options of the training and validation loaders."""
    kw = dict(num_workers=num_workers, pin_memory=True, persistent_workers=num_workers > 0)
    if num_workers > 0:
        kw["prefetch_factor"] = 4
    return kw


def seed_everything(seed: int, deterministic_cudnn: bool) -> None:
    """Seed Python, numpy and torch (CPU and CUDA); optionally put cuDNN in deterministic mode."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic_cudnn:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def make_optimization(model: nn.Module, device: torch.device):
    """AdamW, the warm-up + cosine learning-rate schedule (stepped once per epoch), the AMP gradient scaler
    and the label-smoothed cross-entropy. Returns (optimizer, scheduler, scaler, ce)."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = SequentialLR(optimizer, milestones=[WARMUP_EPOCHS], schedulers=[
        LinearLR(optimizer, start_factor=0.01, end_factor=1.0, total_iters=WARMUP_EPOCHS),
        CosineAnnealingLR(optimizer, T_max=EPOCHS - WARMUP_EPOCHS, eta_min=MIN_LR)])
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    ce = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    return optimizer, scheduler, scaler, ce


# ---------------------------------------------------------------------------------------------------
# Training epoch, validation, prediction
# ---------------------------------------------------------------------------------------------------

def train_one_epoch(model, loader, optimizer, scaler, ce, lambda_is: float, lambda_ca: float, epoch: int,
                    device: torch.device) -> Dict[str, float]:
    """One epoch of mixed-precision training on L_total with gradient-norm clipping.

    Returns the size-weighted means of L_total ("loss"), L_CE, L_is, L_ca and the training accuracy.
    """
    model.train()
    ramp = ramp_weight(epoch, RAMP_EPOCHS)
    sums = {"loss": 0.0, "loss_ce": 0.0, "L_is": 0.0, "L_ca": 0.0, "correct": 0, "n": 0}
    for x, y in loader:
        x, y = x.to(device, non_blocking=True).float(), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            out = model(x)
            loss, loss_ce, loss_is, loss_ca = total_loss(out["logits"], out["z_views"], y, ce, lambda_is, lambda_ca,
                                                         TAU, ramp, out["keep"])
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP)
        scaler.step(optimizer)
        scaler.update()
        bs = y.size(0)
        for key, value in (("loss", loss), ("loss_ce", loss_ce), ("L_is", loss_is), ("L_ca", loss_ca)):
            sums[key] += value.item() * bs
        sums["correct"] += out["logits"].argmax(1).eq(y).sum().item()
        sums["n"] += bs
    n = sums.pop("n")
    out = {k: v / n for k, v in sums.items()}
    out["acc"] = out.pop("correct")
    return out


@torch.no_grad()
def predict(model, loader, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """FP32 logits (N, classes) and labels (N,) of a loader, in dataset order (evaluation mode)."""
    model.eval()
    logits, labels = [], []
    for x, y in loader:
        logits.append(model(x.to(device, non_blocking=True).float())["logits"].float().cpu())
        labels.append(torch.as_tensor(y))
    return torch.cat(logits), torch.cat(labels)


@torch.no_grad()
def validate(model, loader, ce, lambda_is: float, lambda_ca: float, epoch: int, device: torch.device,
             whole_set_ce: bool) -> Dict[str, float]:
    """Source-validation cross-entropy "loss_ce" (label-smoothed) and accuracy "acc".

    whole_set_ce: cross-entropy over the logits of the whole set; otherwise the size-weighted mean of the
    per-batch values, together with the validation L_total "loss" (with the epoch's ramp weight).
    """
    if whole_set_ce:
        logits, labels = predict(model, loader, device)
        return {"loss_ce": float(F.cross_entropy(logits, labels, label_smoothing=LABEL_SMOOTHING)),
                "acc": float((logits.argmax(1) == labels).float().mean())}
    model.eval()
    ramp = ramp_weight(epoch, RAMP_EPOCHS)
    sums = {"loss": 0.0, "ce": 0.0, "correct": 0, "n": 0}
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        loss, loss_ce, _, _ = total_loss(out["logits"], out["z_views"], y, ce, lambda_is, lambda_ca, TAU, ramp,
                                         out["keep"])
        sums["loss"] += loss.item() * y.size(0)
        sums["ce"] += loss_ce.item() * y.size(0)
        sums["correct"] += out["logits"].argmax(1).eq(y).sum().item()
        sums["n"] += y.size(0)
    inv = 1.0 / sums["n"]   # means as x * (1 / n): the arithmetic of the Widar 3.0 runs of the paper
    return {"loss": sums["loss"] * inv, "loss_ce": sums["ce"] * inv, "acc": sums["correct"] * inv}


def target_result(logits: torch.Tensor, labels: torch.Tensor, files: Sequence[str], num_classes: int) -> dict:
    """Accuracy, confusion matrix (rows: true class) and predictions of one test set."""
    pred = logits.argmax(1)
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(confusion, (labels.numpy(), pred.numpy()), 1)
    return {"acc": float((pred == labels).double().mean()), "n": len(labels), "confusion": confusion.tolist(),
            "files": list(files), "predictions": pred.tolist()}


# ---------------------------------------------------------------------------------------------------
# Run directory: configuration, history, checkpoints
# ---------------------------------------------------------------------------------------------------

def save_json(path: str, payload) -> None:
    with open(path, "w") as f:
        json.dump(payload, f, indent=1)


def run_config(profile: DatasetTraining, args: argparse.Namespace, model, train_size: int, val_size: int) -> dict:
    """The config.json of a run (the settings shared by both datasets; the trainers add their own)."""
    return {"dataset": profile.name, "seed": args.seed, "receivers": args.receivers,
            "views": V.format_view_list(model.views), "num_views": model.num_views,
            "lambda_is": args.lambda_is, "lambda_ca": args.lambda_ca, "tau": TAU, "epochs": EPOCHS, "lr": LR,
            "weight_decay": WEIGHT_DECAY, "label_smoothing": LABEL_SMOOTHING,
            "classifier_dropout": CLASSIFIER_DROPOUT, "view_dropout": model.view_dropout,
            "min_keep_views": model.min_keep_views, "batch": [profile.pk_classes, profile.pk_per_class],
            "train_size": train_size, "val_size": val_size}


def checkpoint_path(run_dir: str, checkpoint: str) -> str:
    return os.path.join(run_dir, f"{checkpoint}_model.pth")


def read_checkpoint_meta(run_dir: str, checkpoint: str) -> dict:
    """{"epoch", "val_loss_ce", "val_acc"} of a saved checkpoint (epoch 1-based)."""
    with open(os.path.join(run_dir, f"{checkpoint}_meta.json")) as f:
        return json.load(f)


def fit(model, train_loader, sampler: PKBatchSampler, val_loader, profile: DatasetTraining,
        args: argparse.Namespace, device: torch.device, out_dir: str) -> Dict[str, list]:
    """Train for EPOCHS epochs; write history.json and the three checkpoints (CHECKPOINTS) to out_dir.

    Checkpoint selection: the first epoch with the lowest source-validation cross-entropy (minvalloss) and
    the first epoch with the highest source-validation accuracy (bestval); last is the last epoch. Every
    checkpoint <name>_model.pth comes with <name>_meta.json.
    """
    optimizer, scheduler, scaler, ce = make_optimization(model, device)
    history: Dict[str, list] = {}
    best = {"minvalloss": float("inf"), "bestval": -1.0}
    for epoch in range(EPOCHS):
        sampler.set_epoch(epoch + profile.sampler_epoch_offset)
        lr = optimizer.param_groups[0]["lr"]
        tr = train_one_epoch(model, train_loader, optimizer, scaler, ce, args.lambda_is, args.lambda_ca, epoch,
                             device)
        va = validate(model, val_loader, ce, args.lambda_is, args.lambda_ca, epoch, device, profile.whole_set_val_ce)
        scheduler.step()
        record = {"lr": lr, **{f"train_{k}": v for k, v in tr.items()}, **{f"val_{k}": v for k, v in va.items()}}
        for key, value in record.items():
            history.setdefault(key, []).append(value)
        print(f"epoch {epoch + 1:3d} | train loss {tr['loss']:.4f} ce {tr['loss_ce']:.4f} acc {tr['acc']:.4f} | "
              f"val ce {va['loss_ce']:.4f} acc {va['acc']:.4f}", flush=True)

        meta = {"epoch": epoch + 1, "val_loss_ce": va["loss_ce"], "val_acc": va["acc"]}
        for name, better in (("minvalloss", va["loss_ce"] < best["minvalloss"]),
                             ("bestval", va["acc"] > best["bestval"])):
            if better:
                best[name] = va["loss_ce"] if name == "minvalloss" else va["acc"]
                torch.save(model.state_dict(), checkpoint_path(out_dir, name))
                save_json(os.path.join(out_dir, f"{name}_meta.json"), meta)
        save_json(os.path.join(out_dir, "history.json"), history)
    torch.save(model.state_dict(), checkpoint_path(out_dir, "last"))
    save_json(os.path.join(out_dir, "last_meta.json"), meta)
    return history
