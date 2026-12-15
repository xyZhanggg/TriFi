"""Inference cost of the TriFi view types on XRF55 (Table VII): parameters, MACs, GPU latency and peak GPU memory.

    python tools/measure_cost.py --out runs/table7_cost.json

Setting: three receivers, one recording per forward pass (batch size 1), FP32, evaluation mode,
preprocessing (DFS computation) excluded. The input is a random tensor of the model's input shape; the
counts do not depend on its values.

* params: parameters that take part in the forward pass (those that receive a gradient from the logits);
  the total number of parameters of the model object is reported as well.
* MACs: multiply-accumulates of one forward pass on the CPU, counted with torch.utils.flop_counter
  (MACs = FLOPs / 2) with the fast path of nn.MultiheadAttention disabled so that attention is counted.
* latency: ROUNDS rounds, the rows interleaved; per round and row WARMUP untimed and REPS timed forward
  passes under torch.inference_mode with torch.cuda.synchronize before and after every pass. Reported:
  the median over all timed passes (the table value), plus mean, minimum and the 10th / 90th percentile.
* memory: torch.cuda.max_memory_allocated during the timed passes (weights, input and activations of
  one forward pass; the CUDA context is not included), in MiB.
Latency and memory need an otherwise idle GPU; they are skipped without CUDA or with --skip-gpu.

Rows: the TriFi view types of Table VII, plus the nine-image-pair model mentioned in the text.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trifi import views as V                                        # noqa: E402
from trifi.model import TriFiNet                                    # noqa: E402
from trifi.xrf55 import NUM_CLASSES, NUM_FREQ_BINS, RECEIVERS, XRF55_DFS  # noqa: E402

ROUNDS, WARMUP, REPS = 4, 50, 200
N_RX = len(RECEIVERS)
N_IMAGES = 3 * N_RX

# (row name, view list) of the TriFi rows
TRIFI_ROWS = (
    ("TriFi per-receiver", V.build_views("per-receiver", N_RX)),
    ("TriFi single-image", V.build_views("single-image", N_RX)),
    ("TriFi image-pairs, CSI ratios 1-2", V.build_views("image-pairs", N_RX, ratios=(0, 1))),
    ("TriFi image-pairs, 18 pairs", V.resolve_view_list("pairs18", N_IMAGES)),
    ("TriFi image-pairs (final model)", V.build_views("image-pairs", N_RX)),
    ("TriFi image-pairs, 9 pairs", V.resolve_view_list("pairs9", N_IMAGES)),
)


def build_rows():
    """[(name, number of views, model in eval mode, input)]."""
    g = torch.Generator().manual_seed(0)
    x = torch.rand(1, N_IMAGES, NUM_FREQ_BINS, XRF55_DFS.out_len, generator=g)
    rows = []
    for name, views in TRIFI_ROWS:
        model = TriFiNet(views, NUM_CLASSES, num_freq_bins=NUM_FREQ_BINS, num_time_frames=XRF55_DFS.out_len)
        rows.append((name, len(views), model.eval(), x))
    return rows


def forward_params(model, x) -> int:
    """Number of parameters that receive a gradient from the logits."""
    model.zero_grad(set_to_none=True)
    model(x)["logits"].sum().backward()
    n = sum(p.numel() for p in model.parameters() if p.grad is not None)
    model.zero_grad(set_to_none=True)
    return n


def count_macs(model, x) -> int:
    """Multiply-accumulates of one forward pass (FLOPs / 2), attention included."""
    from torch.utils.flop_counter import FlopCounterMode
    fastpath = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        with FlopCounterMode(display=False) as counter:
            model(x)
        return int(counter.get_total_flops()) // 2
    finally:
        torch.backends.mha.set_fastpath_enabled(fastpath)


def time_round(model, x):
    """One round: WARMUP + REPS forward passes. Returns (times in ms, peak allocated MiB)."""
    times = []
    with torch.inference_mode():
        for _ in range(WARMUP):
            model(x)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        for _ in range(REPS):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            model(x)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1e3)
    return times, torch.cuda.max_memory_allocated() / 2 ** 20


def measure_gpu(rows, device):
    """{name: latency / memory statistics}; the rows are interleaved over the rounds."""
    times = {r[0]: [] for r in rows}
    round_medians = {r[0]: [] for r in rows}
    mem = {r[0]: 0.0 for r in rows}
    for _ in range(ROUNDS):
        for name, _, model, x in rows:
            model.to(device)
            xd = x.to(device)
            ts, peak = time_round(model, xd)
            times[name] += ts
            round_medians[name].append(float(np.median(ts)))
            mem[name] = max(mem[name], peak)
            model.to("cpu")
            del xd
            torch.cuda.empty_cache()
    out = {}
    for name in times:
        t = np.array(times[name])
        out[name] = {"latency_ms_median": float(np.median(t)), "latency_ms_mean": float(t.mean()),
                     "latency_ms_min": float(t.min()), "latency_ms_p10": float(np.percentile(t, 10)),
                     "latency_ms_p90": float(np.percentile(t, 90)), "latency_ms_round_medians": round_medians[name],
                     "memory_mib": float(mem[name])}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=None, help="optional JSON output file")
    parser.add_argument("--skip-gpu", action="store_true", help="count parameters and MACs only")
    args = parser.parse_args()

    torch.manual_seed(0)
    rows = build_rows()
    results = []
    for name, num_views, model, x in rows:
        results.append({"name": name, "views": num_views,
                        "params_total": sum(p.numel() for p in model.parameters()),
                        "params_forward": forward_params(model, x), "macs": count_macs(model, x)})
    gpu = None
    if torch.cuda.is_available() and not args.skip_gpu:
        gpu = measure_gpu(rows, torch.device("cuda"))
        for r in results:
            r.update(gpu[r["name"]])

    print(f"{'row':36s}{'V':>4s}{'params (M)':>12s}{'GMACs':>9s}{'latency (ms)':>14s}{'memory (MiB)':>14s}")
    for r in results:
        line = f"{r['name']:36s}{r['views']:4d}{r['params_forward'] / 1e6:12.2f}{r['macs'] / 1e9:9.2f}"
        if gpu is not None:
            line += f"{r['latency_ms_median']:14.2f}{r['memory_mib']:14.0f}"
        print(line)
    if args.out:
        notes = {"batch": 1, "precision": "fp32", "macs": "torch.utils.flop_counter FLOPs / 2, CPU",
                 "latency": f"{ROUNDS} rounds x ({WARMUP} warm-up + {REPS} timed passes), median",
                 "torch": torch.__version__}
        if gpu is not None:
            notes["gpu"] = torch.cuda.get_device_name(0)
        with open(args.out, "w") as f:
            json.dump({"notes": notes, "rows": results}, f, indent=1)


if __name__ == "__main__":
    main()
