"""Compute the DFS images of every XRF55 WiFi recording (run once before training on XRF55).

    python tools/extract_xrf55_dfs.py --raw-root data/xrf55/WiFi --cache-dir cache/xrf55 --workers 32

Writes <cache-dir>/Scene<N>/<subject>_<action>_<repetition>.npy, float32 (3 receivers, 3 CSI ratios, 121, 100);
see trifi/xrf55.py for the steps. Files that already exist are skipped, so an interrupted run can be resumed.
Recordings that cannot be processed (the incomplete Scene 1 recording 01_07_15) are listed at the end.
The four scenes take about 18 GB.
"""
import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")   # one BLAS thread per worker process (set before numpy is imported)

import argparse                                                     # noqa: E402
import sys                                                          # noqa: E402
from multiprocessing import Pool                                    # noqa: E402
from pathlib import Path                                            # noqa: E402

import numpy as np                                                  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trifi.xrf55 import SCENES, dfs_images, feature_path, list_recordings, load_recording  # noqa: E402


def _work(job):
    raw_root, cache_dir, scene, subject, name = job
    try:
        images = dfs_images(load_recording(raw_root, scene, subject, name))
        if not np.isfinite(images).all():
            return scene, name, "non-finite values"
        path = feature_path(cache_dir, scene, name)
        tmp = f"{path}.tmp{os.getpid()}"
        with open(tmp, "wb") as f:
            np.save(f, images)
        os.replace(tmp, path)
        return scene, name, ""
    except Exception as e:                                          # report and continue with the others
        return scene, name, repr(e)[:200]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-root", default="data/xrf55/WiFi",
                        help="XRF55 raw WiFi data: Scene_<N>/<lb|lf|rb>/<subject>/<subject>_<action>_<rep>.dat")
    parser.add_argument("--cache-dir", default="cache/xrf55", help="output directory of the DFS images")
    parser.add_argument("--workers", type=int, default=16, help="worker processes")
    args = parser.parse_args()

    for s in SCENES:
        os.makedirs(os.path.join(args.cache_dir, f"Scene{s}"), exist_ok=True)
    recordings = list_recordings(args.raw_root)
    pending = [(args.raw_root, args.cache_dir, s, subj, n) for s, subj, n in recordings
            if not os.path.exists(feature_path(args.cache_dir, s, n))]
    print(f"[dfs] {len(recordings)} recordings, {len(pending)} to compute", flush=True)
    failed = []
    with Pool(max(1, args.workers)) as pool:
        for i, (scene, name, err) in enumerate(pool.imap_unordered(_work, pending, chunksize=4)):
            if err:
                failed.append((scene, name, err))
            if (i + 1) % 2000 == 0:
                print(f"[dfs] {i + 1}/{len(pending)} done, {len(failed)} skipped", flush=True)
    print(f"[dfs] finished: {len(pending) - len(failed)} written, {len(failed)} skipped", flush=True)
    for scene, name, err in sorted(failed):
        print(f"[dfs] skipped Scene {scene} {name}: {err}", flush=True)


if __name__ == "__main__":
    main()
