"""Widar 3.0: recordings, evaluation protocol and DFS image cache (paper section "Experimental Setup").

Expected data layout (``--data-root``, the per-recording files written by tools/convert_widar_raw.py)::

    <data-root>/20181130/user5/user5-1-1-1-1.mat     Room 1
    <data-root>/20181204/user1/...                    Room 2
    <data-root>/20181209/user6/...                    Room 2 (only user 6 of this date)
    <data-root>/20181211/user3/...                    Room 3

Each file holds the CSI of one gesture recording as ``csi_data_all``, a complex array of shape
(6 receivers, T packets, 3 antennas x 30 subcarriers), antenna-major along the last axis, sampled at
1000 Hz. File names are ``user<u>-<gesture>-<location>-<orientation>-<repetition>.mat``; gestures 1-6
(Push, Sweep, Clap, Slide, Circle, Zigzag) are used.

Protocol. The source data are always Room 1. Settings:

    in-domain  random 80 / 20 split of the Room 1 recordings
    cl         Cross-Location, fold k = 1..5 holds out location (torso position) k of Room 1;
               the same model is also evaluated on location k of Rooms 2 and 3 (CLR)
    co         Cross-Orientation, fold k = 1..5 holds out orientation k; also evaluated on
               orientation k of Rooms 2 and 3 (COR)
    cr         Cross-Room, trained on all of Room 1 and evaluated on Room 2 and on Room 3
    loso       leave-one-subject-out (Cross-User) in Room 1, fold k = 1..9 holds out ROOM1_USERS[k-1]

In every setting 12.5 % of the source training recordings are held out as the source validation set
(random permutation with seed 42), which selects the checkpoint.

Cache. The DFS images of all recordings of one room are computed once and stored as one file per room
in ``--cache-dir``; the splits index into these files.
"""
import glob
import os
import random
import re
from dataclasses import dataclass, field
from multiprocessing import Pool
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from scipy.io import loadmat

from .dfs import DFSConfig, compute_dfs_images
from .views import receiver_images

WIDAR_DFS = DFSConfig(fs=1000.0, n_antennas=3, n_subcarriers=30, clip_resampled=True)
NUM_FREQ_BINS = 2 * int(WIDAR_DFS.high_cut) + 1
NUM_RECEIVERS = 6
GESTURES = ("Push", "Sweep", "Clap", "Slide", "Circle", "Zigzag")
NUM_CLASSES = len(GESTURES)

ROOM_DIRS = {1: ("20181130",), 2: ("20181204", "20181209/user6"), 3: ("20181211",)}
ROOM1_USERS = (5, 10, 11, 12, 13, 14, 15, 16, 17)   # LOSO fold k holds out ROOM1_USERS[k - 1]
NUM_FOLDS = {"cl": 5, "co": 5, "loso": len(ROOM1_USERS)}
SETTINGS = ("in-domain", "cl", "co", "cr", "loso")

SPLIT_SEED = 42          # seed of the in-domain split and of the source validation split
VAL_RATIO = 0.125        # share of the source training recordings used for validation
IN_DOMAIN_TRAIN = 0.8    # share of Room 1 used for training (incl. validation) in the in-domain setting

_NAME = re.compile(r"user(?P<user>\d+)-(?P<gesture>\d+)-(?P<torso>\d+)-(?P<face>\d+)-(?P<rep>\d+)\.mat$")


@dataclass(frozen=True)
class Recording:
    """One recording: path relative to the data root and the fields of its file name."""

    path: str
    room: int
    user: int
    gesture: int
    location: int
    orientation: int

    @property
    def label(self) -> int:
        return self.gesture - 1


@dataclass
class Split:
    """Recordings of one evaluation run: source train / validation sets and the named test sets."""

    train: List[Recording]
    val: List[Recording]
    tests: Dict[str, List[Recording]] = field(default_factory=dict)


def list_room(data_root: str, room: int) -> List[Recording]:
    """Recordings of gestures 1-6 in one room, in sorted path order per date directory."""
    out = []
    for sub in ROOM_DIRS[room]:
        top = os.path.join(data_root, *sub.split("/"))
        for path in sorted(glob.glob(os.path.join(top, "**", "*.mat"), recursive=True)):
            m = _NAME.search(os.path.basename(path))
            if m is None or not 1 <= int(m["gesture"]) <= NUM_CLASSES:
                continue
            rel = os.path.relpath(path, data_root).replace(os.sep, "/")
            out.append(Recording(rel, room, int(m["user"]), int(m["gesture"]), int(m["torso"]), int(m["face"])))
    if not out:
        raise FileNotFoundError(f"no Widar 3.0 recordings of room {room} under {data_root}")
    return out


def _validation_split(source: List[Recording]) -> Tuple[List[Recording], List[Recording]]:
    """Hold out VAL_RATIO of the source recordings (same order as torch.utils.data.random_split)."""
    n = len(source)
    n_val = int(n * VAL_RATIO)
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(SPLIT_SEED)).tolist()
    return [source[i] for i in perm[:n - n_val]], [source[i] for i in perm[n - n_val:]]


def protocol_split(data_root: str, setting: str, fold: Optional[int] = None) -> Split:
    """Train / validation / test recordings of one setting and fold (see the module docstring)."""
    if setting not in SETTINGS:
        raise ValueError(f"unknown setting {setting!r}, expected one of {SETTINGS}")
    if setting in NUM_FOLDS:
        if fold is None or not 1 <= fold <= NUM_FOLDS[setting]:
            raise ValueError(f"setting {setting} needs --fold in 1..{NUM_FOLDS[setting]}")
    elif fold is not None:
        raise ValueError(f"setting {setting} has no folds")

    room1 = list_room(data_root, 1)
    tests: Dict[str, List[Recording]] = {}
    if setting == "in-domain":
        shuffled = list(room1)
        random.Random(SPLIT_SEED).shuffle(shuffled)
        cut = int(len(shuffled) * IN_DOMAIN_TRAIN)
        source, tests["in-domain"] = shuffled[:cut], shuffled[cut:]
    elif setting in ("cl", "co"):
        key = "location" if setting == "cl" else "orientation"
        source = [r for r in room1 if getattr(r, key) != fold]
        tests[setting] = [r for r in room1 if getattr(r, key) == fold]
        for room in (2, 3):
            tests[f"{setting}r-room{room}"] = [r for r in list_room(data_root, room) if getattr(r, key) == fold]
    elif setting == "cr":
        source = room1
        for room in (2, 3):
            tests[f"cr-room{room}"] = list_room(data_root, room)
    else:
        user = ROOM1_USERS[fold - 1]
        source = [r for r in room1 if r.user != user]
        tests["loso"] = [r for r in room1 if r.user == user]
    train, val = _validation_split(source)
    return Split(train, val, tests)


def _dfs_of_file(args):
    """DFS images of one recording (worker function of build_room_cache)."""
    data_root, rel = args
    csi = loadmat(os.path.join(data_root, rel), squeeze_me=True)["csi_data_all"]
    if csi.ndim != 3 or csi.shape[0] != NUM_RECEIVERS:
        raise ValueError(f"{rel}: csi_data_all has shape {csi.shape}, expected ({NUM_RECEIVERS}, T, 90)")
    return compute_dfs_images(csi, WIDAR_DFS)


def room_cache_path(cache_dir: str, room: int) -> str:
    """Path of the DFS cache file of one room."""
    return os.path.join(cache_dir, f"widar3_dfs_room{room}.pt")


def build_room_cache(data_root: str, cache_dir: str, room: int, workers: int = 16) -> str:
    """Compute the DFS images of every recording of a room and save them (skipped if the file exists).

    The file holds {"files": [relative paths], "dfs": float32 tensor (N, 18, F, T)}.
    """
    path = room_cache_path(cache_dir, room)
    if os.path.exists(path):
        return path
    files = [r.path for r in list_room(data_root, room)]
    dfs = None
    print(f"[cache] computing DFS images of {len(files)} recordings of room {room} with {workers} workers",
          flush=True)
    with Pool(processes=max(1, workers)) as pool:
        for i, img in enumerate(pool.imap(_dfs_of_file, [(data_root, f) for f in files], chunksize=8)):
            if dfs is None:
                dfs = torch.empty((len(files),) + img.shape, dtype=torch.float32)
            dfs[i] = torch.from_numpy(img)
            if (i + 1) % 500 == 0:
                print(f"[cache] room {room}: {i + 1}/{len(files)}", flush=True)
    os.makedirs(cache_dir, exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    torch.save({"files": files, "dfs": dfs}, tmp)
    os.replace(tmp, path)
    return path


class DFSCache:
    """Read access to the per-room DFS caches (built on first use)."""

    def __init__(self, data_root: str, cache_dir: str, workers: int = 16):
        self.data_root, self.cache_dir, self.workers = data_root, cache_dir, workers
        self._rooms: Dict[int, dict] = {}

    def _room(self, room: int) -> dict:
        if room not in self._rooms:
            path = build_room_cache(self.data_root, self.cache_dir, room, self.workers)
            payload = torch.load(path, mmap=True, weights_only=True)
            payload["index"] = {f: i for i, f in enumerate(payload["files"])}
            self._rooms[room] = payload
        return self._rooms[room]

    def tensors(self, recordings: Sequence[Recording], receivers: Sequence[int]):
        """DFS images (N, 3R, F, T) of the given receivers and labels (N,) of a list of recordings."""
        channels = torch.tensor(receiver_images(receivers))
        x = None
        for room in sorted({r.room for r in recordings}):
            payload = self._room(room)
            pos = [i for i, r in enumerate(recordings) if r.room == room]
            idx = torch.tensor([payload["index"][recordings[i].path] for i in pos])
            part = payload["dfs"][idx[:, None], channels[None, :]]
            if x is None:
                x = torch.empty((len(recordings),) + tuple(part.shape[1:]))
            x[pos] = part
        y = torch.tensor([r.label for r in recordings], dtype=torch.long)
        return x, y


def make_dataset(cache: DFSCache, recordings: Sequence[Recording], receivers: Sequence[int]):
    """TensorDataset of (DFS images, label) for a list of recordings."""
    return torch.utils.data.TensorDataset(*cache.tensors(recordings, receivers))
