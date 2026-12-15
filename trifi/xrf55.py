"""XRF55 (WiFi modality): raw CSI reading, DFS images, evaluation protocol and dataset (paper section
"Experimental Setup", XRF55 rows of Tables III, IV, V and VII).

Expected raw data layout (``--raw-root``, the WiFi part of the XRF55 raw release)::

    <raw-root>/Scene_<N>/<receiver>/<subject>/<subject>_<action>_<repetition>.dat

with scenes 1-4, receivers ``lb``, ``lf``, ``rb`` (receivers 1, 2, 3 on the command line), two-digit
subject, action (1-55) and repetition (1-20) numbers. A few Scene 1 subjects store some recordings as
``.mat`` files (the output of the CSI Tool's MATLAB reader) instead of ``.dat``. Every recording holds
1000 packets (200 Hz, 5 s) of one transmit and three receive antennas on 30 subcarriers.

DFS images. Per receiver: the CSI is scaled to SNR units as the CSI Tool's ``get_scaled_csi`` does; the
reference antenna is chosen as in trifi/dfs.py; the three CSI ratios (each non-reference antenna over the
reference antenna, then the first non-reference antenna over the second) have their time mean removed,
are band-pass filtered (2-60 Hz), reduced to PC1 over the subcarriers and turned into a DFS image
(121 Doppler bins from -60 to +60 Hz, 100 time frames; the time resampling is not clipped, see
trifi/dfs.py). A recording gives 9 images, image index = 3 * receiver + ratio.

Feature cache (``--cache-dir``, written by tools/extract_xrf55_dfs.py)::

    <cache-dir>/Scene<N>/<subject>_<action>_<repetition>.npy     float32 (3 receivers, 3 ratios, 121, 100)

Protocol. Train on Scene 1 repetitions 1-12, select the checkpoint on Scene 1 repetitions 13-14 (source
validation), test In-Scene on Scene 1 repetitions 15-20 and cross-scene on all 20 repetitions of
Scenes 2, 3 and 4. Scene 1 recording 01_07_15 is incomplete (receiver lb has 495 packets) and has no
DFS images.
"""
import os
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

from . import dfs as D
from .views import receiver_images

RECEIVERS = ("lb", "lf", "rb")       # receivers 1, 2, 3
NUM_CLASSES = 55
SCENES = (1, 2, 3, 4)
XRF55_DFS = D.DFSConfig(fs=200.0, n_antennas=3, n_subcarriers=30, clip_resampled=False)
NUM_FREQ_BINS = 2 * int(XRF55_DFS.high_cut) + 1
RATIO_EPS = 1e-6                     # CSI values below this magnitude are replaced by it before dividing

# name -> (scene, repetitions)
TRAIN_SET = (1, range(1, 13))
VAL_SET = (1, range(13, 15))
TEST_SETS = {"scene1": (1, range(15, 21)),          # In-Scene
             "scene2": (2, range(1, 21)),
             "scene3": (3, range(1, 21)),
             "scene4": (4, range(1, 21))}
CROSS_SCENE = ("scene2", "scene3", "scene4")


# ---------------------------------------------------------------------------------------------------
# Raw CSI (Intel 5300 CSI Tool)
# ---------------------------------------------------------------------------------------------------

def _unpack_csi(payload: np.ndarray, nrx: int, ntx: int) -> np.ndarray:
    """Bit-unpack the CSI of beamforming records: payload (P, L) uint8 -> (P, nrx * ntx, 30) complex64.

    Layout of the CSI Tool's read_bfee.c: per subcarrier 3 reserved bits, then nrx * ntx complex values
    of 8-bit signed real and 8-bit signed imaginary part.
    """
    n = nrx * ntx
    bit = np.arange(30)[:, None] * (3 + 16 * n) + 3 + 16 * np.arange(n)[None, :]   # first bit of each real part
    byte, rem = bit // 8, (bit % 8).astype(np.uint16)
    p = np.concatenate([payload.astype(np.uint16), np.zeros((payload.shape[0], 3), np.uint16)], axis=1)
    real = ((p[:, byte] >> rem) | (p[:, byte + 1] << (8 - rem))) & 0xFF
    imag = ((p[:, byte + 1] >> rem) | (p[:, byte + 2] << (8 - rem))) & 0xFF
    real = real.astype(np.uint8).view(np.int8).astype(np.float32)
    imag = imag.astype(np.uint8).view(np.int8).astype(np.float32)
    return (real + 1j * imag).astype(np.complex64).transpose(0, 2, 1)


def read_dat(path: str) -> dict:
    """Read a CSI Tool .dat file. Returns csi (P, ntx, nrx, 30) complex64 in physical antenna order and
    the per-packet rssi (P, 3), noise (P,), agc (P,), plus nrx and ntx."""
    raw = np.fromfile(path, dtype=np.uint8)
    pos, records = 0, []
    while pos + 3 <= raw.size:
        field_len = int(raw[pos]) << 8 | int(raw[pos + 1])          # big-endian length, incl. the code byte
        if field_len == 0 or pos + 2 + field_len > raw.size:         # truncated end of file
            break
        if raw[pos + 2] == 0xBB:                                     # beamforming (CSI) record
            records.append(raw[pos + 3: pos + 2 + field_len])
        pos += 2 + field_len
    if not records:
        raise ValueError(f"{path}: no CSI records")
    # 20-byte record header: 8 Nrx, 9 Ntx, 10-12 RSSI a/b/c, 13 noise (signed), 14 AGC, 15 antenna selection
    hdr = np.stack([r[:20] for r in records])
    if len(set(hdr[:, 8])) != 1 or len(set(hdr[:, 9])) != 1:
        raise ValueError(f"{path}: Nrx / Ntx change within the file")
    nrx, ntx = int(hdr[0, 8]), int(hdr[0, 9])
    csi = _unpack_csi(np.stack([r[20:] for r in records]), nrx, ntx).reshape(len(records), ntx, nrx, 30)
    # the antenna selection field maps logical to physical receive antennas (2 bits each, per packet)
    ant_sel = hdr[:, 15].astype(np.int64)
    perm = np.stack([(ant_sel >> (2 * k)) & 0x3 for k in range(3)], 1)[:, :nrx]
    out = np.empty_like(csi)
    for i in range(len(records)):
        out[i][:, perm[i]] = csi[i]
    return {"csi": out, "rssi": hdr[:, 10:13].astype(np.int64), "noise": hdr[:, 13].view(np.int8).astype(np.int64),
            "agc": hdr[:, 14].astype(np.int64), "nrx": nrx, "ntx": ntx}


def read_mat(path: str) -> dict:
    """Read a .mat recording (cell array ``data`` of the CSI Tool's read_bf_file); same output as read_dat."""
    from scipy.io import loadmat
    cells = loadmat(path)["data"][:, 0]

    def field(c, k):
        return np.asarray(c[k][0, 0])

    nrx, ntx = int(field(cells[0], "Nrx").item()), int(field(cells[0], "Ntx").item())
    return {"csi": np.stack([field(c, "csi").reshape(ntx, nrx, 30) for c in cells]).astype(np.complex64),
            "rssi": np.array([[field(c, k).item() for k in ("rssi_a", "rssi_b", "rssi_c")] for c in cells], np.int64),
            "noise": np.array([field(c, "noise").item() for c in cells], np.int64),
            "agc": np.array([field(c, "agc").item() for c in cells], np.int64), "nrx": nrx, "ntx": ntx}


def scaled_csi(rec: dict) -> np.ndarray:
    """CSI in SNR units, as the CSI Tool's get_scaled_csi: complex128, same shape as rec["csi"]."""
    def dbinv(x):
        return 10 ** (x / 10)

    csi = rec["csi"].astype(np.complex128)
    csi_pwr = (np.abs(csi) ** 2).sum(axis=(1, 2, 3))
    rssi = rec["rssi"].astype(float)
    rssi_pwr = sum(np.where(rssi[:, k] != 0, dbinv(rssi[:, k]), 0) for k in range(3))
    scale = dbinv(10 * np.log10(rssi_pwr) - 44 - rec["agc"]) / (csi_pwr / 30)   # received power / CSI power
    noise = np.where(rec["noise"] == -127, -92, rec["noise"]).astype(float)  # -127 = not reported
    out = csi * np.sqrt(scale / (dbinv(noise) + scale * rec["nrx"] * rec["ntx"]))[:, None, None, None]
    if rec["ntx"] == 2:
        out *= np.sqrt(2)
    elif rec["ntx"] == 3:
        out *= np.sqrt(dbinv(4.5))
    return out


def load_recording(raw_root: str, scene: int, subject: str, name: str) -> np.ndarray:
    """Scaled CSI of one recording: complex128 (3 receivers, T packets, 3 antennas x 30 subcarriers),
    antenna-major along the last axis."""
    out = []
    for rx in RECEIVERS:
        stem = os.path.join(raw_root, f"Scene_{scene}", rx, subject, name)
        path = stem + ".dat" if os.path.exists(stem + ".dat") else stem + ".mat"
        rec = read_mat(path) if path.endswith(".mat") else read_dat(path)
        csi = scaled_csi(rec)[:, 0]                                  # the single transmit antenna: (T, 3, 30)
        out.append(csi.reshape(csi.shape[0], -1))
    if len({a.shape[0] for a in out}) != 1:
        raise ValueError(f"Scene {scene} {name}: receivers have different packet counts {[a.shape[0] for a in out]}")
    return np.stack(out)


def list_recordings(raw_root: str, scenes: Sequence[int] = SCENES) -> List[Tuple[int, str, str]]:
    """(scene, subject, name) of every recording, listed from receiver lb."""
    out = []
    for s in scenes:
        base = os.path.join(raw_root, f"Scene_{s}", RECEIVERS[0])
        for subject in sorted(os.listdir(base)):
            for f in sorted(os.listdir(os.path.join(base, subject))):
                if f.endswith((".dat", ".mat")):
                    out.append((s, subject, os.path.splitext(f)[0]))
    return out


# ---------------------------------------------------------------------------------------------------
# DFS images
# ---------------------------------------------------------------------------------------------------

def _divide(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """Complex division with denominators of magnitude below RATIO_EPS replaced by RATIO_EPS."""
    return num / np.where(np.abs(den) < RATIO_EPS, RATIO_EPS, den)


def dfs_images(csi: np.ndarray, cfg: D.DFSConfig = XRF55_DFS) -> np.ndarray:
    """DFS images of one recording: csi (3, T, 90) complex -> float32 (3 receivers, 3 ratios, 121, 100).

    Ratio order per receiver: non-reference antennas (in antenna order) over the reference antenna,
    then the first non-reference antenna over the second.
    """
    n_rx, n_t, _ = csi.shape
    h = csi.reshape(n_rx, n_t, cfg.n_antennas, cfg.n_subcarriers)
    ref = D.select_reference_antenna(csi, cfg)
    ratios = []
    for r in range(n_rx):
        o1, o2 = [k for k in range(cfg.n_antennas) if k != ref[r]]
        paths = [_divide(h[r, :, o1, :], h[r, :, ref[r], :]), _divide(h[r, :, o2, :], h[r, :, ref[r], :]),
                 _divide(h[r, :, o1, :], h[r, :, o2, :])]
        ratios.append(np.stack(paths, axis=1))                         # (T, 3, S)
    ratio = np.stack(ratios)                                           # (n_rx, T, 3, S)
    ratio = ratio - ratio.mean(axis=1, keepdims=True)                  # remove the static component
    filt = D.bandpass(ratio.reshape(n_rx, n_t, -1), cfg).reshape(n_rx, n_t, D.NUM_RATIOS, cfg.n_subcarriers)
    series = np.stack([D.first_principal_score(filt[:, :, a, :]) for a in range(D.NUM_RATIOS)], axis=1)
    images = D.doppler_spectrum(series.reshape(n_rx * D.NUM_RATIOS, n_t), cfg)
    return images.reshape(n_rx, D.NUM_RATIOS, *images.shape[1:])


def feature_path(cache_dir: str, scene: int, name: str) -> str:
    """Path of the DFS images of one recording in the feature cache."""
    return os.path.join(cache_dir, f"Scene{scene}", name + ".npy")


# ---------------------------------------------------------------------------------------------------
# Protocol and dataset
# ---------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Sample:
    """One recording with DFS images: feature file and the fields of its name."""

    path: str
    scene: int
    subject: int
    action: int
    repetition: int

    @property
    def label(self) -> int:
        return self.action - 1


def list_samples(cache_dir: str, scene: int, repetitions) -> List[Sample]:
    """Recordings of one scene and set of repetitions that have DFS images, in file-name order."""
    reps = set(repetitions)
    top = os.path.join(cache_dir, f"Scene{scene}")
    out = []
    for f in sorted(os.listdir(top)):
        if not f.endswith(".npy"):
            continue
        s, a, r = (int(v) for v in f[:-4].split("_"))
        if r in reps:
            out.append(Sample(os.path.join(top, f), scene, s, a, r))
    if not out:
        raise FileNotFoundError(f"no DFS images of Scene {scene} repetitions {sorted(reps)} under {cache_dir}")
    return out


def protocol_sets(cache_dir: str) -> Dict[str, List[Sample]]:
    """{"train", "val", "scene1", "scene2", "scene3", "scene4"} -> samples (see the module docstring)."""
    sets = {"train": list_samples(cache_dir, *TRAIN_SET), "val": list_samples(cache_dir, *VAL_SET)}
    sets.update({k: list_samples(cache_dir, *v) for k, v in TEST_SETS.items()})
    return sets


class XRF55DFS(torch.utils.data.Dataset):
    """(DFS images (3R, 121, 100) float32, label) of a list of samples, for the given 1-based receivers.

    No dataset-level normalization; the model normalizes every image.
    """

    def __init__(self, samples: Sequence[Sample], receivers: Sequence[int] = (1, 2, 3)):
        self.samples = list(samples)
        self.labels = [s.label for s in self.samples]
        idx = receiver_images(receivers)
        self.images = None if idx == list(range(D.NUM_RATIOS * len(RECEIVERS))) else idx

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        x = np.load(self.samples[i].path)
        x = x.reshape(-1, *x.shape[2:])                                # (9, 121, 100), receiver-major
        if self.images is not None:
            x = x[self.images]
        return torch.from_numpy(x), self.labels[i]
