"""Convert the raw Widar 3.0 CSI logs into the per-instance ``.mat`` files read by TriFi.

The public Widar 3.0 release ships the channel state information (CSI) of every gesture
instance as raw Intel 5300 logs, one binary ``.dat`` file per receiver.  The TriFi code
(``trifi/widar.py``) instead reads one MATLAB file per gesture instance that holds the CSI
of all six receivers.  This tool performs that step.

Expected input (``--raw-root``): the unpacked ``CSI`` folder of the Widar 3.0 download, with
one folder per collection date and one sub-folder per user, e.g.::

    <raw-root>/20181130/user10/user10-1-1-1-1-r1.dat
    <raw-root>/20181130/user10/user10-1-1-1-1-r2.dat
    ...
    <raw-root>/20181130/user10/user10-1-1-1-1-r6.dat

File names are ``user<u>-<gesture>-<location>-<orientation>-<repetition>-r<receiver>.dat``.
The folder tree below ``--raw-root`` is searched recursively and reproduced under
``--out-root``; files whose names do not follow this pattern are ignored.  The paper uses
the dates 20181130 (Room 1), 20181204 and 20181209 (Room 2) and 20181211 (Room 3); other
dates can be converted too but are not read by the TriFi protocol.

Output (``--out-root``, default ``data/widar3/packet``)::

    <out-root>/20181130/user10/user10-1-1-1-1.mat

Each file holds one variable ``csi_data_all``, a complex128 array of shape (6, T, 90):
receivers 1-6, T packets, and 90 = 3 receive antennas x 30 subcarriers, antenna-major
(columns 0-29 are antenna A, 30-59 antenna B, 60-89 antenna C).  The values are the scaled
CSI of the Linux 802.11n CSI Tool (``get_scaled_csi``, units of sqrt(SNR)) of the single
transmit stream, after the receive-antenna permutation reported by the NIC has been undone.

The conversion reproduces the MATLAB pipeline used for the paper (``read_bf_file`` ->
``get_scaled_csi`` -> ``csi_get_all`` of the CSI Tool, then stacking the six receivers):

* Only beamforming-feedback records (code 0xBB) are read; other records are skipped.
* T is the number of records of receiver 1.  Receivers with more records are truncated to
  T packets, receivers with fewer records are zero-padded at the end.  The one exception
  is folder 20181130/user5, whose files in the paper were cut to the shortest receiver
  (T = smallest record count, no padding); the tool does the same there.
* A packet whose CSI matrix is not 1 x 3 (e.g. a different number of transmit streams or
  receive antennas) is stored as a row of zeros, as in ``csi_get_all``.
* A log that ends inside a record (an incomplete download) keeps its complete records;
  the instance is converted and reported with a warning, so that it can be re-downloaded.

For the four dates of the paper, the output matches the files used in the paper up to
floating-point round-off (relative difference below 1e-15, from MATLAB's power function)
in all but three instances, whose files in the paper cannot be rebuilt from the logs:
user6-3-1-1-5 (20181209, receiver 5 duplicates receiver 6), user7-2-2-3-1 (20181211,
receiver 4) and user7-2-2-3-5 (20181211, which duplicates user7-2-2-3-4).

Skipped: instances for which any of the six receiver logs is missing (they cannot form a
(6, T, 90) array), and receiver logs with malformed records (the CSI Tool rejects them).
Each skipped instance is reported on standard output.  Existing output files are kept unless
``--overwrite`` is given.

Usage::

    python tools/convert_widar_raw.py --raw-root <Widar3.0>/CSI --out-root data/widar3/packet --workers 8
"""

import argparse
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, Iterable, Iterator, List, Optional, Tuple

import numpy as np
from scipy.io import savemat

NUM_RECEIVERS = 6
NUM_SUBCARRIERS = 30
BFEE_CODE = 187  # 0xBB: beamforming feedback record of the Intel 5300 CSI Tool
HEADER_BYTES = 20  # fixed part of a beamforming record before the CSI payload

# Folders whose instances were cut to the shortest receiver instead of receiver 1 when the
# data used in the paper was prepared; kept so that the converted files match it exactly.
SHORTEST_FOLDERS = {("20181130", "user5")}

_RAW_NAME = re.compile(r"^(?P<stem>user\d+-\d+-\d+-\d+-\d+)-r(?P<rx>\d+)\.dat$")


class MalformedLog(ValueError):
    """Raised when a record's CSI payload length disagrees with its antenna counts."""


def _dbinv(x: np.ndarray) -> np.ndarray:
    """Decibels to linear power."""
    return np.power(10.0, x / 10.0)


def _bfee_records(data: bytes) -> Tuple[List[int], bool]:
    """Locate the beamforming records of a CSI Tool log.

    Returns the byte offsets of the record bodies (after the 3-byte size/code header) and
    whether the log is complete (``False`` if it ends inside a record).
    """
    n = len(data)
    offsets = []
    cur = 0
    while cur < n - 3:
        field_len = (data[cur] << 8) | data[cur + 1]  # big-endian uint16
        code = data[cur + 2]
        cur += 3
        if code == BFEE_CODE:
            if cur + field_len - 1 > n:
                return offsets, False
            offsets.append(cur)
        cur += field_len - 1
    return offsets, True


def _unpack_csi(payload: np.ndarray, nrx: int, ntx: int) -> np.ndarray:
    """Unpack the 8-bit signed CSI entries of many records with the same antenna counts.

    ``payload`` is (N, L) uint8, starting at the first payload byte.  Entries are stored
    per subcarrier, after a 3-bit gap, as consecutive 16-bit (real, imaginary) pairs with
    the transmit index varying fastest.  Returns (N, Ntx, Nrx, 30) complex128.
    """
    nn = nrx * ntx
    sc = np.arange(NUM_SUBCARRIERS)[:, None]
    pair = np.arange(nn)[None, :]
    bit = 3 * (sc + 1) + 16 * (sc * nn + pair)  # bit offset of each real part, (30, nn)
    byte = (bit // 8).ravel()
    shift = (bit % 8).ravel().astype(np.uint16)
    p = payload.astype(np.uint16)

    def take(k: np.ndarray) -> np.ndarray:
        v = ((p[:, k] >> shift) | (p[:, k + 1] << (8 - shift))) & 0xFF
        return v.astype(np.uint8).view(np.int8).astype(np.float64)

    re_, im_ = take(byte), take(byte + 1)
    csi = (re_ + 1j * im_).reshape(-1, NUM_SUBCARRIERS, nrx, ntx)  # j = rx * Ntx + tx
    return csi.transpose(0, 3, 2, 1)


def _apply_perm(csi: np.ndarray, perm: np.ndarray, nrx: int) -> np.ndarray:
    """Undo the receive-antenna permutation as ``read_bf_file`` does.

    ``csi(:, perm(1:Nrx), :) = csi(:, 1:Nrx, :)`` in MATLAB; applied only when the
    permutation entries sum to 1, 3 or 6 for 1, 2 or 3 antennas.  May return more than
    Nrx antenna columns for a degenerate permutation (MATLAB grows the array).
    """
    if nrx == 1 or perm[:nrx].sum() != (1, 3, 6)[nrx - 1]:
        return csi
    width = max(csi.shape[1], int(perm[:nrx].max()))
    out = np.zeros((csi.shape[0], width, NUM_SUBCARRIERS), dtype=csi.dtype)
    out[:, : csi.shape[1]] = csi
    for k in range(nrx):  # sequential assignment: a repeated target keeps the last source
        out[:, perm[k] - 1] = csi[:, k]
    return out


def read_csi_log(path: str) -> Tuple[np.ndarray, bool]:
    """Read one receiver log and return its CSI rows, (rows, 90) complex128.

    Equivalent to ``csi_get_all`` of the CSI Tool: scaled CSI of each beamforming record,
    antenna-major, with zero rows for records that do not hold a 1 x 3 CSI matrix.  Also
    returns whether the log is complete; of a truncated log only the complete records are
    returned.
    """
    with open(path, "rb") as f:
        data = f.read()
    offsets, complete = _bfee_records(data)
    rows = np.zeros((len(offsets), 3 * NUM_SUBCARRIERS), dtype=np.complex128)
    if not offsets:
        return rows, complete
    buf = np.frombuffer(data, dtype=np.uint8)
    off = np.asarray(offsets)
    hdr = buf[off[:, None] + np.arange(HEADER_BYTES)].astype(np.int64)
    nrx, ntx = hdr[:, 8], hdr[:, 9]
    rssi = hdr[:, 10:13].astype(np.float64)
    noise = hdr[:, 13].astype(np.uint8).view(np.int8).astype(np.float64)
    agc = hdr[:, 14].astype(np.float64)
    sel = hdr[:, 15]
    perm = np.stack([(sel & 3) + 1, ((sel >> 2) & 3) + 1, ((sel >> 4) & 3) + 1], axis=1)
    length = hdr[:, 16] | (hdr[:, 17] << 8)
    calc_len = (30 * (nrx * ntx * 16 + 3) + 7) // 8
    if np.any(length != calc_len):
        raise MalformedLog(f"{os.path.basename(path)}: wrong beamforming matrix size")

    # Received signal strength (dBm) from the per-antenna RSSI, as get_total_rss.  The
    # +300/-300 is how MATLAB's db(x, 'pow') rounds; it is kept so that the values match.
    with np.errstate(divide="ignore", invalid="ignore"):
        rssi_mag = np.zeros(len(off))
        for a in range(3):
            rssi_mag = rssi_mag + np.where(rssi[:, a] != 0, _dbinv(rssi[:, a]), 0.0)
        total_rss = ((10.0 * np.log10(rssi_mag) + 300.0) - 300.0) - 44.0 - agc
    noise_db = np.where(noise == -127, -92.0, noise)  # -127: noise not reported (monitor mode)

    for r, t in sorted(set(zip(nrx.tolist(), ntx.tolist()))):
        idx = np.nonzero((nrx == r) & (ntx == t))[0]
        need = HEADER_BYTES + (30 * (r * t * 16 + 3) + 7) // 8 + 1
        payload = buf[np.minimum(off[idx, None] + HEADER_BYTES + np.arange(need - HEADER_BYTES),
                                 len(buf) - 1)]
        csi = _unpack_csi(payload, r, t)  # (N, Ntx, Nrx, 30)
        for g in _perm_groups(perm[idx], r):
            rec = idx[g]
            c = csi[g]
            if r > 1:
                c = np.stack([_apply_perm(c[:, tx], perm[rec[0]], r) for tx in range(t)], axis=1)
            rows[rec] = _scaled_rows(c, rssi_mag[rec], total_rss[rec], noise_db[rec], r, t)
    return rows, complete


def _perm_groups(perm: np.ndarray, nrx: int) -> List[np.ndarray]:
    """Group records that share the same antenna permutation."""
    if nrx == 1:
        return [np.arange(len(perm))]
    key = perm[:, :nrx] @ (4 ** np.arange(nrx))
    return [np.nonzero(key == k)[0] for k in np.unique(key)]


def _scaled_rows(csi: np.ndarray, rssi_mag: np.ndarray, total_rss: np.ndarray,
                 noise_db: np.ndarray, nrx: int, ntx: int) -> np.ndarray:
    """Scale CSI to sqrt(SNR) units (``get_scaled_csi``) and flatten it as ``csi_get_all``.

    ``csi`` is (N, Ntx, A, 30) with A >= Nrx antenna columns.  Returns (N, 90); rows whose
    CSI matrix does not squeeze to 3 x 30 are zero.
    """
    n = csi.shape[0]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        csi_pwr = (csi.real ** 2 + csi.imag ** 2).reshape(n, -1).sum(axis=1)
        rssi_pwr = _dbinv(total_rss)
        scale = rssi_pwr / (csi_pwr / 30.0)
        thermal_noise_pwr = _dbinv(noise_db)
        quant_error_pwr = scale * (nrx * ntx)
        total_noise_pwr = thermal_noise_pwr + quant_error_pwr
        factor = np.sqrt(scale / total_noise_pwr)
        if ntx == 2:
            factor_extra = np.sqrt(2.0)
        elif ntx == 3:
            factor_extra = np.sqrt(_dbinv(4.5))
        else:
            factor_extra = None
    # MATLAB squeeze drops singleton dimensions; csi_get_all needs a 30 x 3 matrix after
    # the transpose, i.e. exactly one of (Ntx, antennas) equal to 1 and the other equal to 3.
    dims = [d for d in csi.shape[1:3] if d != 1]
    out = np.zeros((n, 3 * NUM_SUBCARRIERS), dtype=np.complex128)
    if len(dims) != 1 or dims[0] < 3:
        return out
    mat = csi.reshape(n, dims[0], NUM_SUBCARRIERS)[:, :3]  # first three antennas / streams
    f = factor[:, None, None]
    re_, im_ = mat.real * f, mat.imag * f
    if factor_extra is not None:
        re_, im_ = re_ * factor_extra, im_ * factor_extra
    out.real = re_.reshape(n, -1)
    out.imag = im_.reshape(n, -1)
    return out


def stack_receivers(rows: List[np.ndarray], shortest: bool = False) -> np.ndarray:
    """Stack the CSI rows of the six receivers into a (6, T, 90) array.

    T is the packet count of receiver 1 (longer receivers are truncated, shorter ones
    zero-padded at the end), or the smallest packet count if ``shortest`` is set.
    """
    t = min(r.shape[0] for r in rows) if shortest else rows[0].shape[0]
    csi = np.zeros((len(rows), t, 3 * NUM_SUBCARRIERS), dtype=np.complex128)
    for rx, r in enumerate(rows):
        k = min(t, r.shape[0])
        csi[rx, :k] = r[:k]
    return csi


def convert_instance(raw_dir: str, stem: str, out_path: str, compress: bool = True,
                     shortest: bool = False) -> Tuple[bool, Optional[str]]:
    """Convert one gesture instance.

    Returns whether the output file was written and a message for the user (reason for a
    skip, or a warning about a truncated log), or ``None``.
    """
    paths = [os.path.join(raw_dir, f"{stem}-r{rx}.dat") for rx in range(1, NUM_RECEIVERS + 1)]
    missing = [p for p in paths if not os.path.isfile(p)]
    if missing:
        return False, "missing " + ", ".join(os.path.basename(p) for p in missing)
    try:
        logs = [read_csi_log(p) for p in paths]
    except MalformedLog as err:
        return False, str(err)
    csi = stack_receivers([rows for rows, _ in logs], shortest)
    truncated = [os.path.basename(p) for p, (_, complete) in zip(paths, logs) if not complete]
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tmp = out_path + ".tmp"
    with open(tmp, "wb") as f:
        savemat(f, {"csi_data_all": csi}, do_compression=compress)
    os.replace(tmp, out_path)
    if truncated:
        return True, "log ends inside a record, kept the complete records: " + ", ".join(truncated)
    return True, None


def uses_shortest(rel_dir: str) -> bool:
    """Whether the instances of a ``<date>/<user>`` folder are cut to the shortest receiver."""
    parts = os.path.normpath(rel_dir).split(os.sep)
    return tuple(parts[-2:]) in SHORTEST_FOLDERS


def find_instances(raw_root: str) -> Dict[Tuple[str, str], List[int]]:
    """Map (relative folder, instance stem) to the receiver numbers found below ``raw_root``."""
    found: Dict[Tuple[str, str], List[int]] = {}
    for top, _, files in os.walk(raw_root, followlinks=True):
        rel = os.path.relpath(top, raw_root)
        for name in files:
            m = _RAW_NAME.match(name)
            if m:
                found.setdefault((rel, m.group("stem")), []).append(int(m.group("rx")))
    return found


def _job(args: Tuple[str, str, str, bool, bool]) -> Tuple[str, bool, Optional[str]]:
    raw_dir, stem, out_path, compress, shortest = args
    return (out_path,) + convert_instance(raw_dir, stem, out_path, compress, shortest)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-root", required=True,
                        help="unpacked Widar 3.0 CSI folder (<date>/<user>/userN-...-rK.dat)")
    parser.add_argument("--out-root", default="data/widar3/packet",
                        help="output folder for <date>/<user>/userN-a-b-c-d.mat")
    parser.add_argument("--workers", type=int, default=1, help="number of worker processes")
    parser.add_argument("--overwrite", action="store_true", help="re-create existing output files")
    parser.add_argument("--no-compression", action="store_true",
                        help="write uncompressed .mat files (about 10x faster, about 5%% larger)")
    args = parser.parse_args(argv)

    instances = find_instances(args.raw_root)
    jobs = []
    for (rel, stem) in sorted(instances):
        out_path = os.path.normpath(os.path.join(args.out_root, rel, stem + ".mat"))
        if args.overwrite or not os.path.isfile(out_path):
            jobs.append((os.path.join(args.raw_root, rel), stem, out_path,
                         not args.no_compression, uses_shortest(rel)))
    print(f"{len(instances)} instances found, {len(jobs)} to convert")

    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = list(_progress(pool.map(_job, jobs, chunksize=8), len(jobs)))
    else:
        results = list(_progress(map(_job, jobs), len(jobs)))
    skipped = 0
    for out_path, written, msg in results:
        if not written:
            skipped += 1
            print(f"skipped {out_path}: {msg}")
        elif msg:
            print(f"warning {out_path}: {msg}")
    print(f"done: {len(jobs) - skipped} written, {skipped} skipped")
    return 0


def _progress(results: Iterable, total: int) -> Iterator:
    """Pass results through, printing a progress line every 500 instances."""
    for i, r in enumerate(results, 1):
        if i % 500 == 0 or i == total:
            print(f"[{i}/{total}]", flush=True)
        yield r


if __name__ == "__main__":
    sys.exit(main())
