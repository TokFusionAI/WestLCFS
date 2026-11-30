"""Fetch GMAG_POSLPA (the LPA / antenna-limiter position GMAG reads from the
PLC) from WEST tsbase into one HDF5 file, one group per shot.

Runs on CEAP (``persee``), where tsbase is reachable through pywed::

    module load IMAS/3.42.2-5.4.3-python-3.11-hdf5-1.12.0.par-gcc-13.2.0
    PYTHONPATH=/Applications/contrib/pywed python tools/fetch_gmag_poslpa.py OUT.h5 < shots.txt

Shots are read from stdin, one per line. Per shot, ``<shot>/time`` (s, GMAG
time base) and ``<shot>/poslpa`` (m, channel 0), plus ``<shot>/pcs_ref`` and
``<shot>/ref_voltage`` (channels 1 and 2). A shot whose read fails gets an
``error`` attribute instead.
"""
import sys

import h5py
import numpy as np
import pywed


def main(out):
    shots = [int(s) for s in sys.stdin.read().split()]
    kw = dict(compression="gzip", compression_opts=4)
    ok = 0
    with h5py.File(out, "w") as f:
        f.attrs["signal"] = "GMAG_POSLPA"
        f.attrs["units"] = "m (poslpa), s (time)"
        for shot in shots:
            g = f.create_group(str(shot))
            try:
                y, t = (np.asarray(a, np.float64) for a in pywed.tsbase(shot, "GMAG_POSLPA")[:2])
                g.create_dataset("time", data=t[:, 0], **kw)
                g.create_dataset("poslpa", data=y[:, 0].astype(np.float32), **kw)
                g.create_dataset("pcs_ref", data=y[:, 1].astype(np.float32), **kw)
                g.create_dataset("ref_voltage", data=y[:, 2].astype(np.float32), **kw)
                ok += 1
            except Exception as exc:          # noqa: BLE001 -- record and continue
                g.attrs["error"] = str(exc)[:500]
            print(shot, "ok" if "error" not in g.attrs else g.attrs["error"], flush=True)
    print(f"done: {ok}/{len(shots)} shots", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
