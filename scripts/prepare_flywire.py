"""Download the FlyWire 783 connectome as used by Shiu et al. (2024) and convert it for FlyBrain.

Downloads (about 135 MB, into ``data/raw/``; nothing is committed to this repository):

- ``Completeness_783.csv`` / ``Connectivity_783.parquet`` from
  https://github.com/philshiu/Drosophila_brain_model (the files the paper's model reads)
- ``Supplemental_file1_neuron_annotations.tsv`` from
  https://github.com/flyconnectome/flywire_annotations (cell types, Schlegel et al. 2024)

Writes ``data/flywire_783.npz`` for ``blocks/fly_brain.py``:

- neurons = the 138,639 rows of ``Completeness_783.csv``, sorted by FlyWire root ID
  (the block's ``bodyId`` column holds the root ID)
- connections = CSR by presynaptic neuron (``ptr`` / ``post``) with synapse counts (``count``)
- ``sign`` = the paper's excitatory (+1) / inhibitory (-1) sign of each presynaptic neuron,
  taken from the ``Excitatory`` column, so the network is the same as the paper's
- annotation columns for selecting neurons (``col_type`` = cell_type, ``col_superclass``,
  ``col_class``, ``col_somaSide`` = L / R / M, ...) and ``consensus_nt`` (= top_nt, for display only)

Usage (repository root)::

    python scripts/prepare_flywire.py
"""

from __future__ import annotations

import hashlib
import logging
import time
import urllib.request
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pcsv
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "flywire_783.npz"

# Pinned versions: the paper's repository at its latest commit (2024-09-14) and annotation release v3.2.0
_SHIU = "https://raw.githubusercontent.com/philshiu/Drosophila_brain_model/91bdd1e7dcf193f3e7ca5a8933497fcef63b7960/"
_ANNOT = "https://raw.githubusercontent.com/flyconnectome/flywire_annotations/v3.2.0/supplemental_files/"
#: (file name, URL, SHA-256 of the version this repository was checked against)
DOWNLOADS = (
    ("Completeness_783.csv", _SHIU + "Completeness_783.csv",
     "bbb847a4cc2caaa7a16349722d220c087317b946d148d4d592d94d250617a311"),
    ("Connectivity_783.parquet", _SHIU + "Connectivity_783.parquet",
     "efeb23fb99098e9c390f6869969b2a121a2ee92c833cfc45ecb2c1d8e1af0347"),
    ("Supplemental_file1_neuron_annotations.tsv", _ANNOT + "Supplemental_file1_neuron_annotations.tsv",
     "b214970b55d2fbe0853bba536fdcb9e28730f4eb7ab06f600491df795da683cd"),
)  # fmt: skip

#: FlyWire annotation column -> FlyBrain column (MaleCNS names where they mean the same thing)
ANNOTATION_COLUMNS = {
    "cell_type": "type",
    "super_class": "superclass",
    "cell_class": "class",
    "cell_sub_class": "subclass",
    "hemibrain_type": "hemibrainType",
    "side": "somaSide",
    "nerve": "nerve",
    "flow": "flow",
}
_SIDE = {"left": "L", "right": "R", "center": "M"}
_CHUNK = 1 << 20
#: seconds without data before a download gives up
_TIMEOUT_S = 60

_log = logging.getLogger("prepare_flywire")


class DownloadError(RuntimeError):
    """A downloaded file is not the version this repository was checked against."""


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(_CHUNK):
            h.update(block)
    return h.hexdigest()


def download() -> None:
    """Download the three source files (skipped when already present with the expected hash)."""
    RAW.mkdir(parents=True, exist_ok=True)
    for name, url, digest in DOWNLOADS:
        path = RAW / name
        if path.is_file() and _sha256(path) == digest:
            _log.info("have %s", name)
            continue
        _log.info("downloading %s", url)
        tmp = path.with_suffix(path.suffix + ".part")
        try:
            with urllib.request.urlopen(url, timeout=_TIMEOUT_S) as resp, tmp.open("wb") as f:
                while block := resp.read(_CHUNK):
                    f.write(block)
            got = _sha256(tmp)
            if got != digest:
                raise DownloadError(
                    f"{name}: SHA-256 {got} differs from the checked version {digest}. "
                    "The upstream file has changed; results may differ from the README."
                )
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def convert() -> None:
    """Build ``data/flywire_783.npz`` from the downloaded files."""
    t0 = time.perf_counter()
    ids = pcsv.read_csv(RAW / "Completeness_783.csv").column(0).to_numpy().astype(np.int64)
    n = len(ids)
    order = np.argsort(ids, kind="stable")
    new_index = np.empty(n, dtype=np.int64)
    new_index[order] = np.arange(n)  # paper's index -> sorted index

    con = pq.read_table(
        RAW / "Connectivity_783.parquet",
        columns=["Presynaptic_Index", "Postsynaptic_Index", "Connectivity", "Excitatory"],
    )
    pre = new_index[con.column(0).to_numpy()]
    post = new_index[con.column(1).to_numpy()]
    count = con.column(2).to_numpy().astype(np.float32)
    excitatory = con.column(3).to_numpy()

    sign = np.zeros(n, dtype=np.int8)
    sign[pre] = excitatory  # one sign per presynaptic neuron in the paper's data
    mixed = np.zeros(n, dtype=bool)
    mixed[pre[sign[pre] != excitatory]] = True
    if mixed.any():
        raise ValueError(f"{int(mixed.sum())} neurons have both signs in Connectivity_783.parquet")
    _log.info("neurons: %d, connections: %d, synapses: %.0f", n, len(pre), count.sum())

    idx = np.lexsort((post, pre))
    pre, post, count = pre[idx], post[idx], count[idx]
    ptr = np.concatenate(([0], np.cumsum(np.bincount(pre, minlength=n)))).astype(np.int64)

    ann = pcsv.read_csv(
        RAW / "Supplemental_file1_neuron_annotations.tsv",
        parse_options=pcsv.ParseOptions(delimiter="\t"),
        convert_options=pcsv.ConvertOptions(
            column_types={"root_id": pa.int64()},
            include_columns=["root_id", "top_nt", *ANNOTATION_COLUMNS],
        ),
    )
    sorted_ids = ids[order]
    pos = pc.index_in(pa.array(sorted_ids), value_set=ann["root_id"]).to_numpy(zero_copy_only=False)
    found = ~np.isnan(pos.astype(float))
    _log.info("annotated: %d / %d", int(found.sum()), n)
    take = pa.array(np.where(found, pos, 0).astype(np.int64))

    def column(name: str) -> np.ndarray:
        values = ann[name].take(take).to_pylist()
        out = np.array(["" if v is None else str(v) for v in values], dtype=str)
        out[~found] = ""
        return out

    cols = {f"col_{dst}": column(src) for src, dst in ANNOTATION_COLUMNS.items()}
    cols["col_somaSide"] = np.array([_SIDE.get(v, "") for v in cols["col_somaSide"]], dtype=str)
    np.savez(
        OUT,
        ptr=ptr,
        post=post.astype(np.int32),
        count=count,
        bodyId=sorted_ids,
        sign=sign,
        consensus_nt=column("top_nt"),
        source=np.array("FlyWire 783 as used by Shiu et al. 2024 (philshiu/Drosophila_brain_model)"),
        **cols,
    )
    _log.info("wrote %s (%.1f s)", OUT, time.perf_counter() - t0)


def main() -> None:
    """Download (if needed) and convert."""
    download()
    convert()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
