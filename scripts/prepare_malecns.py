"""Convert the three MaleCNS v1.0 Feather files into one file for the brain block (blocks/fly_brain.py).

Input (CC BY 4.0, about 1.1 GB in total). Download the three files into ``data/raw/`` from
Janelia FlyEM's public bucket; the address of each is
``https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome/`` + file name:

- ``body-annotations-male-cns-v1.0-minconf-0.5.feather``
- ``body-neurotransmitters-male-cns-v1.0.feather``
- ``connectome-weights-male-cns-v1.0-minconf-0.5.feather``

Writes ``data/malecns_v1.0.npz``:

- neurons = bodies with a ``superclass`` annotation (fragments are left out), in ascending bodyId order
- connections = only rows with neurons at both ends, as CSR by presynaptic neuron (``ptr`` /
  ``post``) with synapse counts (``count``). Signs and the weight per synapse are not decided
  here (they are block parameters)
- annotation columns for selecting neurons (``col_<name>``) and ``consensus_nt``

Needs pandas in addition to requirements.txt (``pip install pandas``). Usage (repository root,
about 1 minute)::

    python scripts/prepare_malecns.py
"""

from __future__ import annotations

import importlib.util
import logging
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from pyarrow import feather, ipc

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "raw"
ANNOT = DATA / "body-annotations-male-cns-v1.0-minconf-0.5.feather"
NT = DATA / "body-neurotransmitters-male-cns-v1.0.feather"
WEIGHTS = DATA / "connectome-weights-male-cns-v1.0-minconf-0.5.feather"
OUT = ROOT / "data" / "malecns_v1.0.npz"
#: Where the three input files are published (followed by the file name)
SOURCE_URL = "https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome/"

#: Annotation columns the block can select neurons by (MaleCNS column names as is)
SELECT_COLUMNS = (
    "superclass", "class", "subclass", "type", "flywireType", "hemibrainType", "mancType",
    "instance", "somaSide", "rootSide", "entryNerve", "exitNerve", "receptorType",
    "dimorphism", "fruDsx",
)  # fmt: skip

_log = logging.getLogger("prepare_malecns")


def _check() -> None:
    """Stop with a message (not a traceback) when an input file or pandas is missing."""
    missing = [p for p in (ANNOT, NT, WEIGHTS) if not p.is_file()]
    if missing:
        urls = "\n".join(f"  {SOURCE_URL}{p.name}" for p in missing)
        raise SystemExit(f"prepare_malecns: download these files into {DATA} first:\n{urls}")
    if importlib.util.find_spec("pandas") is None:
        raise SystemExit("prepare_malecns: this script needs pandas (pip install pandas)")


def main() -> None:
    """Convert and write the npz."""
    _check()
    t0 = time.perf_counter()
    annot = feather.read_table(ANNOT, columns=["bodyId", *SELECT_COLUMNS])
    annot = annot.filter(pc.is_valid(annot["superclass"]))
    body_ids = annot["bodyId"].to_numpy()
    order = np.argsort(body_ids)
    body_ids = body_ids[order]
    n = len(body_ids)
    _log.info("neurons: %d", n)

    nt = feather.read_table(NT, columns=["body", "consensus_nt"]).to_pandas()
    nt = nt.drop_duplicates("body").set_index("body")["consensus_nt"]
    nt_of = nt.reindex(body_ids).fillna("unknown").astype(str).to_numpy()

    ids_arr = pa.array(body_ids)
    pres, posts, counts = [], [], []
    rows = 0
    with pa.memory_map(str(WEIGHTS)) as src:
        reader = ipc.open_file(src)
        for i in range(reader.num_record_batches):
            b = reader.get_batch(i)
            rows += b.num_rows
            keep = pc.and_(
                pc.is_in(b["body_pre"], value_set=ids_arr),
                pc.is_in(b["body_post"], value_set=ids_arr),
            )
            b = b.filter(keep)
            pres.append(np.searchsorted(body_ids, b["body_pre"].to_numpy()).astype(np.int32))
            posts.append(np.searchsorted(body_ids, b["body_post"].to_numpy()).astype(np.int32))
            counts.append(b["weight"].to_numpy().astype(np.float32))
    pre = np.concatenate(pres)
    post = np.concatenate(posts)
    cnt = np.concatenate(counts)
    _log.info("edges: %d of %d rows, synapses %.0f", len(pre), rows, cnt.sum())

    idx = np.lexsort((post, pre))
    pre, post, cnt = pre[idx], post[idx], cnt[idx]
    ptr = np.zeros(n + 1, dtype=np.int64)
    np.add.at(ptr, pre + 1, 1)
    ptr = np.cumsum(ptr)

    a = annot.take(pa.array(order)).to_pandas()
    cols = {f"col_{c}": a[c].fillna("").astype(str).to_numpy(dtype=str) for c in SELECT_COLUMNS}
    np.savez(
        OUT,
        ptr=ptr,
        post=post,
        count=cnt,
        bodyId=body_ids,
        consensus_nt=nt_of.astype(str),
        source=np.array("male-cns v1.0 (minconf 0.5)"),
        **cols,
    )
    _log.info("wrote %s (%.1f s)", OUT, time.perf_counter() - t0)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
