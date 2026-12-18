"""A flode user block that runs every neuron of a fly connectome as a LIF neuron.

The data is an npz made by a conversion script in ``scripts/``:

- ``scripts/prepare_flywire.py`` -> ``data/flywire_783.npz`` (FlyWire 783, the connections and signs of Shiu et al. 2024)
- ``scripts/prepare_malecns.py`` -> ``data/malecns_v1.0.npz`` (MaleCNS v1.0, male brain + ventral nerve cord)

If the npz has ``sign`` (+1 / -1 per neuron), that sign is used and ``inhibitory_nt`` /
``neutral_nt`` are ignored (so FlyWire gets the same signs as the paper).

The model uses the equations of Shiu et al. 2024 (Nature, whole-brain LIF on FlyWire); the
constants are parameters::

    dv/dt = (v0 - v + g + I) / t_membrane,   dg/dt = -g / tau_syn
    v > v_threshold fires -> v = v_reset, g = 0; v and g are held for t_refractory, and input
    arriving meanwhile is discarded
    (as the paper's code actually behaves in Brian2; the integration is the exact solution, as
    Brian2's method='linear')
    a spike adds w = synapse count x sign x w_syn to the postsynaptic g after t_delay
    each Poisson input spike adds w_syn x poisson_weight to v (stimulated neurons have no refractory period)

Without ``sign`` in the npz, the sign comes from the presynaptic neuron's ``consensus_nt``
(inhibitory if listed in ``inhibitory_nt``, otherwise excitatory). The time step is ``dt_ms``;
one flode sample (``sample_time``) advances ``sample_time / dt_ms`` steps internally.

Inputs and outputs are ports, one per group of neurons. Groups are selected by annotation
columns (see ``inputs`` / ``outputs`` for the syntax). Neurons within a group are in ascending
bodyId order.

Computation runs on torch (on the GPU if there is one). The connections are loaded on the
first run and reused by later runs with the same settings.
"""

from __future__ import annotations

import functools
import logging
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from flode import Block
from flode.exceptions import BlockSpecError

_logger = logging.getLogger(__name__)

#: Default data file (relative to the parent of this folder)
DEFAULT_DATA_FILE = "data/flywire_783.npz"
#: Array in the npz used as the sign if present (+1 / -1 per neuron)
_SIGN_KEY = "sign"
_BASE_DIR = Path(__file__).resolve().parent.parent
#: Columns that select groups (the conversion script's col_<name> + bodyId + consensus_nt)
_ID_COLUMN = "bodyId"
_NT_COLUMN = "consensus_nt"
_INPUT_MODES = ("rate", "current")
_OUTPUT_MODES = ("rate", "spikes", "voltage", "current")
# Modes selectable per line with "name@mode" (silence = silence during the run, synapse = record "A -> B")
_SILENCE_MODE = "silence"
_SYNAPSE_MODE = "synapse"
_LINE_INPUT_MODES = (*_INPUT_MODES, _SILENCE_MODE)
_LINE_OUTPUT_MODES = (*_OUTPUT_MODES, _SYNAPSE_MODE)
_PATHWAY = "->"
#: A silence input above this value silences its neurons
_SILENCE_ON = 0.5
#: Head of a line, "name@mode" (both optional)
_HEAD_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)?\s*(?:@\s*([A-Za-z_]+))?")
_DEVICES = ("auto", "cuda", "cpu")
_ENGINES = ("auto", "kernel", "torch")
_NEURON_MODELS = ("shiu2024", "adaptive")
# Defaults for neuron_model="adaptive" (experimental, not calibrated)
ADAPTIVE_DEFAULTS = {"adapt_strength": 4.0, "adapt_tau": 100.0, "depression": 0.2, "depression_tau": 200.0}
_MS_PER_S = 1000.0
#: Default of runaway_warning. On FlyWire, sugar input alone makes about 0.2 % (about 360 neurons) fire.
#: On MaleCNS, sugar input spreads to 1.5-3 %, and kicking the loop directly to 5-9 %
DEFAULT_RUNAWAY_FRACTION = 0.01
#: Characters allowed in a group name (it becomes the port name)
_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


# ---------------------------------------------------------------------- data
@dataclass(frozen=True)
class _Annotations:
    """Neuron annotations (for selection), in ascending bodyId order."""

    body_id: npt.NDArray[np.int64]
    columns: dict[str, npt.NDArray[np.str_]]

    @property
    def n(self) -> int:
        return len(self.body_id)


def _resolve(data_file: str) -> Path:
    path = Path(data_file)
    return path if path.is_absolute() else _BASE_DIR / path


def _missing(path: Path) -> BlockSpecError:
    return BlockSpecError(
        f"FlyBrain: data file not found: {path} (run scripts/prepare_flywire.py or scripts/prepare_malecns.py first)"
    )


@functools.lru_cache(maxsize=2)
def _load_annotations(path: str, mtime: float) -> _Annotations:
    """Read the annotations (called on every port recount, so read once per file)."""
    del mtime  # cache key (re-read when the file is rebuilt)
    with np.load(path) as d:
        cols = {k[len("col_") :]: d[k] for k in d.files if k.startswith("col_")}
        cols[_NT_COLUMN] = d[_NT_COLUMN]
        return _Annotations(body_id=d[_ID_COLUMN], columns=cols)


def _annotations(data_file: str) -> _Annotations:
    path = _resolve(data_file)
    if not path.is_file():
        raise _missing(path)
    return _load_annotations(str(path), path.stat().st_mtime)


#: Columns of the search result table (one row per type)
_SEARCH_COLUMNS = ("type", "neurons", "superclass", "class", "consensus_nt")


@dataclass(frozen=True)
class _TypeRow:
    """One type for searching (the values shown, and the text searched)."""

    type: str
    cells: tuple[Any, ...]
    haystack: str  # every annotation value of the type's neurons (lower case, newline-separated)


_type_table_lock = threading.Lock()


@functools.lru_cache(maxsize=2)
def _type_table(path: str, mtime: float) -> tuple[_TypeRow, ...]:
    """Build the per-type search table (slow, so once; callers serialize with the lock)."""
    ann = _load_annotations(path, mtime)
    types = ann.columns["type"].astype(str)
    order = np.argsort(types, kind="stable")
    sorted_types = types[order]
    starts = np.flatnonzero(np.r_[True, sorted_types[1:] != sorted_types[:-1]])
    ends = np.r_[starts[1:], len(order)]
    cols = {k: v.astype(str) for k, v in ann.columns.items()}
    rows = []
    for s, e in zip(starts, ends, strict=True):
        name = str(sorted_types[s])
        if not name:
            continue
        idx = order[s:e]
        cells: list[Any] = [name, int(e - s)]
        for col in _SEARCH_COLUMNS[2:]:
            vals, counts = np.unique(cols[col][idx], return_counts=True)
            cells.append(str(vals[np.argmax(counts)]) or None)
        words = {str(v) for c in cols.values() for v in np.unique(c[idx]) if v}
        rows.append(_TypeRow(type=name, cells=tuple(cells), haystack="\n".join(sorted(words)).lower()))
    return tuple(rows)


def _port_name(type_name: str, taken: set[str]) -> str:
    """Make an unused port name (identifier) from a type name."""
    base = re.sub(r"\W", "_", type_name)
    if not _NAME_RE.fullmatch(base):
        base = f"t_{base}"
    name, k = base, 2
    while name in taken:
        name, k = f"{base}_{k}", k + 1
    return name


def _type_pattern(type_name: str) -> str:
    """A regex matching only this type name (``&`` separates conditions, so it is replaced by any one character)."""
    return re.escape(type_name).replace("\\&", ".")


def _search_row(type_name: str, cells: list[Any], taken: set[str]) -> dict[str, Any]:
    """One search result row (value ``"name: type=TYPE"``; the name does not collide with ``taken``)."""
    name = _port_name(type_name, taken)
    taken.add(name)
    return {"cells": cells, "value": f"{name}: type={_type_pattern(type_name)}"}


# ------------------------------------------------------------- upstream / downstream search
#: Search query "up:TYPE" / "down:TYPE" (the type name matches whole, ignoring case)
_PARTNER_RE = re.compile(r"\s*(up|down)\s*:\s*(\S+)\s*", re.IGNORECASE)
_PARTNER_COLUMNS = ("type", "synapses", "connected", *_SEARCH_COLUMNS[1:])


@functools.lru_cache(maxsize=1)
def _connectome(path: str, mtime: float) -> tuple[npt.NDArray[Any], ...]:
    """Read the connections (ptr, post, count) and type codes into CPU memory for partner search."""
    del mtime
    with np.load(path) as d:
        ptr, post, count = d["ptr"], d["post"], d["count"]
        names, type_code = np.unique(d["col_type"], return_inverse=True)
    return ptr, post, count, names.astype(str), type_code


def _connectome_key(data_file: str) -> tuple[str, float]:
    """Cache key (path, modification time). BlockSpecError if the file is missing."""
    path = _resolve(data_file)
    if not path.is_file():
        raise _missing(path)
    return str(path), path.stat().st_mtime


def _partner_stats(key: tuple[str, float], pattern: re.Pattern[str], direction: str) -> list[tuple[str, int, int]]:
    """Sum up the upstream (up) / downstream (down) types of the types whose name fully matches ``pattern``.

    Returns (type, synapses, connected neurons), most synapses first. Neurons without a type
    are left out, since ``type=`` cannot select them.
    """
    with _type_table_lock:
        ptr, post, count, names, type_code = _connectome(*key)
    hit = [i for i, n in enumerate(names) if n and pattern.fullmatch(n)]
    if not hit:
        return []
    is_target = np.isin(type_code, hit)
    if direction == "down":
        src = np.flatnonzero(is_target)
        edge = np.concatenate([np.arange(ptr[i], ptr[i + 1]) for i in src])
        partner = post[edge]
    else:
        edge = np.flatnonzero(is_target[post])
        partner = np.searchsorted(ptr, edge, side="right") - 1
    k = len(names)
    synapses = np.bincount(type_code[partner], weights=count[edge], minlength=k)
    connected = np.bincount(type_code[np.unique(partner)], minlength=k)
    order = np.argsort(-synapses, kind="stable")
    return [(str(names[c]), int(synapses[c]), int(connected[c])) for c in order if synapses[c] > 0 and names[c]]


def _partner_types(key: tuple[str, float], pattern: str, direction: str) -> list[str]:
    """Names of the upstream / downstream types of the ``pattern`` (regex) types, most synapses first."""
    return [t for t, _, _ in _partner_stats(key, re.compile(pattern), direction)]


def _partner_hits(
    key: tuple[str, float], table: tuple[_TypeRow, ...], direction: str, target: str, limit: int
) -> list[tuple[str, list[Any]]]:
    """Result of ``up:TYPE`` / ``down:TYPE`` in the search box (the type name matches whole, ignoring case).

    Returns (type, table cells) with the columns of ``_PARTNER_COLUMNS``.
    """
    pattern = re.compile(re.escape(target), re.IGNORECASE)
    stats = _partner_stats(key, pattern, direction)
    cells_of = {r.type: r.cells for r in table}
    return [(name, [name, syn, conn, *cells_of[name][1:]]) for name, syn, conn in stats[: limit + 1]]


def _find_types(data_file: str, query: str, limit: int) -> tuple[list[str], list[tuple[str, list[Any]]]]:
    """Search types (shared by the search button and the edit dialog).

    ``up:TYPE`` / ``down:TYPE`` gives the upstream / downstream types, most synapses first.
    Anything else gives the types where some annotation value contains ``query``, ordered
    exact type name, then prefix, then the rest. Returns up to ``limit + 1`` hits (flode then
    shows that there are more).

    Returns:
        (column headers, [(type, cells)]).
    """
    key = _connectome_key(data_file)
    with _type_table_lock:  # build the table (a few seconds) only once
        table = _type_table(*key)
    partner = _PARTNER_RE.fullmatch(query)
    if partner is not None:
        return list(_PARTNER_COLUMNS), _partner_hits(key, table, partner[1].lower(), partner[2], limit)
    q = query.lower()
    hits = [r for r in table if q in r.haystack]
    hits.sort(key=lambda r: (r.type.lower() != q, not r.type.lower().startswith(q), r.type))
    return list(_SEARCH_COLUMNS), [(r.type, list(r.cells)) for r in hits[: limit + 1]]


@dataclass(frozen=True)
class _Group:
    """An input or output group (one port).

    When ``mode`` is ``"synapse"`` (pathway recording), ``pre`` is the sending side and
    ``index`` the receiving side.
    """

    name: str
    selector: str
    index: npt.NDArray[np.int64]
    mode: str
    pre: npt.NDArray[np.int64] | None = None


@dataclass(frozen=True)
class _Lesion:
    """One lesion line. ``post`` None silences the neurons; otherwise cut pre -> post connections."""

    text: str
    pre: npt.NDArray[np.int64]
    post: npt.NDArray[np.int64] | None


def _select(body: str, ann: _Annotations, label: str) -> npt.NDArray[np.int64]:
    """Return the indices of the neurons matching ``"column=regex & column=regex"``.

    A regex must match the whole value (``type=MN9`` is MN9 only, ``type=LB.*`` is every type
    starting with LB). ``bodyId=1,2,3`` lists bodyIds.
    """
    body = body.strip()
    if not body:
        raise BlockSpecError(f"FlyBrain: {label} has no condition")
    mask = np.ones(ann.n, dtype=bool)
    for cond in body.split("&"):
        col, eq, value = cond.partition("=")
        col, value = col.strip(), value.strip()
        if not eq:
            raise BlockSpecError(f"FlyBrain: condition {cond.strip()!r} must be column=value")
        mask &= _match(col, value, ann)
    index = np.nonzero(mask)[0]
    if index.size == 0:
        raise BlockSpecError(f"FlyBrain: {label} ({body}) matches no neuron")
    return index


def _parse_group(text: str, default_name: str, ann: _Annotations, modes: tuple[str, ...], default_mode: str) -> _Group:
    """Parse ``"name@mode: condition"`` (name and mode are optional).

    For outputs, ``"name: condition A -> condition B"`` records the pathway from A to B (mode synapse).
    """
    head, sep, body = text.partition(":")
    if not sep:
        head, body = "", text
    m = _HEAD_RE.fullmatch(head.strip())
    if m is None:
        raise BlockSpecError(f"FlyBrain: {head.strip()!r} must be 'name' or 'name@mode'")
    name = m.group(1) or default_name
    label = f"group {name!r}"
    src, arrow, dst = body.partition(_PATHWAY)
    if arrow:
        if _SYNAPSE_MODE not in modes:
            raise BlockSpecError(f"FlyBrain: {label}: 'A -> B' is for outputs only")
        if m.group(2) not in (None, _SYNAPSE_MODE):
            raise BlockSpecError(f"FlyBrain: {label}: 'A -> B' records synapses (no @mode)")
        pre = _select(src, ann, f"{label} (pre)")
        post = _select(dst, ann, f"{label} (post)")
        return _Group(name=name, selector=body.strip(), index=post, mode=_SYNAPSE_MODE, pre=pre)
    mode = m.group(2) or default_mode
    if mode not in modes or mode == _SYNAPSE_MODE:
        allowed = [x for x in modes if x != _SYNAPSE_MODE]
        raise BlockSpecError(f"FlyBrain: {label}: mode {mode!r} must be one of {allowed}")
    return _Group(name=name, selector=body.strip(), index=_select(body, ann, label), mode=mode)


def _parse_lesion(text: str, ann: _Annotations) -> _Lesion:
    """One lesion line (``"condition"`` = silence / ``"condition A -> condition B"`` = cut connections)."""
    src, arrow, dst = text.partition(_PATHWAY)
    label = f"lesion {text.strip()!r}"
    pre = _select(src, ann, label)
    post = _select(dst, ann, label) if arrow else None
    return _Lesion(text=text.strip(), pre=pre, post=post)


def _match(col: str, value: str, ann: _Annotations) -> npt.NDArray[np.bool_]:
    if col == _ID_COLUMN:
        try:
            ids = [int(v) for v in value.split(",") if v.strip()]
        except ValueError as exc:
            raise BlockSpecError(f"FlyBrain: bodyId must be integers: {value!r}") from exc
        return np.isin(ann.body_id, ids)
    if col not in ann.columns:
        raise BlockSpecError(f"FlyBrain: unknown column {col!r} (one of: {', '.join([_ID_COLUMN, *ann.columns])})")
    try:
        pat = re.compile(value)
    except re.error as exc:
        raise BlockSpecError(f"FlyBrain: bad pattern {value!r}: {exc}") from exc
    values = ann.columns[col]
    # test each distinct value once (167,000 strings, but only tens of thousands of distinct values)
    uniq, inv = np.unique(values, return_inverse=True)
    hit = np.fromiter((pat.fullmatch(u) is not None for u in uniq), dtype=bool, count=len(uniq))
    return hit[inv]


# ------------------------------------------------- inspector table + edit dialog
# flode's (0.69+) block_param_rows. flode calls it with an action:
#   describe = show the current rows as a table / form = the dialog's fields /
#   compose = build one row from the fields / search = search box of a type picker
_INPUTS, _OUTPUTS, _LESION = "inputs", "outputs", "lesion"
_BOTH = "both"
_SIDE_OPTIONS = [
    {"value": _BOTH, "label": "Both"},
    {"value": "L", "label": "Left (L)"},
    {"value": "R", "label": "Right (R)"},
]
#: One term of a condition that lists only type names (``re.escape``d names joined by ``|``)
_ESCAPED_TYPE_RE = re.compile(r"(?:\\.|[A-Za-z0-9_])+")
_UNESCAPE_RE = re.compile(r"\\(.)")
_ERROR_PREFIX = "FlyBrain: "
#: Number of types listed in the table's "neurons" cell (beyond that, "+ n more")
_MAX_LISTED_TYPES = 4


def _line_name(line: str) -> str | None:
    """The name at the head of a line (the name of ``"name@mode: ..."``), or None if not written."""
    head, sep, _ = line.partition(":")
    if not sep:
        return None
    m = _HEAD_RE.fullmatch(head.strip())
    return m[1] if m is not None else None


def _decompose(body: str) -> tuple[list[str], str] | None:
    """Split a condition into (type names, side). None if it cannot be split (e.g. uses columns other than type / somaSide)."""
    types: list[str] | None = None
    side = _BOTH
    for cond in body.split("&"):
        col, eq, value = cond.partition("=")
        col, value = col.strip(), value.strip()
        if not eq:
            return None
        if col == "type" and types is None:
            parts = value.split("|")
            if not all(_ESCAPED_TYPE_RE.fullmatch(p) for p in parts):
                return None
            types = [_UNESCAPE_RE.sub(r"\1", p) for p in parts]
        elif col == "somaSide" and side == _BOTH and value in ("L", "R"):
            side = value
        else:
            return None
    return (types, side) if types else None


def _compose_selector(types: Any, side: Any, what: str) -> str:
    """Build a condition from type names and a side."""
    names = [str(t) for t in (types or []) if str(t).strip()]
    if not names:
        raise BlockSpecError(f"Pick the {what} types")
    selector = "type=" + "|".join(_type_pattern(t) for t in names)
    if side in ("L", "R"):
        selector += f" & somaSide={side}"
    return selector


def _show_selector(body: str) -> str:
    """Text of the table's "neurons" cell (short if it splits into types and side, else the condition)."""
    parts = _decompose(body)
    if parts is None:
        return body.strip()
    types, side = parts
    shown = ", ".join(types[:_MAX_LISTED_TYPES])
    if len(types) > _MAX_LISTED_TYPES:
        shown += f" + {len(types) - _MAX_LISTED_TYPES} more"
    return shown if side == _BOTH else f"{shown} ({side})"


def _message(exc: Exception) -> str:
    return str(exc).removeprefix(_ERROR_PREFIX)


def _modes(param: str) -> list[str]:
    return list(_LINE_INPUT_MODES if param == _INPUTS else _OUTPUT_MODES)


def _default_mode(param: str, params: dict[str, Any]) -> str:
    key, fallback = ("input_mode", "rate") if param == _INPUTS else ("output_mode", "rate")
    mode = str(params.get(key, fallback))
    return mode if mode in _modes(param) else fallback


def _describe_rows(param: str, params: dict[str, Any], rows: list[str]) -> dict[str, Any]:
    """Table: name / mode / neurons / count (lesion: kind / neurons / count)."""
    ann = _annotations(str(params.get("data_file", DEFAULT_DATA_FILE)))
    out: list[dict[str, Any]] = []
    if param == _LESION:
        for line in rows:
            try:
                les = _parse_lesion(line, ann)
            except BlockSpecError as exc:
                out.append({"cells": ["", line, None], "error": _message(exc)})
                continue
            if les.post is None:
                out.append({"cells": ["silence", _show_selector(line), len(les.pre)], "error": None})
            else:
                src, _, dst = line.partition(_PATHWAY)
                shown = f"{_show_selector(src)} → {_show_selector(dst)}"
                out.append({"cells": ["cut", shown, f"{len(les.pre)} → {len(les.post)}"], "error": None})
        return {"columns": ["Kind", "Neurons", "Count"], "rows": out, "ports": None}

    modes = _LINE_INPUT_MODES if param == _INPUTS else _LINE_OUTPUT_MODES
    prefix = "in" if param == _INPUTS else "out"
    names: list[str | None] = []
    for i, line in enumerate(rows):
        try:
            g = _parse_group(line, f"{prefix}{i + 1}", ann, modes, _default_mode(param, params))
        except BlockSpecError as exc:
            names.append(None)
            out.append(
                {
                    "cells": [_line_name(line) or "", "", (line.partition(":")[2] or line).strip(), None],
                    "error": _message(exc),
                }
            )
            continue
        names.append(g.name)
        if g.mode == _SYNAPSE_MODE and g.pre is not None:
            src, _, dst = g.selector.partition(_PATHWAY)
            shown = f"{_show_selector(src)} → {_show_selector(dst)}"
            out.append({"cells": [g.name, "pathway", shown, f"{len(g.pre)} → {len(g.index)}"], "error": None})
        else:
            out.append({"cells": [g.name, g.mode, _show_selector(g.selector), len(g.index)], "error": None})
    # duplicate names (also not allowed across inputs and outputs)
    other = params.get(_OUTPUTS if param == _INPUTS else _INPUTS) or []
    other_names = {_line_name(str(x)) for x in other} - {None}
    for i, name in enumerate(names):
        if name is not None and (names.count(name) > 1 or name in other_names):
            out[i]["error"] = f"Name {name!r} is used by another row"
    return {"columns": ["Name", "Mode", "Neurons", "Count"], "rows": out,
            "ports": "input" if param == _INPUTS else "output"}  # fmt: skip


def _field(key: str, label: str, kind: str, **extra: Any) -> dict[str, Any]:
    return {"key": key, "label": label, "kind": kind, **extra}


def _form(param: str, params: dict[str, Any], row: str | None) -> dict[str, Any]:
    """The dialog's kinds and fields. With ``row``, split it into fields as initial values."""
    side = _field("side", "Side", "choice", options=_SIDE_OPTIONS)
    pathway_fields = [
        _field("from_types", "From types", "pick"), _field("from_side", "From side", "choice", options=_SIDE_OPTIONS),
        _field("to_types", "To types", "pick"), _field("to_side", "To side", "choice", options=_SIDE_OPTIONS),
    ]  # fmt: skip
    if param == _LESION:
        variants = [
            {"id": "silence", "label": "Silence neurons", "fields": [_field("types", "Types", "pick"), side]},
            {"id": "cut", "label": "Cut connections", "fields": pathway_fields},
            {"id": "direct", "label": "Write the condition",
             "fields": [_field("condition", "Condition (A -> B for connections)", "text")]},
        ]  # fmt: skip
        variant, values = "silence", {}
        if row is not None:
            src, arrow, dst = row.partition(_PATHWAY)
            a, b = _decompose(src), _decompose(dst) if arrow else None
            if not arrow and a is not None:
                values = {"types": a[0], "side": a[1]}
            elif arrow and a is not None and b is not None:
                variant = "cut"
                values = {"from_types": a[0], "from_side": a[1], "to_types": b[0], "to_side": b[1]}
            else:
                variant, values = "direct", {"condition": row.strip()}
        return {"variants": variants, "variant": variant, "values": values}

    mode_options = [{"value": m, "label": m} for m in _modes(param)]
    name = _field("name", "Name (empty = from the type name)", "text")
    mode = _field("mode", "Mode", "choice", options=mode_options)
    variants = [{"id": "group", "label": "Group", "fields": [name, mode, _field("types", "Types", "pick"), side]}]
    if param == _OUTPUTS:
        variants.append({"id": "pathway", "label": "Pathway (input sent A → B)", "fields": [name, *pathway_fields]})
    variants.append({"id": "direct", "label": "Write the condition",
                     "fields": [name, mode, _field("condition", "Condition (column=regex & ...)", "text")]})  # fmt: skip
    default = _default_mode(param, params)
    if row is None:
        return {"variants": variants, "variant": "group", "values": {"mode": default}}
    head, sep, body = row.partition(":")
    m = _HEAD_RE.fullmatch(head.strip()) if sep else None
    if m is None:
        return {"variants": variants, "variant": "direct", "values": {"mode": default, "condition": row.strip()}}
    line_name, line_mode = m[1] or "", m[2] or default
    src, arrow, dst = body.partition(_PATHWAY)
    if arrow and param == _OUTPUTS:
        a, b = _decompose(src), _decompose(dst)
        if a is not None and b is not None:
            return {
                "variants": variants,
                "variant": "pathway",
                "values": {"name": line_name, "from_types": a[0], "from_side": a[1], "to_types": b[0], "to_side": b[1]},
            }
    parts = None if arrow else _decompose(body)
    if parts is not None and line_mode in _modes(param):
        return {
            "variants": variants,
            "variant": "group",
            "values": {"name": line_name, "mode": line_mode, "types": parts[0], "side": parts[1]},
        }
    mode_value = line_mode if line_mode in _modes(param) else default
    return {"variants": variants, "variant": "direct",
            "values": {"name": line_name, "mode": mode_value, "condition": body.strip()}}  # fmt: skip


def _compose(
    param: str, params: dict[str, Any], variant: str, values: dict[str, Any], rows: list[str], index: int | None
) -> dict[str, Any]:
    """Build one row from the dialog's fields."""
    if param == _LESION:
        if variant == "silence":
            return {"row": _compose_selector(values.get("types"), values.get("side"), "silenced")}
        if variant == "cut":
            src = _compose_selector(values.get("from_types"), values.get("from_side"), "sending")
            dst = _compose_selector(values.get("to_types"), values.get("to_side"), "receiving")
            return {"row": f"{src} {_PATHWAY} {dst}"}
        condition = str(values.get("condition", "")).strip()
        if not condition:
            raise BlockSpecError("Write a condition")
        return {"row": condition}

    # name: if empty, from the type name, not colliding with other rows (inputs and outputs)
    others = [r for i, r in enumerate(rows) if i != index]
    others += [str(x) for x in params.get(_OUTPUTS if param == _INPUTS else _INPUTS) or []]
    taken = {_line_name(r) for r in others} - {None}
    name = str(values.get("name", "")).strip()
    if name and not _NAME_RE.fullmatch(name):
        raise BlockSpecError(
            f"Name {name!r} must be letters, digits and _, starting with a letter or _ (it becomes a port name)"
        )
    if name in taken:
        raise BlockSpecError(f"Name {name!r} is used by another row")
    if variant == "pathway":
        src = _compose_selector(values.get("from_types"), values.get("from_side"), "sending")
        dst = _compose_selector(values.get("to_types"), values.get("to_side"), "receiving")
        if not name:
            first, last = values["from_types"][0], values["to_types"][0]
            name = _port_name(f"{first}_to_{last}", taken)  # type: ignore[arg-type]
        return {"row": f"{name}: {src} {_PATHWAY} {dst}"}
    if variant == "group":
        selector = _compose_selector(values.get("types"), values.get("side"), "group")
        if not name:
            name = _port_name(str(values["types"][0]), taken)
    else:
        selector = str(values.get("condition", "")).strip()
        if not selector:
            raise BlockSpecError("Write a condition")
        if not name:
            prefix = "in" if param == _INPUTS else "out"
            name = _port_name(f"{prefix}{len(others) + 1}", taken)
    mode = str(values.get("mode", ""))
    head = name if mode in ("", _default_mode(param, params)) else f"{name}@{mode}"
    return {"row": f"{head}: {selector}"}


def _row_editor(which: str, action: str, params: dict[str, Any], **kw: Any) -> Any:
    """Entry point of flode's block_param_rows (dispatches on the action).

    ``which`` is inputs / outputs / lesion (flode also passes ``param`` in ``kw``, but each
    method has a fixed target, so it is not used).
    """
    params = dict(params)
    match action:
        case "describe":
            return _describe_rows(which, params, list(kw["rows"]))
        case "form":
            return _form(which, params, kw.get("row"))
        case "compose":
            return _compose(which, params, kw["variant"], dict(kw["values"]), list(kw["rows"]), kw.get("index"))
        case "search":
            data_file = str(params.get("data_file", DEFAULT_DATA_FILE))
            columns, hits = _find_types(data_file, str(kw["query"]), int(kw["limit"]))
            return {"columns": columns, "rows": [{"cells": cells, "value": t} for t, cells in hits]}
        case _:
            return NotImplemented


@functools.lru_cache(maxsize=2)
def _load_network(
    path: str,
    mtime: float,
    w_syn: float,
    inhibitory_nt: tuple[str, ...],
    neutral_nt: tuple[str, ...],
    min_synapses: int,
    device: str,
) -> tuple[Any, Any, Any]:
    """Read the connections, attach weights (mV) and put them on the device (reused for the same settings).

    Connections with fewer than ``min_synapses`` synapses are dropped. The sign comes from the
    presynaptic neuron's neurotransmitter: -1 for ``inhibitory_nt``, 0 for ``neutral_nt``
    (passes nothing downstream), +1 otherwise. If the npz has ``sign``, that is used instead
    (the neurotransmitter parameters are ignored).
    """
    import torch

    del mtime
    with np.load(path) as d:
        ptr, post, count, nt = d["ptr"], d["post"], d["count"], d[_NT_COLUMN]
        given = d[_SIGN_KEY] if _SIGN_KEY in d.files else None
    if given is not None:
        sign = given.astype(np.float32)
    else:
        sign = np.where(np.isin(nt, inhibitory_nt), -1.0, 1.0).astype(np.float32)
        sign[np.isin(nt, neutral_nt)] = 0.0
    pre = np.repeat(np.arange(len(ptr) - 1), np.diff(ptr))
    keep = count >= min_synapses
    if not keep.all():
        pre, post, count = pre[keep], post[keep], count[keep]
        ptr = np.concatenate(([0], np.cumsum(np.bincount(pre, minlength=len(ptr) - 1))))
    weight = count * sign[pre] * np.float32(w_syn)
    dev = torch.device(device)
    return (
        torch.as_tensor(ptr, dtype=torch.int64, device=dev),
        torch.as_tensor(post, dtype=torch.int64, device=dev),
        torch.as_tensor(weight, dtype=torch.float32, device=dev),
    )


# ---------------------------------------------------------------------- LIF network
def _g_coefficient(dt: float, t_membrane: float, tau_syn: float) -> float:
    """Coefficient of g's contribution to v over one step (exact, with g decaying within the step).

    Solving dv/dt = (v0 - v + g) / t_membrane, dg/dt = -g / tau_syn over dt, the part of the
    change in v proportional to g is ``g x tau_syn / (tau_syn - t_membrane) x (a_g - a_v)``
    (as Brian2's method='linear'). When the two time constants are equal, the limit is
    ``dt / t_membrane x a_v``.
    """
    a_v = np.exp(-dt / t_membrane)
    if np.isclose(tau_syn, t_membrane):
        return float(dt / t_membrane * a_v)
    a_g = np.exp(-dt / tau_syn)
    return float(tau_syn / (tau_syn - t_membrane) * (a_g - a_v))


@dataclass(frozen=True)
class LifParams:
    """LIF constants (ms / mV). The defaults are the values of Shiu et al."""

    v0: float = -52.0
    v_reset: float = -52.0
    v_threshold: float = -45.0
    t_membrane: float = 20.0
    tau_syn: float = 5.0
    t_refractory: float = 2.2
    t_delay: float = 1.8
    dt_ms: float = 0.1
    # used only by "adaptive" (0 = same as Shiu et al.)
    adapt_strength: float = 0.0  # adaptation potential added per spike [mV] (lowers the membrane drive)
    adapt_tau: float = 100.0  # recovery time constant of the adaptation [ms]
    depression: float = 0.0  # fraction of the synaptic resource used per spike (0..1)
    depression_tau: float = 200.0  # recovery time constant of the synaptic resource [ms]


class LifNetwork:
    """LIF network with CSR connections by presynaptic neuron (delivers only the spiking neurons' edges)."""

    def __init__(self, ptr: Any, post: Any, weight: Any, params: LifParams, seed: int) -> None:
        import torch

        self._torch = torch
        self.p = params
        self.ptr, self.post, self.weight = ptr, post, weight
        self._own_weight = False  # True = weight already copied (cut may modify it)
        self.device = ptr.device
        self.n = len(ptr) - 1
        self.deg = ptr[1:] - ptr[:-1]
        self.a_v = float(np.exp(-params.dt_ms / params.t_membrane))
        self.a_g = float(np.exp(-params.dt_ms / params.tau_syn))
        self.c_g = _g_coefficient(params.dt_ms, params.t_membrane, params.tau_syn)
        self.rfc_steps = round(params.t_refractory / params.dt_ms)
        self.dly_steps = max(1, round(params.t_delay / params.dt_ms))
        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(seed)
        dev, n = self.device, self.n
        self.v = torch.full((n,), params.v0, device=dev)
        self.g = torch.zeros(n, device=dev)
        self.current = torch.zeros(n, device=dev)
        # steps left in the refractory period; while >= 0, arriving input is discarded (negative if never fired)
        self.refr = torch.full((n,), -1, dtype=torch.int32, device=dev)
        # refractory steps per neuron (0 for Poisson-stimulated neurons, as in Shiu et al.)
        self.rfc = torch.full((n,), self.rfc_steps, dtype=torch.int32, device=dev)
        # spike-frequency adaptation (a is added per spike and subtracted from the membrane drive)
        self.adapt = params.adapt_strength > 0.0
        self.a_a = float(np.exp(-params.dt_ms / params.adapt_tau))
        self.a = torch.zeros(n, device=dev)
        # short-term synaptic depression (resource r per presynaptic neuron; r at the spike scales its output weights)
        self.depress = params.depression > 0.0
        self.a_r = float(np.exp(-params.dt_ms / params.depression_tau))
        self.r = torch.ones(n, device=dev)
        # silenced neurons (membrane held at rest = never fire)
        self.silenced = torch.zeros(n, dtype=torch.bool, device=dev)
        self.any_silenced = False
        empty_i = torch.empty(0, dtype=torch.int64, device=dev)
        empty_f = torch.empty(0, device=dev)
        self.ring = [(empty_i, empty_f) for _ in range(self.dly_steps)]
        self.k = 0

    def _deliver(self, spk: Any, eff: Any) -> None:
        torch = self._torch
        if spk.numel() == 0:
            return
        starts = self.ptr[spk]
        counts = self.deg[spk]
        total = int(counts.sum())
        if total == 0:
            return
        # turn each spiking neuron's edges [start, start + count) into one index array
        offs = torch.repeat_interleave(starts - torch.cumsum(counts, 0) + counts, counts)
        edge = offs + torch.arange(total, device=self.device)
        w = self.weight[edge]
        if self.depress:
            w = w * torch.repeat_interleave(eff, counts)
        self.g.index_add_(0, self.post[edge], w)

    def set_silenced(self, mask: Any) -> None:
        """Set the silenced neurons to ``mask`` (bool, length n)."""
        self.silenced = mask
        self.any_silenced = bool(mask.any())

    def run_sample(self, rate_lines: list[tuple[Any, Any]], amount: float, n_steps: int) -> Any:
        """Advance ``n_steps`` steps and return the spike count per neuron (int32, length n).

        ``rate_lines`` are (index, rate [Hz]) pairs. Each step applies the Poisson input, then advances.
        """
        counts = self._torch.zeros(self.n, dtype=self._torch.int32, device=self.device)
        for _ in range(n_steps):
            for idx, val in rate_lines:
                self.poisson(idx, val, amount)
            spk = self.step()
            counts[spk] += 1
        return counts

    def edges_between(self, pre: Any, post: Any) -> Any:
        """Return the indices of the connections (edges) from any of ``pre`` to any of ``post``."""
        torch = self._torch
        in_pre = torch.zeros(self.n, dtype=torch.bool, device=self.device)
        in_pre[pre] = True
        in_post = torch.zeros(self.n, dtype=torch.bool, device=self.device)
        in_post[post] = True
        hit = torch.repeat_interleave(in_pre, self.deg) & in_post[self.post]
        return torch.nonzero(hit).squeeze(1)

    def edge_pre(self, edge: Any) -> Any:
        """Presynaptic neuron index of each edge (binary search in the CSR ptr)."""
        return self._torch.searchsorted(self.ptr, edge, right=True) - 1

    def cut(self, pre: Any, post: Any) -> tuple[int, float]:
        """Set the weights of the ``pre`` -> ``post`` connections to 0; return (connections cut, their total |weight|).

        The connection data is shared with other runs, so the weights are copied on the first cut.
        """
        if not self._own_weight:
            self.weight = self.weight.clone()
            self._own_weight = True
        edge = self.edges_between(pre, post)
        removed = float(self.weight[edge].abs().sum())
        self.weight[edge] = 0.0
        return int(edge.numel()), removed

    def no_refractory(self, index: Any) -> None:
        """Set the refractory period of the ``index`` neurons to 0 (Poisson-stimulated neurons)."""
        self.rfc[index] = 0

    def poisson(self, index: Any, rate_hz: Any, amount: float) -> None:
        """Give the ``index`` neurons one step of Poisson input at ``rate_hz``.

        As in Shiu et al., each input spike adds ``amount`` [mV] directly to the membrane potential ``v``.
        """
        p = rate_hz * (self.p.dt_ms / _MS_PER_S)
        hit = self._torch.rand(index.numel(), device=self.device, generator=self.gen) < p
        self.v.index_add_(0, index, hit.float() * amount)

    def step(self) -> Any:
        """Advance one step and return the indices of the neurons that fired in it.

        Matches Shiu et al. (model.py in Brian2): v and g are held during the refractory period /
        the threshold is ``v > v_threshold`` / a spike sets v = v_reset and g = 0.

        Adaptation (``adapt_strength`` > 0) and short-term depression (``depression`` > 0) are
        additions to these equations and are skipped when 0::

            dv/dt = (v0 - v + g - a + I) / t_membrane,  da/dt = -a / adapt_tau,  a spike adds adapt_strength to a
            dr/dt = (1 - r) / depression_tau,  a spike scales its output weights by r, then r -= depression x r
        """
        p = self.p
        torch = self._torch
        slot = self.k % self.dly_steps
        self._deliver(*self.ring[slot])
        # Input arriving during the refractory period has no effect (how the paper's code actually
        # behaves in Brian2). Input delivered here is used in this step's update. Brian2 uses
        # arriving input in the next step, so the discarding window is "rfc + 1 steps from the
        # step after the spike" (while refr = rfc .. 0).
        # Even with rfc = 0 (Poisson-stimulated neurons), the one step right after a spike is
        # discarded: in Brian2, the reset (g = 0) that follows clears input arriving in the spike's step
        self.g = torch.where(self.refr >= 0, 0.0, self.g)
        active = self.refr <= 0
        drive = self.current
        if self.adapt:
            drive = drive - self.a
            self.a *= self.a_a
        if self.depress:
            self.r = 1.0 - (1.0 - self.r) * self.a_r
        # g decays within the step too (exact coefficient, as Brian2's method='linear')
        v_new = p.v0 + (self.v - p.v0) * self.a_v + self.g * self.c_g + drive * (1.0 - self.a_v)
        self.v = torch.where(active, v_new, self.v)
        self.g = torch.where(active, self.g * self.a_g, self.g)
        if self.any_silenced:
            self.v = torch.where(self.silenced, p.v0, self.v)
        self.refr = torch.clamp_min(self.refr - 1, -1)  # stays -1 if the neuron has not fired
        spk = torch.nonzero(self.v > p.v_threshold).squeeze(1)
        eff = self.r[spk] if self.depress else spk.new_empty(0, dtype=self.r.dtype)
        if spk.numel():
            self.v[spk] = p.v_reset
            self.g[spk] = 0.0
            self.refr[spk] = self.rfc[spk]
            if self.adapt:
                self.a[spk] += p.adapt_strength
            if self.depress:
                self.r[spk] -= p.depression * eff
        self.ring[slot] = (spk, eff)
        self.k += 1
        return spk


# ------------------------------------------------------- fast engine (custom CuPy kernels)
_KERNEL_SOURCE = r"""
__device__ __forceinline__ unsigned long long mix64(unsigned long long x) {
    // splitmix64 finalizer (mixes all bits well)
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ float uniform01(unsigned long long seed, long long k, int i) {
    // Mix (seed, step), then add the neuron index and mix again (stateless random numbers).
    // A single-stage XOR leaves neurons of the same step correlated
    unsigned long long x = mix64(mix64(seed + (unsigned long long)k) + (unsigned long long)i);
    return (float)(x >> 40) * (1.0f / 16777216.0f);
}

// Deliver the spikes in delay ring slot ring[slot] to the postsynaptic g (one spike = one warp)
extern "C" __global__ void deliver(
    const long long* ptr, const long long* post, const float* w,
    const int* ring_idx, const float* ring_eff, const int* ring_cnt, float* g,
    const long long* k0, int j, int D, int n, int use_eff)
{
    int slot = (int)((k0[0] + j) % D);
    int cnt = ring_cnt[slot];
    const int* idx = ring_idx + (size_t)slot * n;
    const float* eff = ring_eff + (size_t)slot * n;
    int lane = threadIdx.x & 31;
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int nwarps = (gridDim.x * blockDim.x) >> 5;
    for (int s = warp; s < cnt; s += nwarps) {
        int i = idx[s];
        float e = use_eff ? eff[s] : 1.0f;
        for (long long q = ptr[i] + lane; q < ptr[i + 1]; q += 32)
            atomicAdd(&g[post[q]], w[q] * e);
    }
}

extern "C" __global__ void clear_slot(int* ring_cnt, const long long* k0, int j, int D) {
    ring_cnt[(int)((k0[0] + j) % D)] = 0;
}

extern "C" __global__ void advance(long long* k0, int n_steps) { k0[0] += n_steps; }

// Advance the neurons one step (same equations as LifNetwork.step + poisson)
extern "C" __global__ void update(
    float* v, float* g, int* refr, const int* rfc, const float* current, const float* rate,
    const bool* silenced, float* a, float* r,
    int* ring_idx, float* ring_eff, int* ring_cnt, int* counts,
    const long long* k0, int j, int D, int n, unsigned long long seed,
    float p_scale, float amount, float v0, float v_reset, float v_th, float a_v, float a_g, float c_g,
    int adapt, float a_a, float adapt_strength, int depress, float a_r, float depression)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    long long k = k0[0] + j;
    int slot = (int)(k % D);
    float vi = v[i];
    float rt = rate[i];
    if (rt > 0.0f && uniform01(seed, k, i) < rt * p_scale) vi += amount;
    int rf = refr[i];
    float gi = rf >= 0 ? 0.0f : g[i];  // input arriving during the refractory period has no effect (see LifNetwork.step)
    float drive = current[i];
    float ai = 0.0f;
    if (adapt) { ai = a[i]; drive -= ai; ai *= a_a; }
    float ri = 1.0f;
    if (depress) ri = 1.0f - (1.0f - r[i]) * a_r;
    if (rf <= 0) {
        vi = v0 + (vi - v0) * a_v + gi * c_g + drive * (1.0f - a_v);
        gi *= a_g;
    }
    if (silenced[i]) vi = v0;
    if (rf >= 0) rf -= 1;  // stays -1 if the neuron has not fired
    if (vi > v_th) {
        vi = v_reset;
        gi = 0.0f;
        rf = rfc[i];
        if (adapt) ai += adapt_strength;
        int s = atomicAdd(&ring_cnt[slot], 1);
        ring_idx[(size_t)slot * n + s] = i;
        if (depress) { ring_eff[(size_t)slot * n + s] = ri; ri -= depression * ri; }
        counts[i] += 1;
    }
    v[i] = vi; g[i] = gi; refr[i] = rf;
    if (adapt) a[i] = ai;
    if (depress) r[i] = ri;
}
"""
#: Launch size of deliver (fixed regardless of the spike count; one spike = one warp, looping if needed)
_DELIVER_BLOCKS = 256
_THREADS = 256


@functools.lru_cache(maxsize=1)
def _kernels() -> dict[str, Any]:
    """Compile the GPU kernels with CuPy (once). ImportError without CuPy."""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # notice about a missing CUDA_PATH (NVRTC ships in the wheel)
        import cupy as cp
    module = cp.RawModule(code=_KERNEL_SOURCE, options=("-std=c++14",))
    names = ("deliver", "clear_slot", "advance", "update")
    kernels = {name: module.get_function(name) for name in names}
    kernels["cp"] = cp
    return kernels


def kernel_engine_available() -> bool:
    """Whether the fast engine (CuPy + CUDA) can be used."""
    try:
        import torch

        if not torch.cuda.is_available():
            return False
        _kernels()
    except Exception:
        _logger.debug("kernel engine unavailable", exc_info=True)
        return False
    return True


class KernelLifNetwork(LifNetwork):
    """The equations of LifNetwork, advanced by three custom GPU kernels per step (fast engine).

    The launches of one sample (n_steps steps) are captured in a CUDA Graph and run with one
    launch. There is no CPU synchronization in between (spike counts stay on the GPU). Random
    numbers are derived from (seed, step, neuron), so individual spikes differ from the torch
    engine (the statistics are the same).
    """

    def __init__(self, ptr: Any, post: Any, weight: Any, params: LifParams, seed: int) -> None:
        super().__init__(ptr, post, weight, params, seed)
        torch = self._torch
        k = _kernels()
        self._k = k
        self._cp = k["cp"]
        dev, n, d = self.device, self.n, self.dly_steps
        self.rate = torch.zeros(n, device=dev)
        self.counts = torch.zeros(n, dtype=torch.int32, device=dev)
        self.ring_idx = torch.zeros(d * n, dtype=torch.int32, device=dev)
        self.ring_eff = torch.zeros(d * n, device=dev)
        self.ring_cnt = torch.zeros(d, dtype=torch.int32, device=dev)
        self.k0 = torch.zeros(1, dtype=torch.int64, device=dev)
        self.silenced = torch.zeros(n, dtype=torch.bool, device=dev)
        self._seed = (int(seed) * 0x2545F4914F6CDD1D) & 0xFFFFFFFFFFFFFFFF  # wrap to 64 bits
        self._graph: Any = None
        self._graph_key: tuple[Any, ...] = ()
        self._stream = self._cp.cuda.Stream(non_blocking=True)

    def set_silenced(self, mask: Any) -> None:
        """Set the silenced neurons to ``mask`` (copied in place, since the kernels read the same memory)."""
        self.silenced.copy_(mask)
        self.any_silenced = bool(mask.any())

    def step(self) -> Any:  # pragma: no cover - not used by the fast engine
        raise NotImplementedError("KernelLifNetwork advances with run_sample()")

    def _view(self, t: Any) -> Any:
        return self._cp.from_dlpack(t)

    def _build_graph(self, n_steps: int, amount: float) -> Any:
        """Capture the launches of n_steps steps in a CUDA Graph."""
        cp, k, p = self._cp, self._k, self.p
        n, d = self.n, self.dly_steps
        i32, f32 = cp.int32, cp.float32
        ptr, post, w = self._view(self.ptr), self._view(self.post), self._view(self.weight)
        v, g, refr, rfc = (self._view(x) for x in (self.v, self.g, self.refr, self.rfc))
        cur, rate, sil = self._view(self.current), self._view(self.rate), self._view(self.silenced)
        a, r = self._view(self.a), self._view(self.r)
        ridx, reff, rcnt = self._view(self.ring_idx), self._view(self.ring_eff), self._view(self.ring_cnt)
        counts, k0 = self._view(self.counts), self._view(self.k0)
        grid = ((n + _THREADS - 1) // _THREADS,)
        p_scale = p.dt_ms / _MS_PER_S
        with self._stream:
            self._stream.begin_capture()
            for j in range(n_steps):
                k["deliver"](
                    (_DELIVER_BLOCKS,), (_THREADS,),
                    (ptr, post, w, ridx, reff, rcnt, g, k0, i32(j), i32(d), i32(n), i32(self.depress)),
                )  # fmt: skip
                k["clear_slot"]((1,), (1,), (rcnt, k0, i32(j), i32(d)))
                k["update"](
                    grid, (_THREADS,),
                    (v, g, refr, rfc, cur, rate, sil, a, r, ridx, reff, rcnt, counts, k0,
                     i32(j), i32(d), i32(n), cp.uint64(self._seed),
                     f32(p_scale), f32(amount), f32(p.v0), f32(p.v_reset), f32(p.v_threshold),
                     f32(self.a_v), f32(self.a_g), f32(self.c_g), i32(self.adapt), f32(self.a_a),
                     f32(p.adapt_strength), i32(self.depress), f32(self.a_r), f32(p.depression)),
                )  # fmt: skip
            k["advance"]((1,), (1,), (k0, i32(n_steps)))
            return self._stream.end_capture()

    def run_sample(self, rate_lines: list[tuple[Any, Any]], amount: float, n_steps: int) -> Any:
        """Advance ``n_steps`` steps with one CUDA Graph launch and return the spike counts."""
        torch = self._torch
        key = (n_steps, amount, self.weight.data_ptr())
        if self._graph is None or self._graph_key != key:
            self._graph = self._build_graph(n_steps, amount)
            self._graph_key = key
        self.rate.zero_()
        for idx, val in rate_lines:
            self.rate.index_add_(0, idx, val.expand(idx.shape).to(self.rate.dtype))
        self.counts.zero_()
        torch.cuda.current_stream(self.device).synchronize()  # finish torch's writes first
        self._graph.launch(self._stream)
        self._stream.synchronize()
        return self.counts


# ---------------------------------------------------------------------- block
class FlyBrain(Block):
    """Runs every neuron of a connectome as LIF, drives chosen groups and reads chosen groups.

    Input ports (one per line of ``inputs``; the mode is chosen per line with
    ``"name@mode: condition"``, ``input_mode`` if omitted):
        ``rate``: Poisson input rate to each neuron [Hz]. Each input spike adds
        ``w_syn x poisson_weight`` [mV] to v.
        ``current``: sustained input to each neuron [mV] (the steady-state rise of the membrane
        potential). Negative values inhibit.
        ``silence``: silences the neurons while the value is above 0.5 (a lesion during the run).
        With ``input_per_neuron`` false, one value goes to the whole group; with true, a vector
        of (group size,) gives one value per neuron.
    Output ports (one per line of ``outputs``; the mode per line likewise, ``output_mode`` if omitted):
        ``rate``: firing rate in the previous sample [Hz], ``spikes``: spike count in the
        previous sample, ``voltage``: membrane potential [mV], ``current``: synaptic input g [mV]
        (both at the end of the sample).
        ``"name: condition A -> condition B"``: total synaptic input sent from A to B during the
        previous sample [mV] (per neuron of B; counted with the nominal weight = synapse count x
        sign x w_syn, without short-term depression).
        With ``output_per_neuron`` false, the mean over the group (B for a pathway); with true,
        a vector with one value per neuron.

    Args:
        data_file: Data made by scripts/prepare_*.py (relative paths are from the repository root).
        inputs: Input groups. ``"name@mode: column=regex & column=regex"`` (name and mode are
            optional; the name becomes the port name). Columns are the annotation columns
            (type / class / superclass / flywireType / somaSide / entryNerve / receptorType etc.),
            consensus_nt, and bodyId (``bodyId=1,2,3``). A regex must match the whole value.
        outputs: Output groups (same syntax as inputs, plus ``"name: condition A -> condition B"``).
        input_mode: Input mode of lines without a mode (``"rate"`` / ``"current"``).
        input_per_neuron: Make inputs vectors with one value per neuron.
        output_mode: Output mode of lines without a mode
            (``"rate"`` / ``"spikes"`` / ``"voltage"`` / ``"current"``).
        output_per_neuron: Make outputs vectors with one value per neuron.
        lesion: Lesions from the start of the run. ``"condition"`` silences those neurons (they
            never fire); ``"condition A -> condition B"`` cuts the connections from A to B.
        runaway_warning: Log a warning when more than this fraction of all neurons fires in one
            sample (once per run; 0 = never).
        sample_time: flode sample period [s]. Each sample advances sample_time / dt_ms steps internally.
        w_syn: Weight per synapse [mV]. Shiu et al. determined 0.275 on FlyWire. On MaleCNS this
            value can make the whole network keep firing; it needs calibration there.
        inhibitory_nt: Neurotransmitters (values of consensus_nt) treated as inhibitory.
        neutral_nt: Neurotransmitters given sign 0 (nothing passed downstream): those that could
            not be predicted. Anything in neither inhibitory_nt nor neutral_nt is excitatory.
        min_synapses: Drop connections with fewer synapses than this (1 = use all).
        poisson_weight: Weight of one Poisson input spike (multiple of w_syn).
        v0 / v_reset / v_threshold: Resting / reset / threshold potential [mV].
        t_membrane / tau_syn / t_refractory / t_delay / dt_ms: Membrane time constant / synaptic
            time constant / refractory period / synaptic delay / internal time step [ms].
        neuron_model: ``"shiu2024"`` = as published (no fatigue) / ``"adaptive"`` = adds
            spike-frequency adaptation and short-term synaptic depression with the next four
            parameters. **Experimental**: the defaults are not calibrated (no values were found
            that stop the runaway while keeping sugar -> MN9).
        adapt_strength / adapt_tau: Amount subtracted from the membrane drive per spike [mV] /
            its recovery time constant [ms].
        depression / depression_tau: Fraction of the synaptic resource used per spike / its
            recovery time constant [ms].
        device: ``"auto"`` (GPU if available) / ``"cuda"`` / ``"cpu"``.
        engine: ``"auto"`` / ``"kernel"`` (custom CuPy kernels + CUDA Graph; needs a GPU and
            cupy-cuda12x) / ``"torch"`` (torch operations; slower but also runs on the CPU).
            Same equations; only the random number generation differs.
        seed: Random seed of the Poisson inputs.
    """

    block_dynamic_ports = True
    _serialize_port_shapes = False
    # Inspector search button: search types and add them to inputs / outputs, one row per type
    block_param_search = {"inputs": "search_types", "outputs": "search_types"}
    # Newer flode (0.69+) edits with a table + edit dialog (takes precedence; the search button is not shown)
    block_param_rows = {"inputs": "edit_inputs", "outputs": "edit_outputs", "lesion": "edit_lesion"}
    block_category = "flybrain"
    block_choices = {
        "input_mode": _INPUT_MODES,
        "output_mode": _OUTPUT_MODES,
        "device": _DEVICES,
        "engine": _ENGINES,
        "neuron_model": _NEURON_MODELS,
    }
    # "ja" / "en": flode shows the one matching its GUI language
    block_description = {
        "ja": "配線図 (FlyWire / MaleCNS) の全ニューロンを LIF で動かす (選んだグループに入力し、選んだグループを読む)",
        "en": "Runs every neuron of a fly connectome (FlyWire / MaleCNS) as LIF; drives and reads chosen groups",
    }
    block_param_descriptions = {
        "data_file": {"ja": "scripts/prepare_*.py で作ったデータ", "en": "Data made by scripts/prepare_*.py"},
        "inputs": {"ja": "入力グループ (1 行 = 1 ポート)。「+ 追加」で型を検索して選ぶ (up:型 / down:型 で上流・下流)。"
                         "文字で書くなら 名前@モード: 列=正規表現 & ... (例 sugar: type=LB3b|LB3c)",
                   "en": "Input groups (one row = one port). Use + Add to search and pick types (up:TYPE / "
                         "down:TYPE for partners). As text: name@mode: column=regex & ... (e.g. sugar: type=LB3b|LB3c)"},
        "outputs": {"ja": "出力グループ (1 行 = 1 ポート)。「+ 追加」の種類「経路」で A → B に送られた入力も読める。"
                          "文字なら MN9v@voltage: type=MN9、経路 s2m: type=LB3b -> type=MN9",
                    "en": "Output groups (one row = one port). Kind 'pathway' in + Add reads input sent A -> B. "
                          "As text: MN9v@voltage: type=MN9, pathway s2m: type=LB3b -> type=MN9"},
        "input_mode": {"ja": "行でモードを書かないとき: rate = ポアソン入力の率 [Hz]、current = 持続入力 [mV]"
                             " (行では @silence = 0.5 超で止める も使える)",
                       "en": "Default per line: rate = Poisson rate [Hz], current = sustained input [mV]"
                             " (lines may also use @silence: > 0.5 silences)"},
        "input_per_neuron": {"ja": "入力をニューロンごとのベクトルにする",
                             "en": "One input value per neuron (vector)"},
        "output_mode": {"ja": "行でモードを書かないとき: rate = 発火率 [Hz]、spikes = 発火数、"
                              "voltage = 膜電位 [mV]、current = シナプス入力 [mV]",
                        "en": "Default per line: rate = firing rate [Hz], spikes = spike count, "
                              "voltage = membrane potential [mV], current = synaptic input [mV]"},
        "lesion": {"ja": "最初から入れる損傷。条件 = 止める、条件A -> 条件B = 結合を切る",
                   "en": "Lesions from the start. condition = silence, A -> B = cut connections"},
        "runaway_warning": {"ja": "1 サンプルで発火したニューロンが全体のこの割合を超えたら警告 (0 = 出さない)",
                            "en": "Warn when this fraction of all neurons fires in one sample (0 = off)"},
        "output_per_neuron": {"ja": "出力をニューロンごとのベクトルにする (偽ならグループ平均)",
                              "en": "One output value per neuron (else the group mean)"},
        "sample_time": {"ja": "flode の 1 サンプル [s]", "en": "flode sample period [s]"},
        "w_syn": {"ja": "1 接点あたりの重み [mV] (Shiu et al. は 0.275)",
                  "en": "Weight per synapse [mV] (0.275 in Shiu et al.)"},
        "inhibitory_nt": {"ja": "抑制として扱う伝達物質", "en": "Neurotransmitters treated as inhibitory"},
        "neutral_nt": {"ja": "符号を 0 にする伝達物質 (推定できなかったもの)",
                       "en": "Neurotransmitters given sign 0 (not predicted)"},
        "min_synapses": {"ja": "接点数がこれ未満の結合を除く (1 = 全部使う)",
                         "en": "Drop connections with fewer synapses (1 = keep all)"},
        "poisson_weight": {"ja": "ポアソン入力 1 発の重み (w_syn の倍数)",
                           "en": "Weight of one Poisson input spike (multiple of w_syn)"},
        "v0": {"ja": "静止電位 [mV]", "en": "Resting potential [mV]"},
        "v_reset": {"ja": "発火後の電位 [mV]", "en": "Reset potential [mV]"},
        "v_threshold": {"ja": "閾値 [mV]", "en": "Threshold [mV]"},
        "t_membrane": {"ja": "膜の時定数 [ms]", "en": "Membrane time constant [ms]"},
        "tau_syn": {"ja": "シナプスの時定数 [ms]", "en": "Synaptic time constant [ms]"},
        "t_refractory": {"ja": "不応期 [ms]", "en": "Refractory period [ms]"},
        "t_delay": {"ja": "伝達の遅れ [ms]", "en": "Synaptic delay [ms]"},
        "dt_ms": {"ja": "内部の刻み [ms]", "en": "Internal time step [ms]"},
        "device": {"ja": "計算装置 (auto = GPU があれば GPU)", "en": "Device (auto = GPU if available)"},
        "seed": {"ja": "ポアソン入力の乱数シード", "en": "Random seed of Poisson inputs"},
        "engine": {"ja": "計算の方式 (auto = GPU と CuPy があれば kernel = 速い自作カーネル、無ければ torch)",
                   "en": "Engine (auto = fast CuPy kernels on GPU if available, else torch)"},
        "neuron_model": {"ja": "shiu2024 = 論文と同じ / adaptive = 疲れるニューロン (適応 + 短期抑圧、実験用・未較正)",
                         "en": "shiu2024 = as published / adaptive = adaptation + short-term depression "
                               "(experimental, uncalibrated)"},
        "adapt_strength": {"ja": "1 発火ごとの適応 [mV] (adaptive のみ)",
                           "en": "Adaptation per spike [mV] (adaptive only)"},
        "adapt_tau": {"ja": "適応の回復の時定数 [ms] (adaptive のみ)",
                      "en": "Adaptation recovery time constant [ms] (adaptive only)"},
        "depression": {"ja": "1 発火ごとに使うシナプス資源の割合 (adaptive のみ)",
                       "en": "Fraction of synaptic resource used per spike (adaptive only)"},
        "depression_tau": {"ja": "シナプス資源の回復の時定数 [ms] (adaptive のみ)",
                           "en": "Synaptic resource recovery time constant [ms] (adaptive only)"},
    }  # fmt: skip

    def __init__(
        self,
        data_file: str = DEFAULT_DATA_FILE,
        inputs: list[str] = ["sugar: type=LB3b|LB3c"],  # noqa: B006 - flode parameters are JSON values (never mutated)
        # names in the default data (FlyWire 783); FlyWire's cell_type calls MN9 CB0701
        outputs: list[str] = ["MN9: type=CB0701"],  # noqa: B006
        input_mode: str = "rate",
        input_per_neuron: bool = False,
        output_mode: str = "rate",
        output_per_neuron: bool = False,
        lesion: list[str] = [],  # noqa: B006
        runaway_warning: float = DEFAULT_RUNAWAY_FRACTION,
        sample_time: float = 0.01,
        w_syn: float = 0.275,
        inhibitory_nt: list[str] = ["gaba", "glutamate", "histamine"],  # noqa: B006
        neutral_nt: list[str] = ["unclear", "unknown"],  # noqa: B006
        min_synapses: int = 1,
        poisson_weight: float = 250.0,
        v0: float = -52.0,
        v_reset: float = -52.0,
        v_threshold: float = -45.0,
        t_membrane: float = 20.0,
        tau_syn: float = 5.0,
        t_refractory: float = 2.2,
        t_delay: float = 1.8,
        dt_ms: float = 0.1,
        device: str = "auto",
        engine: str = "auto",
        seed: int = 0,
        neuron_model: str = "shiu2024",
        adapt_strength: float = ADAPTIVE_DEFAULTS["adapt_strength"],
        adapt_tau: float = ADAPTIVE_DEFAULTS["adapt_tau"],
        depression: float = ADAPTIVE_DEFAULTS["depression"],
        depression_tau: float = ADAPTIVE_DEFAULTS["depression_tau"],
        *,
        id: str | None = None,
        name: str | None = None,
    ) -> None:
        p: dict[str, Any] = {
            "data_file": str(data_file),
            "inputs": [str(s) for s in inputs], "outputs": [str(s) for s in outputs],
            "input_mode": str(input_mode), "input_per_neuron": bool(input_per_neuron),
            "output_mode": str(output_mode), "output_per_neuron": bool(output_per_neuron),
            "lesion": [str(s) for s in lesion], "runaway_warning": float(runaway_warning),
            "sample_time": float(sample_time), "w_syn": float(w_syn),
            "inhibitory_nt": [str(s) for s in inhibitory_nt],
            "neutral_nt": [str(s) for s in neutral_nt], "min_synapses": int(min_synapses),
            "poisson_weight": float(poisson_weight),
            "v0": float(v0), "v_reset": float(v_reset), "v_threshold": float(v_threshold),
            "t_membrane": float(t_membrane), "tau_syn": float(tau_syn),
            "t_refractory": float(t_refractory), "t_delay": float(t_delay),
            "dt_ms": float(dt_ms), "device": str(device), "engine": str(engine), "seed": int(seed),
            "neuron_model": str(neuron_model), "adapt_strength": float(adapt_strength),
            "adapt_tau": float(adapt_tau), "depression": float(depression),
            "depression_tau": float(depression_tau),
        }  # fmt: skip
        self._validate(p)
        ann = _annotations(p["data_file"])
        self._in_groups = [
            _parse_group(t, f"in{i + 1}", ann, _LINE_INPUT_MODES, p["input_mode"]) for i, t in enumerate(p["inputs"])
        ]
        self._out_groups = [
            _parse_group(t, f"out{i + 1}", ann, _LINE_OUTPUT_MODES, p["output_mode"])
            for i, t in enumerate(p["outputs"])
        ]
        self._lesions = [_parse_lesion(t, ann) for t in p["lesion"]]
        names = [g.name for g in (*self._in_groups, *self._out_groups)]
        if len(set(names)) != len(names):
            raise BlockSpecError(f"FlyBrain: group names must be unique: {names}")
        in_shape = [(len(g.index),) if p["input_per_neuron"] else () for g in self._in_groups]
        out_shape = [(len(g.index),) if p["output_per_neuron"] else () for g in self._out_groups]
        super().__init__(
            id=id,
            name=name,
            n_inputs=len(self._in_groups),
            n_outputs=len(self._out_groups),
            n_states=1,
            # outputs depend only on the brain state up to the previous sample (breaks algebraic loops in control loops)
            direct_feedthrough=False,
            sample_time=p["sample_time"],
            port_shapes_in=tuple(in_shape),
            port_shapes_out=tuple(out_shape),
        )
        self._p = p
        self._params = dict(p)
        self.input_names = tuple(g.name for g in self._in_groups)
        self.output_names = tuple(g.name for g in self._out_groups)
        self.x0 = np.zeros(1)
        self._net: LifNetwork | None = None
        self._in_idx: list[Any] = []
        self._out_idx: list[Any] = []
        # pathway recording (per output, None or (edges, presynaptic neurons, position within the receiving group))
        self._probes: list[tuple[Any, Any, Any] | None] = []
        self._base_silenced: Any = None  # neurons silenced by lesion (bool)
        self._runaway_warned = False
        #: fraction of all neurons that fired in the previous sample
        self.active_fraction = 0.0
        self._latest = self._zero_outputs()

    # ------------------------------------------------------------------ search
    @classmethod
    def search_types(cls, query: str, limit: int, current: list[str], **_: Any) -> dict[str, Any]:
        """Search cell types (called by the inspector's search button).

        Returns the types where some annotation value contains ``query``, ordered exact type
        name, then prefix, then the rest. Values are ``"name: type=TYPE"``; names do not collide
        with the lines in ``current``. Uses the default ``data_file`` (search creates no instance).
        """
        taken = {_HEAD_RE.match(line.partition(":")[0].strip())[1] or "" for line in current}
        columns, hits = _find_types(DEFAULT_DATA_FILE, query, limit)
        return {"columns": columns, "rows": [_search_row(t, cells, taken) for t, cells in hits]}

    # ------------------------------------------------------------ table + edit dialog
    @classmethod
    def edit_inputs(cls, action: str, params: dict[str, Any], **kw: Any) -> Any:
        """Inspector table and edit dialog of inputs (flode's block_param_rows)."""
        return _row_editor(_INPUTS, action, params, **kw)

    @classmethod
    def edit_outputs(cls, action: str, params: dict[str, Any], **kw: Any) -> Any:
        """Inspector table and edit dialog of outputs."""
        return _row_editor(_OUTPUTS, action, params, **kw)

    @classmethod
    def edit_lesion(cls, action: str, params: dict[str, Any], **kw: Any) -> Any:
        """Inspector table and edit dialog of lesion."""
        return _row_editor(_LESION, action, params, **kw)

    # ------------------------------------------------------------------ validation / shapes
    @staticmethod
    def _validate(p: dict[str, Any]) -> None:
        if p["input_mode"] not in _INPUT_MODES:
            raise BlockSpecError(f"FlyBrain: input_mode must be one of {list(_INPUT_MODES)}")
        if p["output_mode"] not in _OUTPUT_MODES:
            raise BlockSpecError(f"FlyBrain: output_mode must be one of {list(_OUTPUT_MODES)}")
        if p["device"] not in _DEVICES:
            raise BlockSpecError(f"FlyBrain: device must be one of {list(_DEVICES)}")
        if p["engine"] not in _ENGINES:
            raise BlockSpecError(f"FlyBrain: engine must be one of {list(_ENGINES)}")
        if p["neuron_model"] not in _NEURON_MODELS:
            raise BlockSpecError(f"FlyBrain: neuron_model must be one of {list(_NEURON_MODELS)}")
        if p["adapt_strength"] < 0 or not 0 <= p["depression"] < 1:
            raise BlockSpecError("FlyBrain: adapt_strength must be >= 0 and depression in [0, 1)")
        for key in ("sample_time", "dt_ms", "t_membrane", "tau_syn", "adapt_tau", "depression_tau"):
            if p[key] <= 0:
                raise BlockSpecError(f"FlyBrain: {key} must be > 0")
        if p["min_synapses"] < 1:
            raise BlockSpecError("FlyBrain: min_synapses must be >= 1")
        if not 0 <= p["runaway_warning"] <= 1:
            raise BlockSpecError("FlyBrain: runaway_warning must be in [0, 1]")
        for key in ("t_refractory", "t_delay"):
            if p[key] < 0:
                raise BlockSpecError(f"FlyBrain: {key} must be >= 0")
        steps = p["sample_time"] * _MS_PER_S / p["dt_ms"]
        if abs(steps - round(steps)) > 1e-6 or round(steps) < 1:
            raise BlockSpecError("FlyBrain: sample_time must be a whole multiple of dt_ms")

    def _zero_outputs(self) -> list[npt.NDArray[Any]]:
        p = self._p
        out = []
        for g in self._out_groups:
            fill = p["v0"] if g.mode == "voltage" else 0.0
            out.append(np.full(len(g.index), fill) if p["output_per_neuron"] else np.array(fill))
        return out

    def _fatigue(self) -> dict[str, float]:
        """Adaptation / depression values for LifParams (0 for shiu2024 = as published)."""
        p = self._p
        if p["neuron_model"] == "shiu2024":
            return {"adapt_strength": 0.0, "depression": 0.0}
        keys = ("adapt_strength", "adapt_tau", "depression", "depression_tau")
        return {k: p[k] for k in keys}

    def _device(self) -> str:
        import torch

        want = self._p["device"]
        if want == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        if want == "cuda" and not torch.cuda.is_available():
            raise BlockSpecError("FlyBrain: device 'cuda' requested but no GPU is available")
        return want

    # ------------------------------------------------------------------ flode interface
    def reset(self) -> None:
        """Start of a run: load the connections (reused for the same settings) and put the brain at rest."""
        import torch

        p = self._p
        path = _resolve(p["data_file"])
        if not path.is_file():
            raise _missing(path)
        device = self._device()
        ptr, post, weight = _load_network(
            str(path), path.stat().st_mtime, p["w_syn"], tuple(p["inhibitory_nt"]),
            tuple(p["neutral_nt"]), p["min_synapses"], device,
        )  # fmt: skip
        lif = LifParams(
            v0=p["v0"], v_reset=p["v_reset"], v_threshold=p["v_threshold"],
            t_membrane=p["t_membrane"], tau_syn=p["tau_syn"], t_refractory=p["t_refractory"],
            t_delay=p["t_delay"], dt_ms=p["dt_ms"], **self._fatigue(),
        )  # fmt: skip
        engine = self._engine(device)
        net_cls = KernelLifNetwork if engine == "kernel" else LifNetwork
        net = net_cls(ptr, post, weight, lif, p["seed"])
        self._net = net
        dev = net.device

        def on_dev(index: npt.NDArray[np.int64]) -> Any:
            return torch.as_tensor(index, device=dev)

        self._apply_lesions(net, on_dev)
        self._in_idx = [on_dev(g.index) for g in self._in_groups]
        self._out_idx = [on_dev(g.index) for g in self._out_groups]
        for g, idx in zip(self._in_groups, self._in_idx, strict=True):
            if g.mode == "rate":
                net.no_refractory(idx)
        self._probes = [
            None if g.pre is None else self._probe(net, on_dev(g.pre), idx)
            for g, idx in zip(self._out_groups, self._out_idx, strict=True)
        ]
        self._latest = self._zero_outputs()
        self._runaway_warned = False
        for kind, groups in (("input", self._in_groups), ("output", self._out_groups)):
            for g in groups:
                _logger.info("%s %s @%s: %d neurons (%s)", kind, g.name, g.mode, len(g.index), g.selector)
        _logger.info(
            "%s on %s (%s engine): %d neurons, %d connections (>= %d synapses), w_syn = %g mV",
            path.name, device, engine, net.n, len(post), p["min_synapses"], p["w_syn"],
        )  # fmt: skip

    def _engine(self, device: str) -> str:
        """Choose the engine (kernel = custom CuPy kernels, torch = torch operations)."""
        want = self._p["engine"]
        if want == "torch":
            return "torch"
        ok = device == "cuda" and kernel_engine_available()
        if want == "kernel" and not ok:
            raise BlockSpecError("FlyBrain: engine 'kernel' needs a GPU and CuPy (cupy-cuda12x)")
        return "kernel" if ok else "torch"

    def _apply_lesions(self, net: LifNetwork, on_dev: Any) -> None:
        """Apply the lesions to the network (silence = silenced, cut = connection weights set to 0)."""
        torch = net._torch
        base = torch.zeros(net.n, dtype=torch.bool, device=net.device)
        for les in self._lesions:
            if les.post is None:
                base[on_dev(les.pre)] = True
                _logger.info("lesion: silenced %d neurons (%s)", len(les.pre), les.text)
            else:
                n_edges, removed = net.cut(on_dev(les.pre), on_dev(les.post))
                _logger.info("lesion: cut %d connections, %.0f mV of weight (%s)", n_edges, removed, les.text)
        self._base_silenced = base
        net.set_silenced(base)

    @staticmethod
    def _probe(net: LifNetwork, pre: Any, post: Any) -> tuple[Any, Any, Any]:
        """Prepare recording of the pathway pre -> post (edges, their presynaptic neurons, position within the receiving group)."""
        torch = net._torch
        edge = net.edges_between(pre, post)
        local = torch.full((net.n,), -1, dtype=torch.int64, device=net.device)
        local[post] = torch.arange(post.numel(), device=net.device)
        if edge.numel() == 0:
            _logger.warning("pathway probe: no direct connection (the output stays 0)")
        else:
            _logger.info("pathway probe: %d connections", edge.numel())
        return edge, net.edge_pre(edge), local[net.post[edge]]

    def close(self) -> None:
        """End of a run: release the brain state (the connection data stays for the next run)."""
        self._net = None
        self._in_idx = []
        self._out_idx = []
        self._probes = []
        self._base_silenced = None

    def output_v(self, t: float, x: npt.NDArray[Any], u: tuple[npt.NDArray[Any], ...]) -> tuple[npt.NDArray[Any], ...]:
        return tuple(self._latest)

    def update_v(self, t: float, x: npt.NDArray[Any], u: tuple[npt.NDArray[Any], ...]) -> npt.NDArray[Any]:
        """Apply the inputs, advance one sample (sample_time / dt_ms steps) and compute the outputs."""
        net = self._net
        if net is None:
            return x
        torch = net._torch
        p = self._p
        dev = net.device
        drive = [torch.as_tensor(np.asarray(v, dtype=np.float32), device=dev) for v in u]
        lines = list(zip(self._in_groups, self._in_idx, drive, strict=True))
        rate_lines = [(idx, val) for g, idx, val in lines if g.mode == "rate"]
        current_lines = [(idx, val) for g, idx, val in lines if g.mode == "current"]
        silence_lines = [(idx, val) for g, idx, val in lines if g.mode == _SILENCE_MODE]
        if current_lines:
            net.current.zero_()
            for idx, val in current_lines:
                net.current[idx] = val
        if silence_lines:
            mask = self._base_silenced.clone()
            for idx, val in silence_lines:
                mask[idx[(val > _SILENCE_ON).expand(idx.shape)]] = True
            net.set_silenced(mask)
        amount = p["w_syn"] * p["poisson_weight"]
        n_steps = round(p["sample_time"] * _MS_PER_S / p["dt_ms"])
        counts = net.run_sample(rate_lines, amount, n_steps)
        self._latest = self._read(net, counts)
        self._check_runaway(t, net, counts)
        return x + 1.0  # samples advanced (the state is unused, but a discrete block keeps one)

    def _check_runaway(self, t: float, net: LifNetwork, counts: Any) -> None:
        """Store the fraction that fired in ``active_fraction``; warn once per run if it is too large."""
        active = int((counts > 0).sum())
        self.active_fraction = active / net.n
        frac = self._p["runaway_warning"]
        if self._runaway_warned or frac <= 0 or active <= frac * net.n:
            return
        self._runaway_warned = True
        _logger.warning(
            "t = %.3f s: %d neurons (%.1f%% of all) fired in one sample. The network may have "
            "entered a self-sustaining state (runaway) that the published model has; it can "
            "keep firing after the input stops. Use 'lesion' to silence or cut the loop if "
            "needed (warning threshold: runaway_warning = %g).",
            t, active, 100.0 * active / net.n, frac,
        )  # fmt: skip

    def _read(self, net: LifNetwork, counts: Any) -> list[npt.NDArray[Any]]:
        p = self._p
        sources = {
            "voltage": lambda: net.v,
            "current": lambda: net.g,
            "rate": lambda: counts.float() / p["sample_time"],
            "spikes": lambda: counts.float(),
        }
        out = []
        for g, idx, probe in zip(self._out_groups, self._out_idx, self._probes, strict=True):
            if probe is None:
                vals = sources[g.mode]()[idx]
            else:
                edge, pre, local = probe
                sent = net.weight[edge] * counts[pre].float()
                vals = net._torch.zeros(idx.numel(), device=net.device).index_add_(0, local, sent)
            out.append(vals.double().cpu().numpy() if p["output_per_neuron"] else np.array(float(vals.double().mean())))
        return out
