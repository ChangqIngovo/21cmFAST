"""Frozen 8L predictions for native coeval inputs and synthetic transfer checks.

Apply one opacity and local bound at the requested redshift and cell size.
All trained readouts retain their synthetic 32³, z=6.5, 2 cMpc calibration.
Only the source and hydrogen capacity enter the forecast. No reference path,
reference mass, teacher or fitting callback is accepted.
"""

import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from . import island_bridge_model as bridge
from . import island_carry_model as carry
from . import island_event as event
from . import island_mixed_direct as direct
from . import island_ordered as ordered
from . import island_priority as priority

_BASE = "carryAllExpanded"
_BALANCED = "balanced_" + _BASE
_DIRECT = "directExpanded"
MODES = (
    "carryAll",
    "carry030",
    _BASE,
    "carry030Expanded",
    _BALANCED,
    "eventAllBlend",
    _DIRECT,
)
BRIDGE = "bridge_32_z65_v4.json"
DIRECT = "direct_32_z65_v1.json"
SHA256 = {
    BRIDGE: "ec3b2749cf663b26c6eef243c7302360204ec036fca4618e9fca4dac411036e9",
    DIRECT: "ff0fe8a77daf990be6048366b89cbd6c56664a6dd8805bc84c94eda3a26be09a",
}


def _weights(name: str) -> dict:
    data = Path(__file__).with_name(name).read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256[name]:
        raise ValueError(f"Frozen weights changed: {name}")
    return json.loads(data)


def memory_plan(dimension: int, modes: tuple = MODES) -> dict:
    """Estimate the per-process working allowance in MiB before allocating graphs.

    The timed ordered kernel uses 128-byte pages with seven priority links.
    Event pages are 256 bytes with fifteen links, with an additional partial
    page per rank. At 8L each of at most 480 directions has up to 12n steps.
    Assume every voxel emits in 384 directions. Kernels execute serially.
    Allow 1536 bytes per cell for arrays, site records, views, projections,
    and outputs, plus 512 MiB for runtime, compiler and geometry caches.
    This is a scheduling estimate, not a measured high-water mark.
    """
    if type(dimension) is not int or dimension not in (8, 16, 32, 64, 128):
        raise ValueError("Unsupported grid dimension")
    if not modes or len(set(modes)) != len(modes) or set(modes).difference(MODES):
        raise ValueError("Expected unique validation modes")
    cells = dimension**3
    links = cells * 384
    ranks = 480 * (1 + 12 * dimension)
    graphs = any(k != _DIRECT for k in modes)
    ordered_bytes = 128 * (cells + links // 7) if graphs else 0
    event_bytes = 256 * (cells + ranks + links // 15 + 8) if graphs else 0
    required = max(ordered_bytes, event_bytes) + 1536 * cells
    return {
        "ordered_pool_bytes": ordered_bytes,
        "event_pool_bytes": event_bytes,
        "required_mib": 512 + (required + 2**20 - 1) // 2**20,
    }


def _context(s: np.ndarray, c: np.ndarray, geometry: dict) -> dict:
    # The static onset sweep is opaque. The local upper bound is coeval.
    maps, proposal = priority.encode(s, c)
    return {
        384: ordered.from_maps(s, c, maps, **geometry),
        "priority": proposal,
        "inputs": (s, c),
    }


def _balance(head: dict, state: dict, x: np.ndarray, audit: dict) -> tuple:
    """Use the same v4 correction and projection as bridge.predict_all."""
    ledger = audit["activation"]
    proposal = bridge._balanced_singleton(head, x, state)
    y, projected = bridge.parent._project(state[384], proposal, ledger["exit_per_H"])
    return y, {
        **projected,
        "activation": ledger,
        "inventory_source": _BASE,
        "bridge_penalty": head["heads"][_BASE]["penalty"],
        "bridge_clip": head["heads"][_BASE]["clip"],
        "changed_mask_cells": int(np.count_nonzero((x > 0.9) != (y > 0.9))),
    }


def _timing(graph: str | None, context: float, encode: float, decode: float) -> dict:
    return {
        "graph": graph,
        "seconds": context + encode + decode,
        "timing": {
            "context_seconds": context,
            "graph_seconds": encode,
            "decode_seconds": decode,
        },
    }


def _forecasts(head: dict, s: np.ndarray, c: np.ndarray, geometry: dict, modes: tuple):
    """Share the ordered sweep, identical activation graphs and base readout."""
    start = perf_counter()
    state = _context(s, c, geometry)
    context = perf_counter() - start
    requested = {_BASE if k == _BALANCED else k for k in modes if k != _DIRECT}
    out = {}
    for graph in ("carryAll", "carry030", "eventAll"):
        names = [k for k in MODES if k in requested and carry.CHOICES[k][0] == graph]
        if not names:
            continue
        start = perf_counter()
        state[graph], state[graph + "_ledger"] = event.encode(
            s, c, min_fraction=0.0, **geometry, **carry.GRAPHS[graph]
        )
        elapsed = perf_counter() - start
        for name in names:
            start = perf_counter()
            x, audit = carry._decode(head["carry"], state, (name,))[name]
            if name in modes:
                timing = _timing(graph, context, elapsed, perf_counter() - start)
                out[name] = (x, {**audit, **timing})
            if name == _BASE and _BALANCED in modes:
                y, balanced = _balance(head, state, x, audit)
                timing = _timing(graph, context, elapsed, perf_counter() - start)
                out[_BALANCED] = (y, {**balanced, **timing})
        del state[graph], state[graph + "_ledger"]
    return out


def predict_all(
    source: np.ndarray,
    capacity: np.ndarray,
    *,
    redshift: float,
    box_len: float,
    modes: tuple = MODES,
    memory_mib: int = 24576,
) -> dict:
    """Return a mapping from mode to (xHI, ledger and timing audit).

    Parameters
    ----------
    source, capacity : ndarray
        Registered photon and hydrogen counts on a periodic cubic grid.
    redshift, box_len : float
        Physical coeval redshift and comoving box side in cMpc.
    modes : tuple
        Subset of MODES. Raw carry modes use no NN. The direct NN has no
        onset calculation and therefore cannot pass the onset gate.
    memory_mib : int
        Working allowance per process, excluding unrelated resident data.

    Notes
    -----
    Each mode's seconds include its shared context, graph and readout. The
    balanced readout includes its base readout. Do not sum these numbers.
    all_modes_seconds is the wall time including shared work once, weight
    checks and any one-time C++ compilation. setup_seconds includes compilation.
    """
    start = perf_counter()
    ordered._check_coeval(redshift, box_len)
    if box_len is None or type(memory_mib) is not int or memory_mib <= 0:
        raise ValueError("Expected explicit box length and positive memory_mib")
    s, c = ordered._inputs(source, capacity)
    modes = tuple(modes)
    plan = memory_plan(len(c), modes)
    if memory_mib < plan["required_mib"]:
        raise MemoryError(
            f"Budget {memory_mib} MiB below estimate {plan['required_mib']} MiB"
        )
    geometry = {"redshift": float(redshift), "box_len": float(box_len)}
    graph_head = None
    if any(k != _DIRECT for k in modes):
        graph_head = _weights(BRIDGE)
        ordered._compile(priority=True)
        event._compile()
    direct_head = _weights(DIRECT) if _DIRECT in modes else None
    setup = perf_counter() - start
    out = {}
    if graph_head is not None:
        out = _forecasts(graph_head, s, c, geometry, modes)
    if direct_head is not None:
        t = perf_counter()
        x, audit = direct.predict(direct_head, s, c, **geometry)
        out[_DIRECT] = (x, {**audit, **_timing(None, 0.0, 0.0, perf_counter() - t)})
    wall = perf_counter() - start
    cell = float(box_len) / len(c)
    for name, (_, audit) in out.items():
        archive = DIRECT if name == _DIRECT else BRIDGE
        audit.update(
            **geometry,
            cell_size_cMpc=cell,
            dimension=len(c),
            periods=8,
            doses=32,
            transfer=bool((len(c), redshift, cell) != (32, 6.5, 2.0)),
            weights=archive,
            weights_sha256=SHA256[archive],
            onset_applicable=name != _DIRECT,
            memory_plan=plan,
        )
        audit["timing"].update(setup_seconds=setup, all_modes_seconds=wall)
    return {name: out[name] for name in modes}
