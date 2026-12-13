"""Time one requested forecast at a time, excluding compilation and I/O."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter, process_time

from . import island_carry_model as carry
from . import island_event as event
from . import island_event_model as full
from . import island_mixed_direct as direct
from . import island_mixed_model as mixed
from . import island_priority_control as control

ORDER = ("eventAllBlend", "mix030Transfer", "event03Blend", "mix030", "directNN")


CARRY_ORDER = (
    "eventAllBlend",
    "mix030Transfer",
    "start030",
    "carry030",
    "carry030Expanded",
    "carryAllExpanded",
)


def benchmark(head: dict, ic: int) -> list:
    """Compare two orders per arm on the first yield of a paired panel.

    Parameters
    ----------
    head : dict
        Fitted mixed.json, carry.json or the archived carry graph heads.
    ic : int
        First external IC in a panel, evaluated at 0.92 photons per H.
    """
    train, cases = control._activation_pairs(ic, 3)
    if ic in {k[0] for k in train} or ic < 140:
        raise ValueError("Choose an external IC")
    extended = head.get("schema") == carry.SCHEMA
    if extended:
        modes = CARRY_ORDER + (("directExpanded",) if "directExpanded" in head else ())
    else:
        if head.get("schema") != mixed.SCHEMA:
            raise ValueError("Expected mixed or carry weights")
        modes = ORDER
        parent = head["controls"]
    event._compile()
    event.priority.ordered._compile(priority=True)
    for use_both in (False, True):
        event.priority._geometry(32, 384, include_weak=use_both)
    rows = []
    for i, arm, energy in cases[:2]:
        s, c = control.synthetic._source(i, arm, energy)
        hashes = {}
        for repeat, order in enumerate((modes, modes[::-1]), start=1):
            for mode in order:
                start, cpu = perf_counter(), process_time()
                if mode == "directNN":
                    x, audit = direct.predict(head["direct"], s, c)
                elif mode == "directExpanded":
                    x, audit = direct.predict(head["directExpanded"], s, c)
                elif extended:
                    x, audit = carry.predict(head, s, c, mode=mode)
                elif mode.startswith("mix"):
                    x, audit = mixed.transfer(parent, s, c, mode=mode)
                else:
                    x, audit = full.predict(parent, s, c, mode=mode)
                elapsed, used = perf_counter() - start, process_time() - cpu
                digest = hashlib.sha256(x.tobytes()).hexdigest()
                if hashes.setdefault(mode, digest) != digest:
                    raise ArithmeticError("Non-repeatable forecast")
                rows.append(
                    {
                        "ic": i,
                        "arm": arm,
                        "energy": energy,
                        "repeat": repeat,
                        "mode": mode,
                        "wall_s": elapsed,
                        "cpu_s": used,
                        "relative_ledger": audit["relative_photon_residual"],
                        "xhi_sha256": digest,
                    }
                )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ic", type=int, default=340)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output file")
    results = benchmark(json.loads(args.weights.read_text()), args.ic)
    with args.output.open("x", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(results[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(results)
