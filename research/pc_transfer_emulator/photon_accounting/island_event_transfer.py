"""Evaluate archived 32-cubed weights on a synthetic 64-cubed IC pair.

Keep 2 cMpc per grid, z=6.5, 8L and 32 equal exposures. Use independent
96 and 384 sparse trajectories as stability and field references.
A fresh Gaussian realization fills the 128 cMpc box. Only the box size
changes. Neither concentration is a physical escape fraction law.
"""

import argparse
import hashlib
import json
from pathlib import Path

from research.pc_transfer_emulator.gadi_campaign.submit import _save

from . import island_event_model as model
from . import island_mixed_direct as direct
from . import island_mixed_model as mixed
from . import island_priority_control as control


class Forecasts:
    """Pass precomputed forecasts to the shared paired scorer."""

    MODES = ("eventAll", "eventAllNet", "eventAllBlend")

    @staticmethod
    def predict_all(head: dict, state: dict) -> dict:
        """Return predictions created before the references."""
        if head.get("schema") != model.SCHEMA or set(state) != set(Forecasts.MODES):
            raise ValueError("Missing model or forecast")
        return state


class MixedForecasts:
    """Include graph-only, neural and transferred controls on the same pair."""

    ADAPTIVE = tuple("mix030" + s for s in mixed.SUFFIXES)
    MODES = (*Forecasts.MODES, *ADAPTIVE, "directNN")

    @staticmethod
    def predict_all(head: dict, state: dict) -> dict:
        """Check that every forecast has been frozen separately."""
        if head.get("schema") != mixed.SCHEMA or set(state) != set(
            MixedForecasts.MODES
        ):
            raise ValueError("Missing mixed model or forecast")
        return state


def _case(head: dict, key: tuple, memory_mib: int, *, compare: bool = False) -> tuple:
    s, c = control.synthetic._source(*key, dimension=64)
    state = model.prepare(s, c, modes=Forecasts.MODES)
    base = head["controls"] if compare else head
    out = model._decode(base, state, Forecasts.MODES)
    del state
    if compare:
        modes = MixedForecasts.ADAPTIVE
        extra = mixed.prepare(s, c, modes=modes)
        out.update(mixed._decode(head, extra, modes))
        del extra
        out["directNN"] = direct.predict(head["direct"], s, c)
    labels = [
        control.synthetic.trajectory.sparse_trajectory(
            s,
            c,
            redshift=6.5,
            box_len=128.0,
            periods=8,
            directions=d,
            stages=(0, 32),
            memory_mib=memory_mib,
        )["xhi_stages"][-1]
        for d in (96, 384)
    ]
    return out, (s, c, *labels)


def run(
    work: Path,
    *,
    ic: int = 320,
    memory_mib: int = 3700,
    mixed_weights: Path | None = None,
) -> None:
    """Measure box transfer for the fixed 32-cubed activation model.

    Parameters
    ----------
    work : Path
        New output directory. No model is trained or modified.
    ic : int
        External random-field index. Both arms share the density.
    memory_mib : int
        Memory allowance for each individual sparse reference, run in sequence.
    mixed_weights : Path, optional
        mixed.json from the paired 32-cubed angular experiment.
    """
    if ic < 140 or memory_mib <= 0 or work.exists():
        raise ValueError("Use a new directory, external IC and positive memory")
    raw = Path(model.__file__).with_name("activation_32_z65.json").read_bytes()
    head = json.loads(raw)
    compare = mixed_weights is not None
    if compare:
        raw = mixed_weights.read_bytes()
        candidate = json.loads(raw)
        if candidate.get("schema") != mixed.SCHEMA or candidate.get("controls") != head:
            raise ValueError("Unexpected frozen control weights")
        head = candidate
    keys = [(ic, j, control._ENERGY) for j in (-1, 1)]
    train, _ = control._activation_pairs(120, 12)
    data = [_case(head, key, memory_mib, compare=compare) for key in keys]
    work.mkdir(parents=True)
    _save(
        work / "config.json",
        {
            "sha256": hashlib.sha256(raw).hexdigest(),
            "memory_mib": memory_mib,
            "training_dimension": 32,
            "testing_dimension": 64,
        },
    )
    control._panel(
        work / f"transfer_{ic}",
        head,
        train,
        keys,
        data,
        readout=MixedForecasts if compare else Forecasts,
        schema="synthetic-activation-transfer-v1",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path)
    cli.add_argument("--ic", type=int, default=320)
    cli.add_argument("--memory-mib", type=int, default=3700)
    cli.add_argument("--mixed-weights", type=Path)
    run(**vars(cli.parse_args()))
