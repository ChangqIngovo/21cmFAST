"""Forecast a neutral fraction cube from native sources, hydrogen capacity, and fitted weights."""

import argparse
import hashlib
import importlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

_SCHEMA = "native-distilled-island-emulator-v1"
_FIELDS = {"distilled": "island_distilled_field", "local": "island_local_surrogate"}


def _digest(payload: dict) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(encoded.encode()).hexdigest()


def package_model(
    field_model: dict,
    inventory_model: dict,
    *,
    field_name: str = "distilled",
    training: dict | None = None,
) -> dict:
    """Bind two fitted parameter sets and their optional training provenance into a checkpoint."""
    if field_name not in _FIELDS:
        raise ValueError(f"Unknown neutral-field model {field_name!r}")
    if not isinstance(field_model, dict) or not isinstance(inventory_model, dict):
        raise TypeError("Expected fitted field and inventory parameter dictionaries")
    payload = {
        "schema": _SCHEMA,
        "field_name": field_name,
        "field": field_model,
        "inventory": inventory_model,
        "training": training or {},
    }
    return {**payload, "sha256": _digest(payload)}


def _verify(model: dict) -> None:
    if model.get("schema") != _SCHEMA or model.get("field_name") not in _FIELDS:
        raise ValueError("Unsupported native distilled emulator checkpoint")
    if _digest({k: v for k, v in model.items() if k != "sha256"}) != model.get(
        "sha256"
    ):
        raise ValueError("Emulator checkpoint checksum differs")


def save(path: Path | str, model: dict) -> None:
    """Write a verified checkpoint to a JSON file atomically."""
    path = Path(path)
    _verify(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as f:
        json.dump(model, f, sort_keys=True, separators=(",", ":"), allow_nan=False)
    Path(f.name).replace(path)


def load(path: Path | str) -> dict:
    """Load both heads from one checksum-verified JSON checkpoint."""
    model = json.loads(Path(path).read_text())
    _verify(model)
    return model


def _reserve(model: dict, s: np.ndarray, c: np.ndarray, **geometry: float) -> float:
    from . import island_learned_inventory

    return island_learned_inventory.predict(model["inventory"], s, c, **geometry)


def _field(
    model: dict, s: np.ndarray, c: np.ndarray, **parameters: float
) -> np.ndarray:
    module = importlib.import_module("." + _FIELDS[model["field_name"]], __package__)
    return module.predict(model["field"], s, c, **parameters)


def predict(
    model: dict,
    s: np.ndarray,
    c: np.ndarray,
    *,
    redshift: float,
    box_len: float,
    periods: int = 8,
) -> tuple[np.ndarray, dict]:
    """Predict the bounded neutral field and measure the photon ledger from its returned cells.

    Parameters
    ----------
    model
        Read-only fitted parameter bundle returned by `load` or `package_model`.
    s, c
        Co-registered native emitted photon and hydrogen atom counts per cell.
    redshift, box_len, periods
        Coeval redshift, box side in cMpc and maximum path in box lengths.

    Returns
    -------
    xhi, diagnostics
        Cell neutral fractions and the photon inventory in absolute and per-H units.
    """
    s, c = (np.asarray(x, dtype=np.float64, order="C") for x in (s, c))
    if (
        c.ndim != 3
        or len(set(c.shape)) != 1
        or c.shape != s.shape
        or c.shape[0] < 2
        or not np.isfinite(c).all()
        or not np.isfinite(s).all()
        or c.min() <= 0
        or s.min() < 0
        or not np.isfinite(redshift)
        or redshift < 0
        or not np.isfinite(box_len)
        or box_len <= 0
    ):
        raise ValueError(
            "Expected finite nonnegative emission and positive hydrogen capacity on one cubic grid"
        )
    if (
        not isinstance(periods, (np.integer, int))
        or isinstance(periods, (bool, np.bool_))
        or not 1 <= periods <= 24
    ):
        raise ValueError("Expected an integral path length from 1 to 24 box lengths")
    geom = {
        "redshift": float(redshift),
        "box_len": float(box_len),
        "periods": int(periods),
    }
    atoms = c.sum(dtype=np.longdouble)
    emitted = s.sum(dtype=np.longdouble)
    floor = max(0.0, float((emitted - atoms) / atoms))
    ceiling = float(emitted / atoms)
    if emitted:
        value = float(_reserve(model, s, c, **geom))
        slack = 8 * np.finfo(float).eps * max(ceiling, np.finfo(float).tiny)
        if not np.isfinite(value) or value < floor - slack or value > ceiling + slack:
            raise ValueError(
                "Predicted unabsorbed inventory is outside the physical photon budget"
            )
        reserve = min(max(value, floor), ceiling)
        if emitted >= atoms and reserve == floor:
            mass = 0.0
        else:
            mass = float(
                np.clip((atoms - emitted) / atoms + np.longdouble(reserve), 0, 1)
            )
    else:
        reserve, mass = 0.0, 1.0
    if mass == 0 or mass == 1:
        field = np.full_like(c, mass)
    else:
        field = np.asarray(
            _field(model, s, c, target_mass=mass, **geom), dtype=np.float64
        )
    if (
        field.shape != c.shape
        or not np.isfinite(field).all()
        or field.min() < 0
        or field.max() > 1
    ):
        raise ValueError("Spatial head returned an invalid neutral fraction field")
    absorbed = ((1 - field) * c).sum(dtype=np.longdouble)
    neutral = (c * field).sum(dtype=np.longdouble)
    unabsorbed = atoms * reserve
    if abs(neutral / atoms - mass) > 1e-10:
        raise ValueError("Spatial head disagrees with its assigned neutral inventory")
    ledger = abs(emitted - absorbed - unabsorbed) / (emitted if emitted else atoms)
    return field, {
        **geom,
        "model_sha256": model["sha256"],
        "field_name": model["field_name"],
        "predicted_unabsorbed": float(unabsorbed),
        "unabsorbed_per_H": reserve,
        "predicted_absorbed": float(absorbed),
        "emitted_per_H": ceiling,
        "mass_xhi": float(neutral / atoms),
        "volume_xhi": float(field.mean()),
        "relative_photon_residual": float(ledger),
    }


def main(argv: list[str] | None = None) -> None:
    """Read a native NPZ and write the fitted xHI forecast and its diagnostics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument(
        "--input", type=Path, required=True, help="NPZ with s,c or source,capacity"
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Forecast NPZ with xHI and diagnostics",
    )
    parser.add_argument("--redshift", type=float, required=True)
    parser.add_argument("--box-len", type=float, required=True)
    parser.add_argument("--periods", type=int, default=8)
    args = parser.parse_args(argv)
    if args.output.resolve() in {args.input.resolve(), args.model.resolve()}:
        parser.error("Forecast output must be separate from both input files")
    with np.load(args.input, allow_pickle=False) as data:
        keys = next(
            (
                k
                for k in (("s", "c"), ("source", "capacity"))
                if set(k) <= set(data.files)
            ),
            None,
        )
        if keys is None:
            parser.error("Input must contain (s,c) or (source,capacity)")
        field, diag = predict(
            load(args.model),
            data[keys[0]],
            data[keys[1]],
            redshift=args.redshift,
            box_len=args.box_len,
            periods=args.periods,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent, delete=False) as handle:
        np.savez(handle, xHI=field, diagnostics=json.dumps(diag, allow_nan=False))
    Path(handle.name).replace(args.output)


if __name__ == "__main__":
    main()
