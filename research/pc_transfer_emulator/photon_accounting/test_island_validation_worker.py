"""Exercise a paired workflow without reading a Gadi archive."""

import json

import numpy as np
import pytest

from . import island_validation_gadi as gadi
from . import island_validation_panel as panel
from . import island_validation_report as report
from . import island_validation_worker as worker


def test_concurrent_arm_cache_and_pair(tmp_path, monkeypatch):
    """Run both predictors and full scoring around tiny mock archive inputs."""
    work = tmp_path / ("c" * 40)
    case = "L256_107031_z6.5"
    plan = {
        "cases": [case],
        "physical": {case: [107031, 6.5]},
        "revision": work.name,
        "matched": "fixture",
        "study": "fixture",
    }
    gadi._init(work, plan)

    def inputs(plan, seed, z, arm):
        s, c = panel._source(8, 8127, -1 if arm == "falling" else 1, 0.9551535)
        return s.astype("f4"), c, {"seed": seed, "z": z, "arm": arm}

    def reference(
        work,
        plan,
        seed,
        z,
        arm,
        order,
        s,
        c,
        metadata,
        threads,
        *,
        periods,
        doses,
        **kwargs,
    ):
        # Numerical mock of the *reference* only. The two workers run actual inference.
        x = 1 - np.minimum(s / c, 1.0)
        inventory = float(np.maximum(0.0, s - c).sum())
        return (
            x,
            inventory,
            {
                "reserve_per_H": inventory / float(c.sum()),
                "relative_photon_residual": 0.0,
                "method": "fixture",
                "settings": [periods, order, doses],
                "cached": True,
                "escaped": inventory,
                "pending": 0.0,
                "path": "fixture",
                "field_sha256": worker._digest(x),
            },
        )

    monkeypatch.setattr(worker.data, "inputs", inputs)
    monkeypatch.setattr(worker.data, "check_pair", lambda a, b: None)
    monkeypatch.setattr(worker.data, "reference", reference)

    def anchor(plan, seed, z, arm, s, c, meta):
        if arm == "falling":
            return None
        return reference(
            work, plan, seed, z, arm, 1536, s, c, meta, 1, periods=8, doses=32
        )

    monkeypatch.setattr(worker.data, "fine_anchor", anchor, raising=False)
    monkeypatch.setattr(
        worker.data, "stock_es", lambda *_: np.ones((8,) * 3), raising=False
    )
    monkeypatch.setattr(worker, "_N", 8)
    monkeypatch.setattr(worker, "_BOX", 16.0)
    row = worker.physical_pair(work, plan, case, 4)
    assert "stockES" in row["models"]
    assert "native384_vs1536" in row["unpaired_controls"]["rising"]
    assert "native384_vs1536" not in row["models"]
    assert row["models"].keys() >= {
        "balanced_carryAllExpanded",
        "directExpanded",
        "carryAll",
        "native96",
        "path96_1L",
        "path96_6L",
    }
    assert row["metadata"]["references"]["falling"]["384"]["cached"]
    assert row["models"]["directExpanded"]["fields"]["rising"]["seconds"] > 0
    (work / "results" / (case + ".json")).write_text(
        json.dumps(row | {"revision": work.name}, allow_nan=False)
    )
    report.write(work, plan)
    assert json.loads((work / "summary.json").read_text())["completed"] == 1
    again = worker.physical_pair(work, plan, case, 4)
    assert again["models"] == row["models"]
    npz = next((work / "predictions").glob("*.npz"))
    with np.load(npz, allow_pickle=False) as obj:
        material = dict(obj)
    material["directExpanded"][0, 0, 0] = 2.0
    np.savez(npz, **material)
    with pytest.raises(ValueError, match="forecast"):
        worker.physical_pair(work, plan, case, 4)
