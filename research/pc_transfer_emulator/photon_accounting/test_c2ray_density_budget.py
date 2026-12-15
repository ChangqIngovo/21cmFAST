"""Analytic two-region tests of the fixed-coordinate gas replacement budget."""

import json

import numpy as np
import pytest

from .c2ray_density_budget import density_budget


def _example():
    def cubes(*pairs):
        return np.broadcast_to(
            np.array(pairs, dtype=float)[:, :, None, None], (2, 2, 2, 2)
        ).copy()

    state = {
        "dimension": 2,
        "fields": {
            "density_total_cm3": cubes((1, 1), (1.5, 0.5)),
            "xHII": cubes((1, 0), (0.5, 0)),
            "xHeII": cubes((0.5, 0.25), (0, 0.5)),
            "xHeIII": cubes((0, 0.5), (0.5, 0.5)),
        },
        "steps": [{"proper_box_cm": 2.0}, {"proper_box_cm": 2.0}],
    }
    manifest = {
        "dimension": 2,
        "step_count": 2,
        "initial": [12, 1, 100, 0.25, 0.25, 0.125],
        "initial_total_nuclei": 8.0,
        "helium_number_fraction": 0.25,
    }
    return state, manifest


def test_exact_split_and_native_counts():
    state, manifest = _example()
    state["steps"][0].update(
        native_dh0=1.5, native_dhe0=0.5, native_dhe2=0.25, native_total_ion=2.25
    )
    state["steps"][1].update(
        native_dh0=-2.25, native_dhe0=0.125, native_dhe2=0.75, native_total_ion=-1.375
    )
    result = density_budget(state, manifest)
    json.dumps(result, allow_nan=False)
    first, second = result["steps"]
    summary = result["summary"]
    assert first["HII"]["density_pp"] == 0
    assert summary["gas"]["max_abs_drift_pp"] == 0
    for key, density, chemistry in (
        ("HII", 25, -37.5),
        ("HeII", 6.25, -31.25),
        ("HeIII", -12.5, 37.5),
    ):
        assert second[key] == {
            "density_pp": density,
            "chemistry_pp": chemistry,
            "net_pp": density + chemistry,
            "closure_pp": 0,
        }
        assert summary[key]["max_abs_closure_pp"] == 0
    assert summary["HII"]["chemistry"] == {
        "signed_pp": -12.5,
        "sum_abs_pp": 62.5,
        "peak_abs_pp": 37.5,
        "peak_step": 2,
    }
    assert max(summary["max_abs_native_difference_pp"].values()) == 0
    state["steps"][1]["native_dh0"] += 1
    assert (
        density_budget(state, manifest)["steps"][1]["native_difference_pp"]["dh0"]
        == -12.5
    )


def test_repeated_frame_dilution_and_gas_drift():
    state, manifest = _example()
    state["steps"][1]["proper_box_cm"] *= 2
    for key, field in state["fields"].items():
        field[1] = field[0] / (8 if key == "density_total_cm3" else 1)
    result = density_budget(state, manifest)
    assert result["summary"]["max_abs_native_difference_pp"] is None
    for key in ("HII", "HeII", "HeIII"):
        assert result["steps"][1][key]["net_pp"] == 0
        assert result["steps"][1][key]["density_pp"] == 0
    state["fields"]["density_total_cm3"][1] *= 1.125
    result = density_budget(state, manifest)
    assert result["summary"]["gas"] == {
        "final_drift_pp": 12.5,
        "max_abs_drift_pp": 12.5,
        "sum_abs_change_pp": 12.5,
    }
    assert result["steps"][1]["HII"]["density_pp"] == 6.25


@pytest.mark.parametrize("field", ["xHII", "xHeII", "xHeIII", "density_total_cm3"])
def test_reject_nonfinite(field):
    state, manifest = _example()
    state["fields"][field][1, 0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        density_budget(state, manifest)


def test_validate_counter_set_and_initial_gas():
    state, manifest = _example()
    manifest["initial_total_nuclei"] = 10
    with pytest.raises(ValueError, match="First frame"):
        density_budget(state, manifest)
    state["steps"][0]["native_dh0"] = 1
    with pytest.raises(ValueError, match="Incomplete native"):
        density_budget(state, manifest)
