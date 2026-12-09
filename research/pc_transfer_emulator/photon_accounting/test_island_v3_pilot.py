"""Keep new fields sealed until the model and its validation record agree."""

import numpy as np
import pytest

from . import island_v3_pilot as run


def test_unlocked_cohort_never_reads_a_field(tmp_path, monkeypatch):
    """Avoid loading a blind example when the model has not been locked."""

    def forbidden(*args):
        pytest.fail("Read a cohort input before verifying the fitted model")

    monkeypatch.setattr(run.data, "sample", forbidden)
    with pytest.raises(FileNotFoundError):
        run.score_cohort(tmp_path, tmp_path, 1, "blind")


def test_locked_selection_rejects_changed_validation_and_inference(
    tmp_path, monkeypatch
):
    """The validation fields, serialized model and inference code share one lock."""
    source = {"kernel": "first"}
    monkeypatch.setattr(run, "_sources", lambda: source)
    val = {"selected": "test", "validation": [1, 2]}
    run._signed(tmp_path / "validation.json", val)
    run._signed(
        tmp_path / "forecast.json",
        {
            "schema": "island-fluence-v3",
            "name": "test",
            "model": {"weights": [0.1]},
            "source_sha256": source,
            "validation_sha256": run._checksum(val),
        },
    )
    assert run.locked(tmp_path) == ("test", {"weights": [0.1]})
    run._signed(tmp_path / "validation.json", {**val, "validation": [3]})
    with pytest.raises(ValueError, match="Validation receipt"):
        run.locked(tmp_path)
    run._signed(tmp_path / "validation.json", val)
    source["kernel"] = "second"
    with pytest.raises(ValueError, match="code changed"):
        run.locked(tmp_path)


@pytest.mark.parametrize(
    ("schema", "name_key", "seal_key", "s_key", "c_key"),
    [
        ("island-fluence-v3", "name", "sha256", "s", "c"),
        ("island-fluence-v3-gadi", "selected", "checksum", "source", "capacity"),
    ],
)
def test_serve_accepts_both_fitted_bundles(
    tmp_path, monkeypatch, schema, name_key, seal_key, s_key, c_key
):
    """Both fitting pipelines serve new native inputs using the checked coefficients."""
    import json

    weights = {"rate": 0.5}
    obj = {"schema": schema, name_key: "trial", "source_sha256": {}, "model": weights}
    file = tmp_path / "weights.json"
    run.write(file, {**obj, seal_key: run._checksum(obj)})
    monkeypatch.setattr(run, "_sources", dict)

    def predictor(name, model, s, c, **params):
        assert name == "trial"
        return 1 - s / c * model["rate"], {"predicted_unabsorbed": float(s.sum() * 0.5)}

    monkeypatch.setattr(run.study, "predict_native", predictor)
    s, c = np.full((4, 4, 4), 0.1), np.ones((4, 4, 4))
    inp, out = tmp_path / "input.npz", tmp_path / "output.npz"
    np.savez(inp, **{s_key: s, c_key: c}, redshift=9.0)
    run.serve(file, inp, out, redshift=9.0, box_len=8.0, threads=1)
    with np.load(out) as result:
        np.testing.assert_allclose(result["xHI"], 0.95)
        assert json.loads(str(result["audit"]))[
            "predicted_unabsorbed"
        ] == pytest.approx(s.sum() / 2)
