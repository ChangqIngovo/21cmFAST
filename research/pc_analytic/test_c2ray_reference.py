"""Checks for the pinned hydrogen-only C2-Ray comparison adapter."""

import os
from pathlib import Path

import numpy as np
import pytest

from .c2ray_reference import PINNED_FILES, _safe_subbox_size, run, verify_upstream


def test_reject_changed_upstream(tmp_path: Path) -> None:
    """A directory without the pinned upstream bytes is not a reference."""
    with pytest.raises(ValueError, match="Pinned pyC2Ray"):
        verify_upstream(tmp_path)


@pytest.mark.parametrize("sigma", [0.0, -1.0, float("nan")])
def test_reject_invalid_cross_section(sigma: float, tmp_path: Path) -> None:
    """Opacity is explicit and must have physical units and a positive value."""
    a = np.ones((4, 4, 4))
    with pytest.raises(ValueError, match="sigma_cm2"):
        run(
            a,
            a,
            box_len=1.0,
            redshift=8.0,
            nH_mean_comoving_cm3=2e-7,
            sigma_cm2=sigma,
            workdir=tmp_path,
        )


def test_pinned_source_manifest() -> None:
    """The actual transport, chemistry and license are all pinned."""
    assert set(PINNED_FILES) == {
        "LICENSE",
        "src/c2ray/photorates.f90",
        "src/c2ray/raytracing.f90",
        "src/c2ray/chemistry.f90",
    }


@pytest.mark.parametrize(
    ("dimension", "requested", "expected"),
    [(8, 2, 2), (16, 2, 2), (8, 1, 8), (10, 2, 10), (9, 2, 2)],
)
def test_subboxes_reach_both_native_domain_edges(
    dimension: int, requested: int, expected: int
) -> None:
    """The upstream asymmetric even-grid bounds must not lose their last plane."""
    assert _safe_subbox_size(dimension, requested) == expected


@pytest.mark.skipif(
    not os.environ.get("PC_C2RAY_SOURCE"),
    reason="requires the pinned pyC2Ray source and Fortran compiler",
)
def test_actual_native_zero_and_weak_source(tmp_path: Path) -> None:
    """The compiled upstream kernel preserves a dark field and absorbs weak UV."""
    capacity = np.ones((8, 8, 8))
    source = np.zeros_like(capacity)
    common = {
        "box_len": 4.0,
        "redshift": 8.0,
        "nH_mean_comoving_cm3": 2e-7,
        "sigma_cm2": 2.7e-18,
        "exposure_steps": 8,
        "upstream": Path(os.environ["PC_C2RAY_SOURCE"]),
    }
    dark = run(source, capacity, workdir=tmp_path / "dark", **common)
    np.testing.assert_array_equal(dark["ionized"], source)
    source[4, 4, 4] = 0.2
    lit = run(source, capacity, workdir=tmp_path / "lit", **common)
    assert lit["audit"]["complete"]
    assert lit["audit"]["native_transport_algorithm_unchanged"]
    assert 0.19 < lit["ionized"].sum() < 0.21
    assert np.all((lit["ionized"] >= 0) & (lit["ionized"] <= capacity))
    source[1, 1, 1] = 0.1
    two = run(source, capacity, workdir=tmp_path / "two", **common)
    np.testing.assert_allclose(two["ionized"][1, 1, 1], 0.1, atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(two["ionized"][4, 4, 4], 0.2, atol=1e-6, rtol=1e-6)
    changed_duration = run(
        source, capacity, workdir=tmp_path / "duration", exposure_seconds=1e12, **common
    )
    np.testing.assert_allclose(
        changed_duration["ionized"], two["ionized"], atol=2e-12, rtol=2e-12
    )
    full_cube = run(
        source,
        capacity,
        workdir=tmp_path / "full_cube",
        subbox_size=8,
        loss_fraction=0.0,
        **common,
    )
    np.testing.assert_allclose(
        full_cube["ionized"], two["ionized"], atol=2e-12, rtol=2e-12
    )
    assert two["audit"]["subbox_size_actual"] == 2
    assert two["audit"]["subbox_loss_fraction_requested"] == 1e-10


@pytest.mark.skipif(
    not os.environ.get("PC_C2RAY_SOURCE"),
    reason="requires the pinned pyC2Ray source and Fortran compiler",
)
def test_preconditioned_native_fixed_point(tmp_path: Path) -> None:
    """The iterative guess must preserve ray tracing, chemistry and input bytes."""
    rng = np.random.default_rng(37)
    capacity = rng.uniform(0.7, 1.3, size=(4, 4, 4))
    source = rng.uniform(0.3, 0.95, size=capacity.shape)
    options = {
        "box_len": 32,
        "redshift": 7,
        "nH_mean_comoving_cm3": 2e-7,
        "sigma_cm2": 2.7e-18,
        "exposure_steps": 4,
        "tolerance": 1e-9,
        "max_iterations": 10000,
    }
    baseline = run(source, capacity, workdir=tmp_path / "original", **options)
    fast = run(
        source, capacity, workdir=tmp_path / "accelerated", precondition=True, **options
    )
    assert baseline["audit"]["input_sha256"] == fast["audit"]["input_sha256"]
    assert not baseline["audit"]["opacity_preconditioned"]
    assert fast["audit"]["opacity_preconditioned"]
    assert fast["audit"]["iterations"] < baseline["audit"]["iterations"]
    np.testing.assert_allclose(fast["xHI"], baseline["xHI"], atol=2e-7, rtol=0)


@pytest.mark.skipif(
    not os.environ.get("PC_C2RAY_SOURCE"),
    reason="requires the pinned pyC2Ray source and Fortran compiler",
)
def test_native_trace_tiles_and_full_domain_fallback(tmp_path: Path) -> None:
    """A wrapped short trace and a bright full-domain fallback preserve the field."""
    capacity = np.random.default_rng(17).uniform(0.8, 1.2, size=(8, 8, 8))
    source = np.zeros_like(capacity)
    source[0, 0, 0] = 0.2
    source[6, 1, 5] = 2500.0
    options = {
        "box_len": 32,
        "redshift": 7,
        "nH_mean_comoving_cm3": 2e-7,
        "sigma_cm2": 2.7e-18,
        "exposure_steps": 8,
        "tolerance": 1e-7,
        "max_iterations": 10000,
        "precondition": True,
    }
    full = run(source, capacity, workdir=tmp_path / "parent", **options)
    tiled = run(
        source, capacity, workdir=tmp_path / "tiles", tile_sources=True, **options
    )
    assert tiled["audit"]["input_sha256"] == full["audit"]["input_sha256"]
    assert tiled["audit"]["tile_accepted_source_calls"] > 0
    assert tiled["audit"]["full_domain_source_calls"] > 0
    np.testing.assert_allclose(tiled["xHI"], full["xHI"], atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(
        tiled["photoionization_rate_s"],
        full["photoionization_rate_s"],
        atol=1e-30,
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        tiled["audit"]["native_traced_surface_loss_photons"],
        full["audit"]["native_traced_surface_loss_photons"],
        atol=1e-12,
        rtol=1e-12,
    )


@pytest.mark.parametrize(
    ("threads", "error"),
    [(0, ValueError), (33, ValueError), (1.5, TypeError), (True, TypeError)],
)
def test_source_thread_range(threads: float | bool, error: type[Exception]) -> None:
    """Reject invalid worker counts before building the native tracer."""
    from .c2ray_reference import _driver_options

    with pytest.raises(error, match="source_threads"):
        _driver_options(precondition=True, tile_sources=True, source_threads=threads)


@pytest.mark.skipif(
    not os.environ.get("PC_C2RAY_SOURCE"),
    reason="requires the pinned pyC2Ray source and GNU Fortran with OpenMP",
)
@pytest.mark.parametrize("tiles", [True, False])
def test_source_threads_match_serial(tmp_path: Path, tiles: bool) -> None:
    """Private worker columns and the ordered sum preserve fields and photon counters."""
    rng = np.random.default_rng(29)
    capacity = rng.uniform(0.7, 1.3, size=(8, 8, 8))
    source = rng.uniform(0.03, 0.43, size=capacity.shape)
    source[0, 6, 1] = 54.0
    options = {
        "box_len": 32,
        "redshift": 7,
        "nH_mean_comoving_cm3": 2e-7,
        "sigma_cm2": 2.7e-18,
        "exposure_steps": 4,
        "tolerance": 1e-8,
        "max_iterations": 1000,
        "tile_sources": tiles,
        "precondition": True,
    }
    baseline = run(source, capacity, threads=32, workdir=tmp_path / "serial", **options)
    assert baseline["audit"]["actual_threads"] == 1
    assert "-fopenmp" not in baseline["provenance"]["identity"]["flags"]
    for count in (2, 4):
        threaded = run(
            source,
            capacity,
            source_threads=count,
            workdir=tmp_path / f"t{count}",
            **options,
        )
        audit = threaded["audit"]
        assert audit["actual_threads"] == audit["requested_source_threads"] == count
        assert "-fopenmp" in threaded["provenance"]["identity"]["flags"]
        assert audit["input_sha256"] == baseline["audit"]["input_sha256"]
        np.testing.assert_allclose(threaded["xHI"], baseline["xHI"], atol=2e-12, rtol=0)
        for key in (
            "ionized_total",
            "native_primary_rate_integral",
            "native_traced_surface_loss_photons",
        ):
            err = abs(audit[key] - baseline["audit"][key]) / audit["photon_total"]
            assert err < 1e-12


@pytest.mark.skipif(
    not os.environ.get("PC_C2RAY_SOURCE"),
    reason="requires the pinned pyC2Ray source and GNU Fortran with OpenMP",
)
def test_truncated_source_team_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A constrained runtime must report the real team size instead of silently proceeding."""
    monkeypatch.setenv("OMP_THREAD_LIMIT", "1")
    a = np.ones((4, 4, 4))
    with pytest.raises(RuntimeError, match="C2-Ray reference failed"):
        run(
            a,
            a,
            box_len=32,
            redshift=7,
            nH_mean_comoving_cm3=2e-7,
            sigma_cm2=2.7e-18,
            exposure_steps=2,
            workdir=tmp_path,
            source_threads=2,
        )
    assert (
        "Requested source threads=2, actual OpenMP team=1"
        in (tmp_path / "native.log").read_text()
    )
