"""Synthetic tests of native equal-grid ES and RT diagnostics."""

import csv
import json

import numpy as np
import pytest

from research.pc_transfer_emulator.photon_accounting import c2ray_es_compare as analysis


def _groups(n):
    z = np.array([20.0, 8.0, 7.0, 3.0])
    pattern = np.sin(2 * np.pi * np.indices((n, n, n))[0] / n)
    rho = 1 + np.linspace(0.01, 0.12, len(z))[:, None, None, None] * pattern
    groups = {}
    for arm in analysis.panel.ARMS:
        for solver in analysis.SOLVERS:
            end = 0.41 if (arm, solver) == ("rising", "RT") else 0.1
            mean_x = np.array([0.92, 0.72, 0.48, end])
            x = (mean_x[:, None, None, None] + 0.066 * pattern).astype("f4")
            groups[arm, solver] = {
                "z": z,
                "xHI": x,
                "capacity": rho,
                "neutral": x * rho,
                "native_totrec": np.ones(len(z)),
                "native_recomions": np.zeros(len(z)),
                "dt_seconds": np.ones(len(z)) * 1e15,
                "metadata": {"initial_total_nuclei": 100.0},
            }
    return groups


@pytest.mark.parametrize("n", [16, 24, 32])
def test_equal_mesh_matching(tmp_path, n):
    results = analysis.measure(_groups(n), tmp_path, 128, 107031, equal_grid=True)
    history, summary, power, maps, paths, fine = results
    assert len(history) == 4 * 4
    assert len(summary) == 11
    assert len(power) == 11 * (n // 2)
    assert len(paths) == 11 * 9
    assert not fine and not (tmp_path / "native_es_slices.npz").exists()
    assert maps["rising", "RT", 0.5][0].shape == (n,) * 3
    assert maps["rising", "RT", 0.5][0].mean() == pytest.approx(0.5)
    assert ("rising", "RT", 0.3) not in maps
    (missing,) = json.loads((tmp_path / "unmatched.json").read_text())
    assert missing["target"] == 0.3 and missing["solver"] == "RT"
    if n == 24:
        pytest.importorskip("matplotlib")
        from research.pc_transfer_emulator.photon_accounting import (
            c2ray_es_plots as plots,
        )

        plots.plot_all(tmp_path, *results, seed=107031, equal_grid=True)
        assert (tmp_path / "comparison.pdf").read_bytes().startswith(b"%PDF")
        assert len(list(tmp_path.glob("*.png"))) == 9
        assert not list(tmp_path.glob("resolution_*.png"))


def test_no_crossing_still_preserves_all_coevals(tmp_path):
    groups = _groups(16)
    for fields in groups.values():
        fields["xHI"] = np.ones_like(fields["capacity"])
        fields["neutral"] = fields["capacity"]
    results = analysis.measure(groups, tmp_path, 128, 107031, equal_grid=True)
    assert not any(results[1:])
    assert len(json.loads((tmp_path / "unmatched.json").read_text())) == 12
    with (tmp_path / "power_history.csv").open() as f:
        assert len(list(csv.DictReader(f))) == 16 * 8
    with (tmp_path / "matches.csv").open() as f:
        assert "target" in next(csv.reader(f))
    pytest.importorskip("matplotlib")
    from research.pc_transfer_emulator.photon_accounting import c2ray_es_plots as plots

    fig = plots._sinks(results[0])
    try:
        fig.canvas.draw()
        assert fig.axes[1].get_yscale() == "linear"
    finally:
        plots.plt.close(fig)


@pytest.mark.parametrize("key", ["capacity", "xHI", "z"])
def test_equal_mesh_requires_shared_spacetime_grid(tmp_path, key):
    groups = _groups(16)
    fields = groups["falling", "RT"]
    fields[key] = fields[key][1:]
    with pytest.raises(ValueError, match="identical native"):
        analysis.measure(groups, tmp_path, 128, 107031, equal_grid=True)


def test_highest_path_density_in_last_column():
    pytest.importorskip("matplotlib")
    from research.pc_transfer_emulator.photon_accounting import c2ray_es_plots as plots

    paths = [
        {
            "target": t,
            "phase": "HI",
            "sample": "matched",
            "arm": "falling",
            "solver": "RT",
            "log_centres_cMpc": [1, 2],
            "dP_dlnR": [0.01, peak],
        }
        for t, peak in zip(analysis.TARGETS, (0.1, 0.2, 0.9), strict=True)
    ]
    fig = plots._morphology(paths, True, n=24)
    try:
        assert fig.axes[5].get_ylim()[1] > 0.9
    finally:
        plots.plt.close(fig)
