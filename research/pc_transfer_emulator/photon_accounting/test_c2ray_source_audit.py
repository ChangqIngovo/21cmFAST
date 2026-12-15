"""Reconstruct a matched v1 source history using the archived binary layout."""

import json
from dataclasses import replace

import numpy as np
import pytest

from research.pc_evolution.native_history import array_hash, native_hubble
from research.pc_transfer_emulator.native_replay import replay

from . import c2ray_inputs as inputs
from .c2ray_source_audit import archived_means, source_audit
from .test_c2ray_matched import _history


def _archive(tmp_path, sources=None):
    h = _history()
    s = h.sources if sources is None else sources
    h = replace(
        h,
        sources=s,
        targets=s.mean(axis=(1, 2, 3)),
        reference_z=None,
        capacity=np.broadcast_to(h.capacity, s.shape),
    )
    path = tmp_path / "input.bin"
    m = inputs.prepare(h, path, mode="matched", box_len=32, evolving=True)
    return path, m, h


def test_moving_sources(tmp_path):
    path, m, h = _archive(tmp_path)
    result = source_audit(path, m, h)
    json.dumps(result, allow_nan=False)
    first, second, third = result["steps"]
    assert first["startup"] and first["sfr_photons"] is None
    assert first["archived_photons"] == pytest.approx(m["mean_native_cell_nuclei"])
    assert not second["startup"]
    cosmo, star = inputs.template()
    a, b, c = [native_hubble(z, cosmo) / star for z in h.redshifts]
    cell = m["mean_native_cell_nuclei"]
    assert second["sfr_photons"] == pytest.approx(
        cell * (a + 2 * b) * m["steps"][1]["dt_seconds"] / 2
    )
    assert third["sfr_photons"] == pytest.approx(
        cell * (2 * b + 3 * c) * m["steps"][2]["dt_seconds"] / 2
    )
    assert third["cumulative_coeval_tv"] == pytest.approx((1 + a / (a + 2 * b)) / 3)
    summary = result["summary"]
    assert summary["max_interval_shape_tv"] < 1e-14
    assert summary["archived_post_startup_photons"] == pytest.approx(2 * cell)
    assert summary["archived_over_sfr_post_startup"] > 1
    assert 0 < summary["final_cumulative_coeval_r"] < 1


def test_archived_means_exclude_startup():
    rows = list(archived_means())
    assert len(rows) == 3 * 2 * 47
    at65 = [r for r in rows if r[2] == 6.5]
    assert len(at65) == 6
    assert all(2.916 < r[-1] < 2.923 for r in at65)
    assert at65[0][3:5] == pytest.approx(
        (0.9550222953764254, 0.32711943071260485), rel=1e-12
    )


@pytest.mark.parametrize("level", [0.0, 1.0])
def test_no_increment_and_constant_maps(tmp_path, level):
    path, m, h = _archive(tmp_path, np.full_like(_history().sources, level))
    result = source_audit(path, m, h)
    json.dumps(result, allow_nan=False)
    assert result["summary"]["final_cumulative_coeval_r"] is None
    assert result["steps"][1]["interval_shape_tv"] is None
    assert result["summary"]["archived_over_sfr_post_startup"] == (0 if level else None)


@pytest.mark.parametrize(
    "change", ["clock", "position", "spatial", "amount", "units", "gas"]
)
def test_reject_consistently_rehashed_errors(tmp_path, change):
    path, m, h = _archive(tmp_path)
    blob = bytearray(path.read_bytes())
    # Header, state, physical controls, then two xyz positions.
    pos = np.frombuffer(blob, "<i4", count=6, offset=88).reshape(2, 3)
    dt = np.frombuffer(blob, "<f8", count=1, offset=88 + 24 + 8 * 16**3)
    last = np.frombuffer(blob, "<f8", count=2, offset=len(blob) - 16)
    if change == "clock":
        dt[0] *= 1.1
    elif change == "position":
        pos[0] = pos[1]
        m["source_positions_sha256"] = array_hash(pos)
    elif change == "spatial":
        last[:] = last[::-1]
    elif change == "amount":
        last *= 0.9
    elif change == "gas":
        np.frombuffer(blob, "<f8", count=1, offset=88 + 24)[0] *= 1.1
    else:
        m["mean_native_cell_nuclei"] *= 1.1
    path.write_bytes(blob)
    m["input_sha256"] = replay.digest(path)
    m["steps"][-1]["source_rates_sha256"] = array_hash(last)
    with pytest.raises(
        ValueError, match="clock|positions|distribution|increment|nuclei"
    ):
        source_audit(path, m, h)
