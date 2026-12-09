"""Check source identities, disjoint high-angle holdouts and reserve provenance."""

import json
from pathlib import Path

import numpy as np
import pytest

from . import final_teacher_check as teacher
from . import island_generalization as earlier
from . import island_multifidelity_data as data
from . import island_pilot as pilot


def _checkpoint(root: Path, seed: int, *, pending: float = 2.0):
    source, capacity = pilot._draw(seed)
    emitted = float(source.sum(dtype=np.longdouble))
    absorbed = emitted - 3.0 - pending
    ions = capacity * (absorbed / float(capacity.sum(dtype=np.longdouble)))
    state = {
        "identity": data._identity(seed, 1536, source, capacity),
        "completed": 32,
        "escaped": 3.0,
        "pending": pending,
        "ions_sha256": teacher._digest(ions),
    }
    path = root / f"seed{seed}" / "d1536" / "checkpoint.npz"
    path.parent.mkdir(parents=True)
    np.savez(
        path,
        ions=ions,
        state=json.dumps(dict(state, checksum=teacher._checksum(state))),
    )
    return path, state, ions


def test_protocol_and_reserve_from_committed_inventory(tmp_path):
    """Independent heldouts must use the archive's actual escaped and pending photons."""
    assert set(data.BLIND).isdisjoint(
        (*earlier.TRAIN, *earlier.VALIDATION, *earlier.BLIND, pilot.BLIND)
    )
    seed = data.TRAIN[0]
    _checkpoint(tmp_path, seed)
    ledger = data.ledger(tmp_path, seed)
    assert ledger["unabsorbed"] == 5.0
    assert ledger["pending"] == 2.0
    assert ledger["escaped"] == 3.0
    assert ledger["absorbed"] + 5.0 == pytest.approx(ledger["emitted"], rel=1.0e-13)
    assert ledger["relative_residual"] < 1e-13


def test_reject_corrupt_inventory_or_unfinished_label(tmp_path):
    """No data are written or completed when a reported teacher is corrupt."""
    seed = data.BLIND[0]
    path, state, ions = _checkpoint(tmp_path, seed)
    np.savez(
        path,
        ions=ions * 0.9,
        state=json.dumps(dict(state, checksum=teacher._checksum(state))),
    )
    with pytest.raises(ValueError, match="checkpoint"):
        data.ledger(tmp_path, seed)
    state["completed"] = 31
    np.savez(
        path,
        ions=ions,
        state=json.dumps(dict(state, checksum=teacher._checksum(state))),
    )
    with pytest.raises(ValueError, match="checkpoint"):
        data.ledger(tmp_path, seed)
    assert not (path.parent.parent / "xhi1536.npz").exists()


def test_prefix_counts_only_emitted_doses_and_never_fills_gaps(tmp_path):
    """A partially emitted photon source has a distinct ledger and fixed capacity."""
    seed = data.TRAIN[0]
    final, state, ions = _checkpoint(tmp_path, seed)
    source, _ = pilot._draw(seed)
    # Keep precisely the emitted part of the budget, scaling each reservoir.
    ions *= 0.5
    state.update(
        completed=16,
        escaped=0.5 * state["escaped"],
        pending=0.5 * state["pending"],
        ions_sha256=teacher._digest(ions),
    )
    p = final.parent / "prefix"
    p.mkdir()
    np.savez(
        p / "dose16.npz",
        ions=ions,
        state=json.dumps(dict(state, checksum=teacher._checksum(state))),
    )
    _, receipt = data.prefix(tmp_path, seed, 16)
    assert receipt["emitted"] == pytest.approx(float(source.sum()) / 2)
    assert receipt["relative_residual"] < 1e-13
    with pytest.raises(FileNotFoundError):
        data.prefix(tmp_path, seed, 24)
    assert set(data.CONFIRM).isdisjoint(
        (*data.BLIND, *earlier.BLIND, *data.TRAIN, *data.VALIDATION)
    )


def test_native_prefix_receipts_preserve_the_final_solution(tmp_path):
    """Retaining a dose leaves the integrated solution identical and signs the emitted prefix."""
    c = np.ones((2,) * 3)
    s = np.zeros_like(c)
    s[0, 0, 0] = 6.8
    work = tmp_path / "retained"
    work.mkdir()
    args = (s, c, 6.5, 4.0, (8, 96, 4), 1)
    saved, audit = teacher._solve_doses(
        *args, work, {"test": "retain"}, folded=True, retain_doses=(2,)
    )
    plain, plain_audit = teacher._solve_doses(
        *args, tmp_path, {"test": "retain"}, folded=True
    )
    np.testing.assert_array_equal(saved, plain)
    assert audit == plain_audit
    with np.load(work / "prefix" / "dose02.npz", allow_pickle=False) as archive:
        state = json.loads(str(archive["state"]))
        checksum = state.pop("checksum")
        assert checksum == teacher._checksum(state)
        assert state["completed"] == 2
        assert state["ions_sha256"] == teacher._digest(archive["ions"])
        assert archive["ions"].sum() + state["escaped"] + state[
            "pending"
        ] == pytest.approx(3.4, abs=1e-12)
    assert not (work / "prefix" / "dose01.npz").exists()
