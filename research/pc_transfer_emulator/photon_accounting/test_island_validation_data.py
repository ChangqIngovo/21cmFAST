"""Exercise physical campaign provenance, native dose restart and cache integrity."""

import csv
import json
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from . import (
    angular_check,
    angular_gadi,
    island_revision_gadi,
    island_teacher_path_audit,
    path_scan_gadi,
    path_scan_report,
    test_angular_checkpoint,
)
from . import final_teacher_check as teacher
from . import island_validation_data as data


def test_real_budget_index_and_archive_pins():
    """The checked-in audit covers both physical slope arms at all 144 IC-epochs."""
    assert data._ANGULAR == angular_gadi.COMPLETED_ANGULAR_COMMIT
    assert data._SCAN == angular_check.SCAN_COMMIT
    assert data._ORIGINAL == path_scan_gadi.BASE_COMMIT
    assert data._STUDY == island_revision_gadi.STUDY_COMMIT
    assert data._MATCHED == teacher.MATCHED_COMMIT
    audit = teacher.HERE.parent / "budget_match/results_l256/budget_audit.csv"
    with audit.open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["case"].startswith("matched_")]
    assert len(rows) == 288
    assert {
        (int(r["seed"]), float(r["z"]), r["case"].removeprefix("matched_"))
        for r in rows
    } == set(product(data.SEEDS, data.EPOCHS, data.ARMS))
    assert all(len(r["source_sha256"]) == len(r["native_sha256"]) == 64 for r in rows)


def test_preflight_reads_manifests_only(tmp_path):
    """Check every archive path while postponing array verification to workers."""
    matched = tmp_path / "pc_budget_match_L256_v1" / data._MATCHED
    base = tmp_path / "pc_angular_checks_L256_v1" / data._ANGULAR
    scan = tmp_path / "pc_path_scan_L256_v1" / data._SCAN
    parent = tmp_path / "runtime"
    parent.mkdir()
    for name in (
        "runtime.env",
        "compiler_path.txt",
        "python_path.txt",
        "native_source_path.txt",
    ):
        (parent / name).touch()
    shared = {"parent": str(parent), "matched": str(matched)}
    teacher.write(
        base / "campaign.json",
        dict(shared, commit=base.name, scan=str(scan), scan_commit=scan.name),
    )
    teacher.write(
        scan / "campaign.json",
        dict(
            shared,
            commit=scan.name,
            base=str(tmp_path / data._ORIGINAL),
            archive_commit=data._ORIGINAL,
        ),
    )
    teacher.write(
        matched / "reports/summary.json",
        {
            "commit": matched.name,
            "complete": True,
            "seeds": list(data.SEEDS),
            "redshifts": list(data.EPOCHS),
            "paired_epochs": 144,
        },
    )
    for key in product(data.SEEDS, data.EPOCHS, data.ARMS):
        folder = data._folder(matched, *key)
        folder.mkdir(parents=True)
        for name in ("native.npz", "stock_receipt.json", "match.json"):
            (folder / name).touch()
    plan = data.design(tmp_path)
    assert plan["matched"] == str(matched)
    assert plan["parent"] == str(parent)
    for z, period in product((6.4, 6.5), (1, 2, 3, 4, 6, 8)):
        folder, _, folded = data._archived(plan, 107031, z, "falling", (period, 96, 32))
        assert folded == (period > 2)
        assert folder.parent.name == (data._SCAN if folded else data._ORIGINAL)
    assert data._archived(plan, 107031, 6.4, "rising", (8, 384, 32)) is None
    assert data._archived(plan, 107031, 6.5, "rising", (8, 384, 64)) is None
    (matched / "native/fid_rising/seed107097/z6.325/native.npz").unlink()
    with pytest.raises(FileNotFoundError, match=r"z6\.325"):
        data.design(tmp_path)


def test_archived_pair_no_solve(tmp_path, monkeypatch):
    """Reconstruct both archived fields and reject swapped source hashes."""
    (base, scan, matched, _, case), expected = test_angular_checkpoint._pair(
        tmp_path, monkeypatch
    )
    plan = {"matched": matched, "base": base, "scan": scan}
    s, c = (np.arange(1, 65, dtype=dt).reshape((4,) * 3) for dt in ("f4", "f8"))
    meta = {
        "seed": case[0],
        "z": case[1],
        "arm": case[2],
        "archive_sha256": "native",
        "target_archive_sha256": "target",
        "ic_sha256": "ic",
        "arrays": {"c": teacher._digest(c), "s": teacher._digest(s)},
    }
    for order, truth in zip((96, 384), expected, strict=True):
        x, reserve, audit = data.reference(
            tmp_path, plan, *case, order, s, c, meta, 1, cached_only=True
        )
        np.testing.assert_array_equal(x, truth)
        assert reserve == pytest.approx((x * c).sum())
        assert audit["cached"]
        assert audit["method"] == "archived_native"
    meta["ic_sha256"] = "other"
    with pytest.raises(ValueError, match="Reference identity"):
        data.reference(tmp_path, plan, *case, 384, s, c, meta, 1)


def _tiny_inputs(tmp_path, monkeypatch, *, uniform=False):
    """Inject only a small stock grid and its matching archive receipt."""
    plan = {"matched": str(tmp_path / "matched")}
    case = (107097, 6.5, "rising") if uniform else (107097, 6.325, "falling")
    folder = data._folder(plan["matched"], *case)
    fields = {
        "s": np.zeros((4,) * 3, dtype="f4"),
        "c": np.ones((4,) * 3),
        "x": np.full((4,) * 3, 0.5, dtype="f4"),
    }
    fields["s"][0, 0, 0] = 61
    if uniform:
        fields["s"].fill(0.25)
    hashes = {k: teacher._digest(v) for k, v in fields.items()}
    teacher.write(folder / "stock_receipt.json", {"array_sha256": hashes})
    match = {
        "seed": case[0],
        "z": case[1],
        "scenario": f"fid_{case[2]}",
        "archive_sha256": "native",
        "initial_density_sha256": "ic",
        "target_archive_sha256": "target",
        "budget_target_mean": float(fields["s"].mean()),
        "budget_matched_mean": float(fields["s"].mean()),
        "yield_factor": 0.5,
    }
    anchor = {
        "native_sha256": "native",
        "source_sha256": hashes["s"],
        "pc_xHI_mass": 0.75,
        "pc_xHI_volume": 0.75,
    }
    monkeypatch.setitem(path_scan_report.GEOMETRY, "dimension", 4)
    monkeypatch.setattr(teacher.native, "read_match", lambda _: match)
    monkeypatch.setattr(teacher, "_load", lambda *_: fields)
    monkeypatch.setattr(teacher, "_anchor", lambda *_: anchor)
    return plan, case, data.inputs(plan, *case)


@pytest.mark.parametrize(
    ("period", "order", "doses", "variant", "folded"),
    [
        (1, 96, 32, "production", False),
        (1, 96, 64, "doses", False),
        (1, 384, 32, "directions", False),
        (2, 96, 32, "path", False),
        (4, 96, 32, "path4", True),
        (8, 1536, 32, "path8_d1536", True),
    ],
)
def test_native_historical_controls(
    tmp_path, monkeypatch, period, order, doses, variant, folded
):
    """Round-trip the original on-disk formats, including the tiled 2L control."""
    plan, case, arrays = _tiny_inputs(tmp_path, monkeypatch, uniform=True)
    plan.update(
        original=str(tmp_path / data._ORIGINAL),
        scan=str(tmp_path / data._SCAN),
        study=str(tmp_path / data._STUDY),
    )
    root = "study" if order == 1536 else "scan" if folded else "original"
    folder = Path(plan[root])
    name = f"seed107097_z6.5_rising_{variant}"
    teacher._run_settings(
        folder,
        Path(plan["matched"]),
        name,
        1,
        *case,
        variant,
        (period, order, doses),
        folded=folded,
    )
    if order == 1536:
        x, reserve, audit = data.fine_anchor(plan, *case, *arrays)
    else:
        x, reserve, audit = data.reference(
            tmp_path,
            plan,
            *case,
            order,
            *arrays,
            1,
            periods=period,
            doses=doses,
            cached_only=True,
        )
    assert audit["path"] == str(folder / name)
    assert audit["cached"]
    assert audit["method"] == "archived_native"
    assert reserve == pytest.approx(0, abs=2e-10)
    np.testing.assert_allclose(x, 0.75)


def test_successor_anchor(tmp_path, monkeypatch):
    """Accept only a signed path-audit control tied to the original native field."""
    plan, case, (s, c, meta) = _tiny_inputs(tmp_path, monkeypatch, uniform=True)
    study = tmp_path / "study" / data._STUDY
    root = data._fine_root(tmp_path, study)
    plan.update(base=tmp_path / data._ANGULAR, fine=root, study=study)
    assert data.fine_anchor(plan, *case, s, c, meta) is None
    teacher.write(
        root / "campaign.json",
        {
            "commit": root.name,
            "study": str(study),
            "seed": 107097,
            "redshift": 6.5,
            "periods": [8, 12, 16],
            "directions": 1536,
            "doses": 32,
        },
    )
    teacher._run_settings(
        plan["base"],
        Path(plan["matched"]),
        "seed107097_z6.5_rising_path8_d384",
        1,
        *case,
        "path8_d384",
        (8, 384, 32),
        folded=True,
    )
    identity = island_teacher_path_audit._identity("historical", "rising", s, c, 8)
    folder = root / "historical/rising/path8"
    folder.mkdir(parents=True)
    teacher._solve_doses(
        s, c, 6.5, 256, (8, 1536, 32), 1, folder, identity, folded=True
    )
    x, ledger = island_teacher_path_audit._state(
        folder / "checkpoint.npz", s, c, identity
    )
    row = {"identity": identity, "field_sha256": teacher._digest(x), **ledger}
    teacher.write(folder / "result.json", dict(row, checksum=teacher._checksum(row)))
    monkeypatch.setattr(
        teacher.solver, "build_identity", lambda **_k: pytest.fail("compiled")
    )
    result, reserve, audit = data.fine_anchor(plan, *case, s, c, meta)
    np.testing.assert_array_equal(result, x)
    assert reserve == ledger["escaped"] + ledger["pending"]
    assert audit["method"] == "archived_native_path"
    manifest = json.loads((root / "campaign.json").read_text())
    teacher.write(root / "campaign.json", dict(manifest, seed=107031))
    with pytest.raises(ValueError, match="Incompatible path"):
        data.fine_anchor(plan, *case, s, c, meta)


def test_missing_archived_path_rebuilds_in_fresh_work(tmp_path, monkeypatch):
    """Never write to old archives or silently replace a corrupt result."""
    plan, case, arrays = _tiny_inputs(tmp_path, monkeypatch, uniform=True)
    plan["scan"] = tmp_path / data._SCAN
    archive = plan["scan"] / "seed107097_z6.5_rising_path8"
    archive.mkdir(parents=True)
    old = archive / "checkpoint.npz"
    old.write_bytes(b"unpublished historical checkpoint")
    work = tmp_path / "new-revision"
    args = (work, plan, *case, 96, *arrays, 1)
    with pytest.raises(FileNotFoundError):
        data.reference(*args, cached_only=True)
    assert not work.exists()
    x, _, audit = data.reference(*args)
    assert Path(audit["path"]).is_relative_to(work)
    assert audit["method"] == "folded_native"
    assert not audit["cached"]
    assert old.read_bytes() == b"unpublished historical checkpoint"
    assert not (archive / "result.json").exists()
    cached, _, info = data.reference(*args, cached_only=True)
    assert info["cached"]
    np.testing.assert_array_equal(cached, x)
    teacher.write(archive / "result.json", {"checksum": "corrupt"})
    with pytest.raises(ValueError, match="Invalid result checksum"):
        data.reference(*args)


def test_input_pair_isolation(tmp_path, monkeypatch):
    """The pair requires the same IC, density, target and measured budget."""
    plan, case, (s, c, a) = _tiny_inputs(tmp_path, monkeypatch)
    assert a["alpha_esc"] == -0.5
    assert a["log10_fesc10"] == -1.22
    np.testing.assert_array_equal(data.stock_es(plan, a), 0.5)
    with pytest.raises(ValueError, match="Stock ES"):
        data.stock_es(plan, dict(a, archive_sha256="wrong"))
    b = {**a, "arm": "rising", "alpha_esc": 0.5}
    data.check_pair(a, b)
    for failure in (
        {"ic_sha256": "different"},
        {"arrays": {"c": "different"}},
        {"target_archive_sha256": "different"},
        {"budget_matched_mean": 0.8},
    ):
        with pytest.raises(ValueError, match="Unmatched"):
            data.check_pair(a, {**b, **failure})
    with pytest.raises(ValueError, match="Changed source"):
        data.reference(tmp_path, plan, *case, 96, s * 2, c, a, 1)
    with pytest.raises(FileNotFoundError):
        data.reference(tmp_path, plan, *case, 96, s, c, a, 1, cached_only=True)


def test_native_checkpoint_pause_and_reuse(tmp_path, monkeypatch):
    """Stop the actual folded kernel after one dose, resume, then check corruption."""
    plan, case, arrays = _tiny_inputs(tmp_path, monkeypatch)
    work = tmp_path / "revision"
    args = (work, plan, *case, 96, *arrays, 1)
    ticks = iter([99, 101])
    monkeypatch.setattr(teacher, "time", SimpleNamespace(time=lambda: next(ticks)))
    monkeypatch.setenv("PC_VALIDATION_STOP", "100")
    with pytest.raises(TimeoutError, match="after dose 1/32"):
        data.reference(*args)
    monkeypatch.delenv("PC_VALIDATION_STOP")
    x, reserve, audit = data.reference(*args)
    assert not audit["cached"]
    assert audit["relative_photon_residual"] < 2e-10
    assert 0 <= x.min() <= x.max() <= 1
    assert (1 - x).sum() + reserve == pytest.approx(61, rel=2e-10)
    monkeypatch.setattr(
        teacher, "_run_settings", lambda *_a, **_k: pytest.fail("reran")
    )
    reopened, inventory, cached = data.reference(*args)
    np.testing.assert_array_equal(reopened, x)
    assert cached["cached"]
    assert inventory == reserve
    checkpoint = Path(audit["path"]) / "checkpoint.npz"
    with np.load(checkpoint, allow_pickle=False) as cp:
        ions, state = cp["ions"], cp["state"]
    teacher.archive(checkpoint, ions=ions * 0.9, state=state)
    with pytest.raises(ValueError, match="intact final dose"):
        data.reference(*args)
