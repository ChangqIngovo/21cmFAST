"""Read the existing L256 C²-Ray pilot for the paired stock-ES comparison."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from . import c2ray_inputs as inputs
from . import c2ray_matched as matched
from . import c2ray_original as control


def _check_sources(pair):
    """Bind both source histories to the frozen audit before comparing runs."""
    audit = inputs.audit_rows(pair["seed"])
    ic = pair["inputs"][0]["falling"]["ic_sha256"]
    for epoch in pair["inputs"]:
        for arm, entry in epoch.items():
            ref = audit[entry["z"], "matched_" + arm]
            flat = audit[entry["z"], "original_flat"]
            if (
                entry["ic_sha256"] != ic
                or entry["archive_sha256"] != ref["native_sha256"]
                or entry["arrays"]["s"] != ref["source_sha256"]
                or entry["target_archive_sha256"] != flat["native_sha256"]
                or not math.isclose(
                    entry["budget_target_mean"],
                    float(flat["mean_source"]),
                    rel_tol=2e-12,
                )
            ):
                raise ValueError(
                    "C²-Ray pilot source history differs from the frozen audit"
                )
    return ic


def load_rt(root: str | Path) -> dict:
    """Return verified per-arm endpoint fields and native interval diagnostics.

    Arrays use (epoch, x, y, z). The pilot stores proper gas density at the
    time midpoint of each interval and endpoint ionization fractions. Only
    1 + delta is shared across these two times in the frozen-density model.

    The locked files_for_3D/photonstatistics.f90 total_rates multiplies by
    volume and dt. native_totrec is the raw non-reionizing recombination
    statistic (H II plus 0.04 of the He II term). native_recomions estimates
    ionizations due to He recombination radiation. They use global coefficients
    and are separate interval counts, not species-resolved chemistry integrals.
    """
    root = Path(root)
    # The recorded pilot used 32 workers. This only checks the stored layout.
    cases, pair, report = control._read_pilot(root, workers=32)
    ic = _check_sources(pair)
    cosmo, _ = inputs.template()
    out = {}
    for arm, (_, manifest, capacity, state) in cases.items():
        summary = report["arms"][arm]
        transport = json.loads((root / arm / "transport.json").read_text())
        ledger = matched._ledger(transport)
        if (
            len(transport["steps"]) != len(state["steps"])
            or ledger != summary["ledger"]
            or not summary["state_checks_passed"]
        ):
            raise ValueError("Inconsistent C²-Ray state or ledger record")
        y = cosmo["Y_He"]
        control._require(
            manifest,
            h=cosmo["hlittle"],
            omega_m=cosmo["OMm"],
            omega_b=cosmo["OMb"],
        )
        if not math.isclose(
            manifest["helium_number_fraction"], y / (4 - 3 * y), rel_tol=2e-12
        ):
            raise ValueError("Inconsistent C²-Ray helium abundance")
        fields = state["fields"]
        diagnostics = {
            key: np.array([step[key] for step in state["steps"]])
            for key in (
                "dt_seconds",
                "redshift_mid",
                "proper_box_cm",
                "emitted_photons",
                "native_totrec",
                "native_recomions",
            )
        }
        if (
            (diagnostics["dt_seconds"] <= 0).any()
            or (diagnostics["native_totrec"] < 0).any()
            or (diagnostics["native_recomions"] < 0).any()
        ):
            raise ValueError("Invalid C²-Ray interval count or duration")
        cell_volume = (diagnostics["proper_box_cm"] / manifest["dimension"]) ** 3
        if not np.allclose(
            fields["density_total_cm3"] * cell_volume[:, None, None, None],
            capacity * manifest["mean_native_cell_nuclei"],
            rtol=2e-12,
            atol=0,
        ):
            raise ValueError("C²-Ray density is inconsistent with the frozen gas map")
        out[arm] = {
            "z": np.array([step["redshift_end"] for step in manifest["steps"]]),
            "xHI": 1.0 - fields["xHII"],
            "capacity": np.broadcast_to(capacity, fields["xHII"].shape),
            "density_mid_cm3": fields["density_total_cm3"],
            **{k: fields[k] for k in ("temperature_K", "xHeII", "xHeIII")},
            **diagnostics,
            "metadata": {
                **{
                    k: manifest[k]
                    for k in (
                        "input_sha256",
                        "dimension",
                        "box_len_cMpc",
                        "reference_z",
                        "helium_number_fraction",
                        "clumping_factor",
                        "initial_total_nuclei",
                        "blackbody_temperature_K",
                        "h",
                        "omega_b",
                        "omega_m",
                    )
                },
                "seed": pair["seed"],
                "ic_sha256": ic,
                "revision": pair["revision"],
                "c2ray_commit": pair["c2ray_commit"],
                "native_output_sha256": summary["native_output_sha256"],
                "ledger_passed": ledger["passed"],
                "ledger": ledger,
            },
        }
    if report["ledger_passed"] != all(
        a["metadata"]["ledger_passed"] for a in out.values()
    ):
        raise ValueError("Inconsistent paired C²-Ray ledger status")
    return out
