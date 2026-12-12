"""Pair a frozen geometry checkpoint with fitted spatial and inventory updates."""

from . import island_distilled_emulator as base
from . import island_latent_trajectory as decoder


def package(
    geometry,
    inventory,
    *,
    aperture=None,
    front_risk=None,
    report=None,
    concentrate=False,
):
    """Retain the exact geometry and propagate every training IC to the decoder."""
    decoder._verify(geometry)
    head = geometry.get("geometry", {})
    if (
        geometry.get("decoder") != "ordered-dose-v1"
        or not geometry.get("continuous")
        or len(head.get("fields", ())) != 2
        or "base_sha256" in head
        or inventory.get("schema") != geometry["parent"]["inventory"]["schema"]
    ):
        raise ValueError("Expected an unmodified two-field geometry checkpoint")
    new = dict(head, base_sha256=geometry["sha256"], response_inventory=inventory)
    seeds = set(geometry["training_seeds"]) | set(inventory["training_seeds"])
    if aperture is not None:
        if (
            "early" in aperture
            and aperture["early"]["training_seeds"] != aperture["training_seeds"]
        ):
            raise ValueError("Different ICs in the two aperture fits")
        new["aperture"] = aperture
        seeds.update(aperture["training_seeds"])
    if front_risk is not None:
        if (
            front_risk.get("anchor_is_first")
            and head["fields"][0] != geometry["parent"]["field"]
        ):
            raise ValueError("Cannot reuse a different CNN as the anchor")
        new["front_risk"] = front_risk
        seeds.update(front_risk["training_seeds"])
    if concentrate:
        keys = sorted(inventory.get("survival", {}).get("heads", {}))
        if not keys:
            raise ValueError("No overlap calibration for the spatial correction")
        new["concentration"] = keys
    if report is not None:
        new["fit_report"] = report
    if seeds.intersection(geometry.get("spectral_training_seeds", ())):
        raise ValueError("Response training overlaps spectral calibration")
    payload = {k: v for k, v in geometry.items() if k != "sha256"}
    payload.update(geometry=new, training_seeds=sorted(seeds))
    return {**payload, "sha256": base._digest(payload)}


def build_l256(geometry, trajectories, samples):
    """Adapt on registered native training snapshots inside one compute job."""
    from . import island_aperture_training as training
    from . import island_front_risk as risk
    from . import island_l256_reserve as reserve
    from . import island_spatial_gadi as spatial

    decoder._verify(geometry)
    seeds = geometry["training_seeds"]
    if set(seeds) != set(spatial.FIT_SEEDS):
        raise ValueError("Unexpected L256 calibration split")
    inventory, info = reserve.fit(
        geometry["parent"]["inventory"], samples, training_seeds=seeds
    )
    # Transfer the fixed front rule as a pilot hyperparameter. No small-box
    # CNN or spectrum is added to any L256 training set.
    fixed = risk.configuration()
    fixed["pilot_seeds"] = fixed["training_seeds"]
    fixed["training_seeds"] = []
    fixed["anchor_is_first"] = (
        geometry["geometry"]["fields"][0] == geometry["parent"]["field"]
    )
    frozen = package(geometry, inventory, front_risk=fixed)
    aperture, spatial_info = training.fit_l256(frozen, trajectories)
    return package(
        geometry,
        inventory,
        front_risk=fixed,
        aperture=aperture,
        report={"inventory": info, "spatial": spatial_info},
    )
