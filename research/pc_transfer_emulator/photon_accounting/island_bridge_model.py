"""Topology-aware readouts for marginal neutral connections.

The correction sees a predicted neutral field, native source and capacity.
It never sees a reference field during inference. Candidate cells lie near
the xHI=0.9 object boundary. Their features describe the six face neighbours
and components after removing all marginal cells from the predicted mask.
"""

import numpy as np

from . import island_carry_model as carry
from . import island_priority_model as parent
from .angular_mask_geometry import _periodic_labels

SCHEMA = "activation-bridge-ridge-v2"
BASES = ("carryAll", "carryAllExpanded", "carry030")
MODES = (
    *BASES,
    *("bridge_" + k for k in BASES),
    *("topo_" + k for k in BASES),
    *("learned_" + k for k in BASES),
    *("balanced_" + k for k in BASES),
    *("consensus_" + k for k in BASES),
)
WINDOW = 0.03


def prepare(source: np.ndarray, capacity: np.ndarray) -> dict:
    """Encode the two carry graphs and retain registered native inputs."""
    state = carry.prepare(source, capacity, modes=BASES)
    state["inputs"] = (np.asarray(source), np.asarray(capacity))
    return state


def _features(x: np.ndarray, source: np.ndarray, capacity: np.ndarray) -> tuple:
    """Describe every marginal cell without using a reference mask."""
    if x.shape != source.shape or x.shape != capacity.shape:
        raise ValueError("Expected registered bridge inputs")
    marginal = np.abs(x - 0.9) <= WINDOW
    ids = np.flatnonzero(marginal)
    if not len(ids):
        return ids, np.empty((0, 18))
    core = (x > 0.9) & ~marginal
    labels = _periodic_labels(core)
    sizes = np.bincount(labels.ravel(), minlength=1)
    face_x = np.stack(
        [np.roll(x, shift, axis).ravel()[ids] for axis in range(3) for shift in (-1, 1)]
    )
    face_l = np.stack(
        [
            np.roll(labels, shift, axis).ravel()[ids]
            for axis in range(3)
            for shift in (-1, 1)
        ]
    )
    ordered = np.sort(face_x, axis=0)
    distinct = np.zeros(len(ids))
    largest = np.zeros(len(ids))
    second = np.zeros(len(ids))
    for j in range(len(ids)):
        found = np.unique(face_l[:, j])
        found = found[found > 0]
        distinct[j] = len(found)
        if len(found):
            component_sizes = np.sort(sizes[found])
            largest[j] = component_sizes[-1]
            if len(component_sizes) > 1:
                second[j] = component_sizes[-2]
    s = source.ravel()[ids] / capacity.ravel()[ids]
    d = capacity.ravel()[ids] / capacity.mean()
    center = x.ravel()[ids]
    features = np.column_stack(
        (
            center,
            center - 0.9,
            np.log1p(20 * s),
            np.log(d),
            ordered[0],
            ordered[1],
            ordered[-2],
            ordered[-1],
            face_x.mean(0),
            face_x.std(0),
            np.count_nonzero(face_x > 0.9, axis=0),
            distinct,
            np.log1p(largest),
            np.log1p(second),
            center - face_x.mean(0),
            ordered[-1] - ordered[-2],
            (distinct >= 2).astype(float),
            (np.count_nonzero(face_x > 0.9, axis=0) == 0).astype(float),
        )
    )
    return ids, features


def _ridge(
    samples: list,
    base: str,
    penalty: float,
    clip: float,
    objective: str,
    margin: float,
    crossing: float,
) -> dict:
    rows = []
    targets = []
    weights = []
    mismatches = 0
    for state, target in samples:
        x = carry._decode(state["model"], state, (base,))[base][0]
        ids, f = _features(x, *state["inputs"])
        y = np.asarray(target).ravel()[ids]
        mismatch = (x.ravel()[ids] > 0.9) != (y > 0.9)
        mismatches += int(np.count_nonzero(mismatch))
        w = 1 + 8 * mismatch + 2 * (np.abs(y - 0.9) < 0.01)
        rows.append(f)
        if objective == "threshold":
            targets.append(np.where(y > 0.9, 1.0, -1.0))
        else:
            targets.append(y - x.ravel()[ids])
        weights.append(w)
    f = np.vstack(rows)
    y = np.concatenate(targets)
    w = np.concatenate(weights)
    mu = np.average(f, axis=0, weights=w)
    scale = np.sqrt(np.average((f - mu) ** 2, axis=0, weights=w)).clip(0.02)
    z = np.column_stack((np.ones(len(f)), (f - mu) / scale))
    root = np.sqrt(w)
    normal = (z * root[:, None]).T @ (z * root[:, None])
    regularizer = np.eye(z.shape[1]) * penalty
    regularizer[0, 0] = 0
    coef = np.linalg.solve(normal + regularizer, (z * w[:, None]).T @ y)
    return {
        "mu": mu.tolist(),
        "scale": scale.tolist(),
        "coef": coef.tolist(),
        "penalty": float(penalty),
        "clip": float(clip),
        "objective": objective,
        "margin": float(margin),
        "crossing": float(crossing),
        "training_candidates": len(f),
        "training_mismatches": mismatches,
    }


def _singleton_ridge(
    samples: list, base: str, penalty: float, band: float, margin: float
) -> dict:
    """Classify isolated marginal singletons from source-only features."""
    rows = []
    labels = []
    for state, target in samples:
        x = carry._decode(state["model"], state, (base,))[base][0]
        ids, features = _features(x, *state["inputs"])
        selected = (
            (features[:, 0] > 0.9)
            & (features[:, 0] <= 0.9 + band)
            & (features[:, 10] == 0)
        )
        rows.append(features[selected])
        labels.append(
            np.where(np.asarray(target).ravel()[ids[selected]] > 0.9, 1.0, -1.0)
        )
    features = np.vstack(rows)
    y = np.concatenate(labels)
    positive = int(np.count_nonzero(y > 0))
    negative = int(np.count_nonzero(y < 0))
    if not positive or not negative:
        return {
            "active": False,
            "penalty": float(penalty),
            "band": float(band),
            "margin": float(margin),
            "training_candidates": len(y),
            "training_positive": positive,
            "training_negative": negative,
        }
    weights = np.where(y > 0, 0.5 * len(y) / positive, 0.5 * len(y) / negative)
    mu = np.average(features, axis=0, weights=weights)
    scale = np.sqrt(np.average((features - mu) ** 2, axis=0, weights=weights)).clip(
        0.02
    )
    design = np.column_stack((np.ones(len(features)), (features - mu) / scale))
    root = np.sqrt(weights)
    weighted = design * root[:, None]
    regularizer = np.eye(design.shape[1]) * penalty
    regularizer[0, 0] = 0
    coef = np.linalg.solve(
        weighted.T @ weighted + regularizer, (design * weights[:, None]).T @ y
    )
    return {
        "active": True,
        "mu": mu.tolist(),
        "scale": scale.tolist(),
        "coef": coef.tolist(),
        "penalty": float(penalty),
        "band": float(band),
        "margin": float(margin),
        "training_candidates": len(y),
        "training_positive": positive,
        "training_negative": negative,
    }


def fit(
    samples: list,
    *,
    penalty: float = 30.0,
    clip: float = 0.003,
    objective: str = "residual",
    margin: float = 0.2,
    crossing: float = 0.0005,
    detach_small: int = 4,
    detach_large: int = 32,
    detach_band: float = 0.005,
    singleton_band: float = 0.0005,
    singleton_penalty: float = 10.0,
    singleton_margin: float = 0.2,
    learned_singleton_band: float = 0.002,
    support_gap: float = 0.005,
    consensus_gap: float = 0.05,
) -> dict:
    """Fit one weighted ridge correction for each fixed base model."""
    if (
        not samples
        or not np.isfinite(penalty)
        or penalty <= 0
        or not 0 < clip <= 0.02
        or objective not in {"residual", "threshold"}
        or not 0 <= margin < 1
        or not 0 < crossing <= 0.003
        or detach_small < 1
        or detach_large <= detach_small
        or not 0 < detach_band <= WINDOW
        or not 0 <= singleton_band <= WINDOW
        or singleton_penalty <= 0
        or not 0 <= singleton_margin < 1
        or not 0 < learned_singleton_band <= WINDOW
        or not 0 <= support_gap <= 0.1
        or not 0 <= consensus_gap <= 0.2
    ):
        raise ValueError("Expected training samples and positive bridge controls")
    model = samples[0][0].get("model")
    if model is None or model.get("schema") != carry.SCHEMA:
        raise ValueError("Expected frozen carry weights")
    if any(state.get("model") != model for state, _ in samples):
        raise ValueError("Training weights changed within the bridge fit")
    return {
        "schema": SCHEMA,
        "window": WINDOW,
        "carry": model,
        "topology": {
            "detach_small": int(detach_small),
            "detach_large": int(detach_large),
            "detach_band": float(detach_band),
            "singleton_band": float(singleton_band),
            "support_gap": float(support_gap),
            "consensus_gap": float(consensus_gap),
            "crossing": float(crossing),
        },
        "heads": {
            base: _ridge(samples, base, penalty, clip, objective, margin, crossing)
            for base in BASES
        },
        "singleton_heads": {
            base: _singleton_ridge(
                samples,
                base,
                singleton_penalty,
                learned_singleton_band,
                singleton_margin,
            )
            for base in BASES
        },
    }


def _correct(head: dict, base: str, x: np.ndarray, state: dict) -> np.ndarray:
    ids, f = _features(x, *state["inputs"])
    row = head["heads"][base]
    z = np.column_stack((np.ones(len(f)), (f - row["mu"]) / row["scale"]))
    out = x.copy()
    score = z @ row["coef"]
    if row["objective"] == "threshold":
        values = out.ravel()[ids]
        values = np.where(
            (score > row["margin"]) & (values <= 0.9),
            0.9 + row["crossing"],
            values,
        )
        values = np.where(
            (score < -row["margin"]) & (values > 0.9),
            0.9 - row["crossing"],
            values,
        )
        out.ravel()[ids] = values
    else:
        out.ravel()[ids] += np.clip(score, -row["clip"], row["clip"])
    return np.clip(out, 0, state[384].upper)


def _detach(
    head: dict, x: np.ndarray, state: dict, *, singleton: bool = True
) -> np.ndarray:
    """Break a marginal one-cell bridge between tiny and large components."""
    ids, features = _features(x, *state["inputs"])
    rule = head["topology"]
    center = features[:, 0]
    distinct = features[:, 11]
    largest = np.expm1(features[:, 12])
    second = np.expm1(features[:, 13])
    cut_bridge = (
        (center > 0.9)
        & (center <= 0.9 + rule["detach_band"])
        & (distinct >= 2)
        & (second <= rule["detach_small"])
        & (largest >= rule["detach_large"])
    )
    cut_singleton = (
        (center > 0.9)
        & (center <= 0.9 + rule.get("singleton_band", 0.0))
        & (features[:, 10] == 0)
    )
    out = x.copy()
    cut = cut_bridge | cut_singleton if singleton else cut_bridge
    out.ravel()[ids[cut]] = 0.9 - rule["crossing"]
    return out


def _learned_singleton(head: dict, base: str, x: np.ndarray, state: dict) -> np.ndarray:
    """Apply the bridge rule and a fitted isolated-singleton decision."""
    if "singleton_heads" not in head:
        return _detach(head, x, state)
    out = _detach(head, x, state, singleton=False)
    row = head["singleton_heads"][base]
    if not row["active"] and base == "carryAllExpanded":
        row = head["singleton_heads"]["carryAll"]
    if not row["active"]:
        return out
    ids, features = _features(out, *state["inputs"])
    selected = (
        (features[:, 0] > 0.9)
        & (features[:, 0] <= 0.9 + row["band"])
        & (features[:, 10] == 0)
    )
    score = (
        np.column_stack((np.ones(len(features)), (features - row["mu"]) / row["scale"]))
        @ row["coef"]
    )
    cut = selected & (score < row["margin"])
    out.ravel()[ids[cut]] = 0.9 - head["topology"]["crossing"]
    return out


def _balanced_singleton(head: dict, x: np.ndarray, state: dict) -> np.ndarray:
    """Retain a marginal singleton when two face directions support it equally."""
    if "support_gap" not in head["topology"]:
        return _detach(head, x, state)
    out = _detach(head, x, state, singleton=False)
    ids, features = _features(out, *state["inputs"])
    rule = head["topology"]
    cut = (
        (features[:, 0] > 0.9)
        & (features[:, 0] <= 0.9 + rule.get("singleton_band", 0.0))
        & (features[:, 10] == 0)
        & (features[:, 15] > rule["support_gap"])
    )
    out.ravel()[ids[cut]] = 0.9 - rule["crossing"]
    return out


def _consensus_singleton(
    head: dict,
    x: np.ndarray,
    alternate: np.ndarray,
    state: dict,
) -> np.ndarray:
    """Cut a singleton only when an independent readout or anisotropy rejects it."""
    out = _detach(head, x, state, singleton=False)
    ids, features = _features(out, *state["inputs"])
    rule = head["topology"]
    selected = (
        (features[:, 0] > 0.9)
        & (features[:, 0] <= 0.9 + rule.get("singleton_band", 0.0))
        & (features[:, 10] == 0)
    )
    cut = selected & (
        (alternate.ravel()[ids] <= 0.9)
        | (features[:, 15] > rule.get("consensus_gap", 0.05))
    )
    out.ravel()[ids[cut]] = 0.9 - rule["crossing"]
    return out


def predict_all(head: dict, state: dict) -> dict:
    """Return unmodified controls and topology-aware conservative variants."""
    if head.get("schema") != SCHEMA or head.get("window") != WINDOW:
        raise ValueError("Invalid bridge model")
    base = carry._decode(head["carry"], state, BASES)
    out = dict(base)
    for name, (x, audit) in base.items():
        graph = "carryAll" if name == "carryAllExpanded" else name
        budget = state[graph + "_ledger"]["exit_per_H"]
        for prefix, proposal in (
            ("bridge_", _correct(head, name, x, state)),
            ("topo_", _detach(head, x, state)),
            ("learned_", _learned_singleton(head, name, x, state)),
            ("balanced_", _balanced_singleton(head, x, state)),
            (
                "consensus_",
                _consensus_singleton(
                    head,
                    x,
                    base["carryAllExpanded" if name == "carry030" else "carry030"][0],
                    state,
                ),
            ),
        ):
            y, projected = parent._project(state[384], proposal, budget)
            extra = {}
            if prefix == "learned_" and "singleton_heads" in head:
                source = name
                if (
                    not head["singleton_heads"][name]["active"]
                    and name == "carryAllExpanded"
                ):
                    source = "carryAll"
                row = head["singleton_heads"][source]
                extra = {
                    "singleton_source": source,
                    "singleton_training_positive": row["training_positive"],
                    "singleton_training_negative": row["training_negative"],
                }
            out[prefix + name] = (
                y,
                {
                    **projected,
                    "activation": audit["activation"],
                    "inventory_source": name,
                    "bridge_penalty": head["heads"][name]["penalty"],
                    "bridge_clip": head["heads"][name]["clip"],
                    **extra,
                },
            )
    return out


def predict(
    head: dict, source: np.ndarray, capacity: np.ndarray, *, mode: str
) -> tuple:
    """Run one source-only prediction from a frozen bridge model."""
    if mode not in MODES:
        raise ValueError("Unknown bridge mode")
    return predict_all(head, prepare(source, capacity))[mode]
