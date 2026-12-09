"""Train and test new native-only island models against the archived angular fields."""

import argparse
import hashlib
import json
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from research.pc_transfer_emulator.validated.run import archive, write

from . import island_emulator as legacy
from .final_teacher_check import SLOPES, _checksum, _digest
from .island_convergence import _track, load_case_fields
from .island_prospective import STUDY_CASES, audit_prospective_splits
from .island_refine_worker import FOCUS_CASE
from .island_revision_decision import choose, compare
from .island_score import score_fields
from .island_study_report import _aggregate as _field_gates
from .island_study_report import _cached_frozen, _samples
from .pretraining_audit import SPLITS

CANDIDATES = {
    "angular_context": "island_context_model",
    "patch_model": "island_patch_model",
    "bounded_front": "island_front_model",
}
_GEOMETRY = {"box_len": 256.0, "redshift": 6.5}
_SCHEMA = "island-revision-forecast-v1"


def _signed(data: dict) -> dict:
    return {**data, "checksum": _checksum(data)}


def _parent(study: Path) -> dict:
    raw = (study / "study_model.json").read_bytes()
    bundle = json.loads(raw)
    summary = json.loads((study / "summary.json").read_text())
    model = bundle["model"]
    if (
        summary["complete"] is not True
        or summary["split_seeds"]
        != {s: list(SPLITS[s]) for s in ("train", "validation", "blind")}
        or summary["study_bundle_sha256"] != hashlib.sha256(raw).hexdigest()
        or summary["model_sha256"] != _checksum(model)
        or bundle["commit"] != study.name
        or bundle["selected_variant"] != summary["selected_variant"]
        or bundle["selected_variant"] not in legacy.VARIANTS
        or model["baseline_sha256"] != legacy.FROZEN_SHA256
    ):
        raise ValueError(
            f"Invalid parent study or previously selected model at {study}"
        )
    return bundle


def _samples_for(study: Path, output: Path, split: str, threads: int):
    return _samples(study, split, threads, cache_dir=output / "frozen_cache")


def _fit_models(study: Path, output: Path, threads: int) -> dict:
    expected = {(seed, arm) for seed in SPLITS["train"] for arm in SLOPES}
    models = {}

    def samples(visits: list):
        for arm, sample, _ in _samples_for(study, output, "train", threads):
            visits.append((sample[0], arm))
            yield sample

    for name, module in CANDIDATES.items():
        seen = []

        models[name] = import_module("." + module, __package__).fit(
            samples(seen), training_seeds=SPLITS["train"], **_GEOMETRY
        )
        if set(seen) != expected or len(seen) != len(expected):
            raise ValueError(
                f"{name} did not fit both slope arms of every training seed"
            )
    return models


def _predict(name: str, model: dict, inputs: tuple, geometry: dict) -> tuple:
    if name in CANDIDATES:
        solver = import_module("." + CANDIDATES[name], __package__)
        return solver.predict(model, *inputs, **geometry)
    return legacy.predict(model, name, *inputs, **geometry)


def _aggregate(rows: list) -> dict:
    stats = _field_gates(rows)
    scores = [r["score"] for r in rows]
    powers = [s["power"] for s in scores if not s["power"]["zero_reference_mean_B"]]
    counts = stats["island_counts"]
    tp, fp, fn = (sum(s["mask"][k] for s in scores) for k in ("tp", "fp", "fn"))

    def peak(key: str, defined: str) -> float | None:
        if not powers or any(
            p["primary_shells"] == 0
            or p[defined] != p["primary_shells"]
            or p[key] is None
            for p in powers
        ):
            return None
        return max(p[key] for p in powers)

    return {
        **stats,
        "stable_total": counts["stable_teacher_islands"],
        "stable_recovered": counts["stable_teacher_islands_recovered"],
        "false_islands": counts["false_islands"],
        "unmatched_predictions": counts["predicted_islands"]
        - counts["matched_iou_gt_half"],
        "max_raw_power_error": peak(
            "max_primary_fractional_power_error", "primary_defined"
        ),
        "max_normalized_power_error": peak(
            "max_primary_normalized_fractional_power_error",
            "primary_normalized_defined",
        ),
        "mae": stats["mean_field_mae"],
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "valid_budget": stats["max_relative_photon_residual"] <= 1e-9,
    }


def _evaluate(
    study: Path, output: Path, split: str, models: dict, threads: int
) -> tuple:
    rows = []
    visited = []
    for arm, sample, receipt in _samples_for(study, output, split, threads):
        seed, source, capacity, frozen, reserve, ref, coarse = sample
        visited.append((seed, arm))
        inputs = source, capacity, frozen, reserve
        provenance = {
            "native_sha256": receipt["identity"]["archive_sha256"],
            "initial_density_sha256": receipt["identity"]["ic_sha256"],
            "fine_xhi_sha256": _digest(ref),
            "coarse_xhi_sha256": _digest(coarse),
            "teacher_relative_photon_residual": receipt["relative_photon_residual"],
        }
        for name, model in models.items():
            field, audit = _predict(name, model, inputs, _GEOMETRY)
            row = {
                "seed": seed,
                "slope": arm,
                "variant": name,
                **provenance,
                "field_sha256": _digest(field),
                "endpoint_pass": bool(np.any(field)) == bool(np.any(ref)),
                "score": score_fields(field, ref, coarse, capacity),
                "audit": audit,
            }
            rows.append(row)
            if split == "blind":
                archive(
                    output / "blind_fields" / f"seed{seed}_{arm}_{name}.npz",
                    xHI=field,
                    model_sha256=_checksum(model),
                    field_sha256=row["field_sha256"],
                    native_sha256=provenance["native_sha256"],
                    variant=name,
                )
    expected = {(seed, arm) for seed in SPLITS[split] for arm in SLOPES}
    if set(visited) != expected or len(visited) != len(expected):
        raise ValueError(f"Incomplete {split} comparison")
    return rows, {
        name: _aggregate([r for r in rows if r["variant"] == name]) for name in models
    }


def _focus(study: Path, output: Path, models: dict, threads: int) -> dict:
    angular = Path(json.loads((study / "campaign.json").read_text())["angular"])
    fields, native, rows = load_case_fields(study, angular, FOCUS_CASE)
    target = _track(fields, angular)
    name = "seed107097_rising.npz"
    s, c = native["s"], native["c"]
    prior, reserve = _cached_frozen(
        output / "frozen_cache" / name,
        s,
        c,
        threads,
        read_only=study / "frozen_cache" / name,
    )
    regions = {}
    indices = {}
    for region in ("island", "shell"):
        coords = [r["ijk"] for r in target[region]["cells"]]
        ix = tuple(np.asarray(coords, dtype=np.intp).reshape(-1, 3).T)
        indices[region] = ix
        regions[region] = {
            "cells": len(coords),
            "coordinates": coords,
            "teacher_mean": {
                str(d): float(x[ix].mean()) if coords else None
                for d, x in fields.items()
            },
            "models": {},
        }
    for key, model in models.items():
        forecast, _ = _predict(key, model, (s, c, prior, reserve), _GEOMETRY)
        for region, ix in indices.items():
            predicted, ref = forecast[ix], fields[1536][ix]
            regions[region]["models"][key] = {
                "mean": float(predicted.mean()) if predicted.size else None,
                "mae_to_1536": float(abs(predicted - ref).mean())
                if predicted.size
                else None,
                "strong_cells": int((predicted > 0.9).sum()),
            }
    return _signed(
        {
            "seed": 107097,
            "slope": "rising",
            "regions": regions,
            "native_sha256": rows[1536]["identity"]["archive_sha256"],
            "archived_coordinates_verified": target["archived_coordinates_verified"],
        }
    )


def _val(x: float | None, fmt: str = ".4f") -> str:
    return format(x, fmt) if x is not None else "未定义"


def _markdown(output: Path, summary: dict, blind_rows: list, validation: dict) -> None:
    selected, previous = summary["selected_variant"], summary["previous_variant"]
    lines = [
        "# 中性岛模型验证",
        "",
        (
            "复用 256 cMpc 计算在 z = 6.5 的原始源场、密度场和角分辨率 checkpoint。"
            "每个 seed 均评估 rising 和 falling 两种逃逸分数斜率。"
        ),
        "",
        (
            f"上一轮验证集选中 `{previous}`。本轮在 96 与 384 方向的验证集上锁定 `{selected}`。"
            "随后在原先留出的两个 seed 上以 1536 方向为参考。稳定岛还需与 384 方向的岛匹配。"
        ),
        "",
    ]
    if previous == "frozen":
        lines.extend(["上一轮的入选模型与冻结基线相同。", ""])
    for label, metrics in (("验证集", validation), ("留出集", summary["blind"])):
        lines.extend(
            [
                f"## {label}",
                "",
                "| 模型 | xHI MAE | 稳定岛检出 | 零重叠误报岛 | precision | recall | 最大原始功率误差 | 最大归一化功率误差 |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for name, m in metrics.items():
            lines.append(
                f"| {name} | {_val(m['mae'])} | {m['stable_recovered']}/{m['stable_total']} | "
                f"{m['false_islands']} | {_val(m['precision'], '.2%')} | {_val(m['recall'], '.2%')} | "
                f"{_val(m['max_raw_power_error'], '.2%')} | {_val(m['max_normalized_power_error'], '.2%')} |"
            )
        lines.append("")
    decision = summary["relative_comparison"]
    lines += [
        "## 相对上一轮的变化",
        "",
        "| 参考模型 | 多找回的稳定岛 | 新增零重叠误报岛 |",
        "| --- | ---: | ---: |",
    ]
    for name, change in decision["controls"].items():
        lines.append(
            f"| {name} | {change['additional_recovered']:+d} | {change['additional_false']:+d} |"
        )
    lines.extend(
        [
            "",
            (
                f"形态改进判据{'通过' if decision['morphology_improved'] else '未通过'}。"
                f"5% 功率谱判据{'通过' if decision['power_pass_5pct'] else '未通过'}。"
            ),
            "",
        ]
    )
    lines += [
        "## 留出集的每个场",
        "",
        "| seed | slope | 模型 | 稳定岛检出 | 零重叠误报岛 | 最大原始功率误差 | 最大归一化功率误差 | 光子残差 |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in blind_rows:
        m, p = row["score"]["islands"], row["score"]["power"]
        lines.append(
            f"| {row['seed']} | {row['slope']} | {row['variant']} | "
            f"{m['stable_teacher_islands_recovered']}/{m['stable_teacher_islands']} | {m['false_islands']} | "
            f"{_val(p['max_primary_fractional_power_error'], '.2%')} | "
            f"{_val(p['max_primary_normalized_fractional_power_error'], '.2%')} | "
            f"{row['audit']['relative_photon_residual']:.2e} |"
        )
    lines += [
        "",
        "## Rising 减 falling 的体积中性分数响应",
        "",
        "| seed | 模型 | 预测 (pp) | 1536 方向 (pp) | 通过 |",
        "| --- | --- | ---: | ---: | --- |",
    ]
    for name, m in summary["blind"].items():
        for row in m["paired_volume_response_pp"]:
            lines.append(
                f"| {row['seed']} | {name} | {row['predicted_pp']:.4f} | "
                f"{row['teacher_pp']:.4f} | {'是' if row['pass'] else '否'} |"
            )
    lines.extend(
        [
            "",
            "## 原 107097 rising 中性岛",
            "",
            "| 区域 | grid 数 | 模型 | 预测平均 xHI | 1536 方向平均 xHI | MAE |",
            "| --- | ---: | --- | ---: | ---: | ---: |",
        ]
    )
    for region, data in summary["focus"]["regions"].items():
        for name, cell in data["models"].items():
            lines.append(
                f"| {region} | {data['cells']} | {name} | {_val(cell['mean'])} | "
                f"{_val(data['teacher_mean']['1536'])} | {_val(cell['mae_to_1536'])} |"
            )
    lines.extend(
        [
            "",
            (
                f"综合升级判据{'通过' if summary['promotion_passed'] else '未通过'}。"
                "完整功率谱、全电离端点和逐场指标见 blind.json。"
            ),
        ]
    )
    with TemporaryDirectory(dir=output) as temp:
        draft = Path(temp) / "revision_results.md"
        draft.write_text("\n".join(lines) + "\n", encoding="utf-8")
        draft.replace(output / draft.name)


def run_report(study: Path, output: Path, threads: int) -> None:
    """Fit and lock a revised model before scoring the two archived holdout seeds.

    Parameters
    ----------
    study : Path
        Completed angular study with its model and verified teacher checkpoints.
    output : Path
        Distinct commit-specific directory for this model revision.
    threads : int
        Thread count for computing any missing frozen native forecasts.
    """
    study, output = study.resolve(), output.resolve()
    if output == study or output.is_relative_to(study) or threads < 1:
        raise ValueError("Use a separate output directory and a positive thread count")
    parent = _parent(study)
    output.mkdir(parents=True, exist_ok=True)
    previous = parent["selected_variant"]
    models = dict.fromkeys(("frozen", previous), parent["model"])
    models.update(_fit_models(study, output, threads))
    val_rows, validation = _evaluate(study, output, "validation", models, threads)
    selected = choose(validation, previous)
    if selected not in CANDIDATES:
        raise ValueError("Expected a validation-selected research candidate")
    selection = _signed(
        {"aggregate": validation, "rows": val_rows, "selected_variant": selected}
    )
    write(output / "validation.json", selection)
    bundle = _signed(
        {
            "schema": _SCHEMA,
            "revision_commit": output.name,
            "parent_commit": study.name,
            "selected_variant": selected,
            "previous_variant": previous,
            "validation_sha256": selection["checksum"],
            "training_seeds": list(SPLITS["train"]),
            "validation_seeds": list(SPLITS["validation"]),
            **_GEOMETRY,
            "shape": parent["model"]["shape"],
            "model": models[selected],
            "previous_model": parent["model"],
        }
    )
    write(output / "forecast_model.json", bundle)
    split_audit = audit_prospective_splits(study, STUDY_CASES, audit_directory=output)
    split_audit.pop("metrics", None)
    blind_models = {
        name: models[name] for name in dict.fromkeys(("frozen", previous, selected))
    }
    blind_rows, blind = _evaluate(study, output, "blind", blind_models, threads)
    comparison = compare(blind, selected, previous)
    detail = _signed(
        {
            "angular_pair": [384, 1536],
            "forecast_sha256": bundle["checksum"],
            "rows": blind_rows,
            "aggregate": blind,
            "relative_comparison": comparison,
        }
    )
    write(output / "blind.json", detail)
    focus = _focus(study, output, blind_models, threads)
    write(output / "focus.json", focus)
    summary = _signed(
        {
            "complete": True,
            "previous_variant": previous,
            "selected_variant": selected,
            "revision_commit": output.name,
            "parent_commit": study.name,
            "split_audit": split_audit,
            "forecast_sha256": bundle["checksum"],
            "validation_sha256": selection["checksum"],
            "blind_sha256": detail["checksum"],
            "focus": focus,
            "relative_comparison": comparison,
            "blind": blind,
            "promotion_passed": comparison["promotion_passed"]
            and blind[selected]["all_numeric_targets_met"],
        }
    )
    _markdown(output, summary, blind_rows, validation)
    write(output / "summary.json", summary)


def serve(
    bundle_path: Path,
    native_path: Path,
    output: Path,
    threads: int,
    variant: str | None = None,
) -> None:
    """Forecast neutral fractions directly from the source and hydrogen-capacity grids.

    Parameters
    ----------
    bundle_path, native_path, output : Path
        Validation-locked forecast JSON, native NPZ containing s and c, and new output NPZ.
    threads : int
        OpenMP threads for the frozen dose encoder.
    variant : str, optional
        Defaults to the validation-selected model. Its frozen and prior controls are also available.
    """
    raw = bundle_path.read_bytes()
    bundle = json.loads(raw)
    seal = bundle.pop("checksum", None)
    if seal != _checksum(bundle) or bundle["schema"] != _SCHEMA:
        raise ValueError("Unrecognized forecast bundle or checksum")
    if output.exists():
        raise FileExistsError(output)
    chosen = variant or bundle["selected_variant"]
    if chosen not in ("frozen", bundle["previous_variant"], bundle["selected_variant"]):
        raise ValueError(f"No locked weights for {chosen}")
    geometry = {k: bundle[k] for k in _GEOMETRY}
    with np.load(native_path, allow_pickle=False) as grid:
        s, c = grid["s"], grid["c"]
        if any(k in grid and float(grid[k]) != v for k, v in geometry.items()):
            raise ValueError(
                "Native epoch or box length disagrees with the forecast model"
            )
    if list(c.shape) != bundle["shape"] or s.shape != c.shape or threads < 1:
        raise ValueError("Native grid shape or thread count is invalid")
    prior, reserve = legacy.frozen(s, c, threads=threads, **geometry)
    model = (
        bundle["model"]
        if chosen == bundle["selected_variant"]
        else bundle["previous_model"]
    )
    field, audit = _predict(chosen, model, (s, c, prior, reserve), geometry)
    archive(
        output,
        xHI=field,
        audit=json.dumps(audit, allow_nan=False),
        variant=chosen,
        forecast_sha256=seal,
        source_sha256=_digest(s),
        capacity_sha256=_digest(c),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=serve.__doc__.splitlines()[0])
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--variant", default=None)
    args = parser.parse_args()
    serve(args.bundle, args.native, args.output, args.threads, args.variant)
