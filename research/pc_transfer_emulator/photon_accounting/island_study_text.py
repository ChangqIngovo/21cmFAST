"""Render the fixed-island follow-up and held-out emulator results for the Gadi run."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory


def _value(x: float | None, fmt: str = ".4f") -> str:
    return format(x, fmt) if x is not None else "未定义"


def _gate(ok: bool | None) -> str:
    if ok is None:
        return "不适用"
    return "通过" if ok else "未通过"


def write_results(
    work: Path, summary: dict, convergence: dict, blind_rows: list
) -> None:
    """Write the scientific measurements and their acceptance decisions.

    Parameters
    ----------
    work : Path
        Study output directory.
    summary, convergence : dict
        Final model summary and fixed-coordinate teacher refinement measurements.
    blind_rows : list
        Independent per-seed, per-slope scores for the frozen and selected variants.
    """
    selected = summary["selected_variant"]
    variants = {"frozen": "冻结基线 `frozen`"}
    if selected != "frozen":
        variants[selected] = f"入选模型 `{selected}`"
    best = summary["blind"][selected]
    recovered = summary["blind_additional_stable_islands_recovered"]
    false = summary["blind_additional_false_islands"]
    lines = [
        "# 晚期中性岛的角分辨率复核与 emulator 盲测",
        "",
        (
            f"计算流程{'已完成' if summary['complete'] else '尚未完成'}。"
            f"研究覆盖 256 cMpc 周期盒中 z = {summary['redshift']:g}、追踪域边长 {summary['periods']}L 的场。"
            "训练和选择模型使用 96、384 方向的 teacher。盲测以 1536 方向的 teacher 为参考。"
        ),
        "",
        (
            f"验证集选中 `{selected}`。盲测的数值标准{_gate(summary['blind_numeric_targets_met'])}。"
            f"{best['passing_fields']}/{best['fields']} 个场满足强中性 mask、功率谱、全电离端点和光子收支要求。"
            f"{best['passing_slope_pairs']}/{len(best['paired_volume_response_pp'])} 对 slope 响应通过。"
        ),
        "",
    ]
    if selected == "frozen":
        lines.append("验证集保留了冻结基线。盲测记录这一模型在独立 seed 上的表现。")
    else:
        lines.append(
            f"从冻结基线到入选模型的稳定岛检出数变化为 {recovered:+d}。"
            f"误报岛数变化为 {false:+d}。"
            f"「增加稳定岛检出且误报数不增加」的判据{_gate(summary['blind_improved_recovery_without_more_false_islands'])}。"
        )
    focus = convergence["focus"]
    lines += [
        "",
        "## 原岛与外围一层",
        "",
        (
            "本表跟踪 seed 107097 的 rising 模型在 96 与 384 方向比较中选出的岛。"
            "三个角分辨率均在同一组岛内及外壳坐标逐 grid 读取中性分数。外壳取周期边界下的一层六邻接 grid。"
        ),
        "",
        "| 区域 | grid 数 | 平均 xHI (96) | 平均 xHI (384) | 平均 xHI (1536) | MAE (96→384) | MAE (384→1536) | 后一步 / 前一步 MAE | 1536 下 xHI > 0.9 的 grid 数 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for region, label in (("island", "原岛"), ("shell", "外壳")):
        cohort = focus[region]
        first, last = cohort["steps"]
        counts = cohort["strong_neutral_cells_by_directions"]
        lines.append(
            f"| {label} | {len(cohort['cells'])} | {_value(first['mean_reference'])} | "
            f"{_value(first['mean_refined'])} | {_value(last['mean_refined'])} | "
            f"{_value(first['mae'])} | {_value(last['mae'])} | {_value(cohort['mae_change_ratio'])} | "
            f"{counts.get(1536, counts.get('1536'))} |"
        )
    lines += [
        "",
        "比值小于 1 表示第二次加密的逐 grid 平均改变量变小。前一次 MAE 为零时比值未定义。",
    ]
    if "focus_emulator_file" in summary:
        forecast = json.loads((work / summary["focus_emulator_file"]).read_text())
        lines += [
            "",
            "同一历史样本上的 emulator 结果如下。独立 seed 的盲测另列于下节。",
            "",
            "| 模型 | 区域 | 预测平均 xHI | 相对 384 方向 MAE | 相对 1536 方向 MAE |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
        for name, model in forecast["forecasts"].items():
            for region, label in (("island", "原岛"), ("shell", "外壳")):
                estimates = model[region]
                lines.append(
                    f"| {variants[name]} | {label} | {_value(estimates['predicted_mean'])} | "
                    f"{_value(estimates['mae_to_384'])} | {_value(estimates['mae_to_1536'])} |"
                )
    lines += [
        "",
        "## 独立 seed 的盲测",
        "",
        (
            f"盲测 seed 为 {', '.join(map(str, summary['split_seeds']['blind']))}。"
            "下表的 precision 和 recall 针对 xHI > 0.9 的 grid。目标均为 95%。"
            "两列功率误差给出该场 primary 壳层中可计算的最大绝对相对误差。以 1536 方向为分母。"
        ),
        "功率判据为 5%。早先 107031 rising 的 5.44% 是对该历史个例的接受。这里的盲测仍使用 5%。",
        "",
        "| seed | slope | 模型 | 全场 MAE | precision | recall | 最大原始功率误差 | 最大归一化功率误差 | 功率判据 | 稳定岛检出 / 稳定岛总数 | 误报岛 |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |",
    ]
    ordered = sorted(
        blind_rows, key=lambda r: (r["seed"], r["slope"], r["variant"] != "frozen")
    )
    for row in ordered:
        score = row["score"]
        power, mask, counts = score["power"], score["mask"], score["islands"]
        lines.append(
            f"| {row['seed']} | {row['slope']} | {variants[row['variant']]} | {_value(score['mae'])} | "
            f"{_value(mask['precision'], '.2%')} | {_value(mask['recall'], '.2%')} | "
            f"{_value(power['max_primary_fractional_power_error'], '.2%')} | "
            f"{_value(power['max_primary_normalized_fractional_power_error'], '.2%')} | "
            f"{_gate(power['both_primary_power_pass_5pct'])} | "
            f"{counts['stable_teacher_islands_recovered']}/{counts['stable_teacher_islands']} | "
            f"{counts['false_islands']} |"
        )
    lines += [
        "",
        (
            "稳定岛要求 384 和 1536 方向的岛之间 IoU > 0.5。计作检出时预测岛与 1536 方向参考岛也须达到同一门槛。"
            "误报指与所有 1536 方向中性岛均无 grid 重合的预测岛。"
        ),
        "",
        "## 盲测 teacher 对角采样的敏感性",
        "",
        (
            "下表在相同 seed 和 slope 下比较 384 与 1536 方向的 teacher。参考值取自 1536 方向。"
            "最后一列统计没有 384 方向 IoU > 0.5 匹配的 1536 方向中性岛。"
        ),
        "",
        "| seed | slope | 全场 MAE | 跨过 0.9 的 grid 数 | 最大原始功率误差 | 最大归一化功率误差 | 未匹配参考岛 / 总数 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in ordered:
        if row["variant"] == "frozen":
            score, step = row["score"], row["teacher_step"]
            counts, power = score["islands"], step["power"]
            n, stable = counts["teacher_islands"], counts["stable_teacher_islands"]
            lines.append(
                f"| {row['seed']} | {row['slope']} | {_value(step['mae'])} | {score['uncertain_mask']['cells']} | "
                f"{_value(power['max_primary_fractional_power_error'], '.2%')} | "
                f"{_value(power['max_primary_normalized_fractional_power_error'], '.2%')} | {n - stable}/{n} |"
            )
    lines += [
        "",
        "## 体积平均中性分数对 slope 的响应",
        "",
        (
            "响应为相同 seed 内 rising 减去 falling 的差值。允许偏差为 1 个百分点。"
            "当 teacher 响应的绝对值达到 1 个百分点时还要求模型方向与其一致。"
        ),
        "",
        "| seed | 模型 | teacher 响应 (pp) | 预测响应 (pp) | 预测减 teacher (pp) | 判据 |",
        "| --- | --- | ---: | ---: | ---: | --- |",
    ]
    for name, label in variants.items():
        for pair in summary["blind"][name]["paired_volume_response_pp"]:
            lines.append(
                f"| {pair['seed']} | {label} | {_value(pair['teacher_pp'])} | "
                f"{_value(pair['predicted_pp'])} | {_value(pair['delta_pp'])} | {_gate(pair['pass'])} |"
            )
    lines += [
        "",
        "盲测的光子收支和稳定岛检出率按模型汇总。",
        "",
        "| 模型 | 最大相对光子残差 | 稳定岛检出率 | 误报岛总数 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name, label in variants.items():
        score = summary["blind"][name]
        lines.append(
            f"| {label} | {_value(score['max_relative_photon_residual'], '.3e')} | "
            f"{_value(score['stable_island_recall'], '.2%')} | {score['island_counts']['false_islands']} |"
        )
    with TemporaryDirectory(dir=work) as stage:
        target = Path(stage) / "study_results.md"
        target.write_text("\n".join(lines) + "\n", encoding="utf-8")
        target.replace(work / target.name)
