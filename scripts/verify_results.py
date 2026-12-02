"""Reproduce and verify published statistical summaries directly from `results/` CSV files.
直接从 `results/` CSV 文件复现并核验论文中的统计汇总结果（表 2--10 与补充材料表 SX）。

Usage / 用法:
    python scripts/verify_results.py
"""
from __future__ import annotations

import collections
import csv
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def holm_adjust(pvals: list[float]) -> np.ndarray:
    """Holm step-down multiple-comparison adjustment (Holm, 1979).
    Holm 逐步下降多重比较校正（Holm, 1979）。
    """
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    prev = 0.0
    for k, idx in enumerate(order):
        val = min(1.0, max(prev, (m - k) * pvals[idx]))
        adj[idx] = val
        prev = val
    return adj


def verify_main_and_ablation_stats():
    """Summarize +/approx/- significance counts from results/statistics_pvalues_a12.csv.
    汇总 results/statistics_pvalues_a12.csv 中全部主实验与消融实验的显著性计数（+/≈/−）。
    """
    path = RES / "statistics_pvalues_a12.csv"
    counts = collections.defaultdict(lambda: collections.Counter())
    a12_vals = collections.defaultdict(list)
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["client"] == "all_paired_20runs":
                continue
            key = (row["table"], row["method"])
            counts[key][row["sym"]] += 1
            if row["a12"]:
                a12_vals[key].append(float(row["a12"]))

    print("=== Client-level Holm-adjusted Wilcoxon rank-sum summaries / 客户端级显著性统计汇总 ===")
    for (tbl, method) in sorted(counts):
        c = counts[(tbl, method)]
        plus = c.get("+", 0)
        eq = c.get("approx", 0) + c.get("=", 0) + c.get("~", 0)
        minus = c.get("-", 0)
        mean_a12 = np.mean(a12_vals[(tbl, method)]) if a12_vals[(tbl, method)] else float("nan")
        print(f"  {tbl:32s} | {method:18s} | +/approx/- = {plus:2d}/{eq:2d}/{minus:2d} | mean A12 = {mean_a12:.3f}")


def verify_paired_20run_csv(csv_path: Path, ref_setting: str, title: str, ref_first_wl: bool = False):
    """Recompute average ranks, W/L counts, and Holm-adjusted Wilcoxon signed-rank p-values.
    从 20 次配对运行终值 CSV 重新计算平均排名、W/L 计数与 Holm 校正的 Wilcoxon 符号秩 p 值。
    """
    by_setting: dict[str, dict[int, list[float]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    order: list[str] = []
    with csv_path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            s = row["setting"]
            if s not in order:
                order.append(s)
            by_setting[s][int(row["client"])].append(float(row["best_objective"]))

    clients = sorted(by_setting[ref_setting])
    n_runs = len(by_setting[ref_setting][clients[0]])
    means = {s: np.array([np.mean(by_setting[s][c]) for c in clients]) for s in order}
    mat = np.column_stack([means[s] for s in order])
    avg_ranks = np.array([rankdata(row) for row in mat]).mean(axis=0)

    others = [s for s in order if s != ref_setting]
    p_raw = [float(wilcoxon(means[s], means[ref_setting], alternative="two-sided").pvalue) for s in others]
    p_holm = holm_adjust(p_raw)

    print(f"\n=== {title} (clients={len(clients)}, paired runs={n_runs}) ===")
    print(f"  {ref_setting:14s} | Avg. rank = {avg_ranks[order.index(ref_setting)]:.2f} | W/L = --    | p_Holm = --")
    for s, pr, ph in zip(others, p_raw, p_holm):
        r = avg_ranks[order.index(s)]
        if ref_first_wl:
            w = int(np.sum(means[ref_setting] < means[s]))
            l = int(np.sum(means[ref_setting] > means[s]))
        else:
            w = int(np.sum(means[s] < means[ref_setting]))
            l = int(np.sum(means[s] > means[ref_setting]))
        print(f"  {s:14s} | Avg. rank = {r:.2f} | W/L = {w:2d}/{l:<2d} | p_raw = {pr:.4f} | p_Holm = {ph:.3f}")


def main():
    verify_main_and_ablation_stats()
    sens_dir = RES / "sensitivity_ablation_20runs"
    verify_paired_20run_csv(sens_dir / "sensitivity_emt18_10d_20runs.csv", "Default",
                            "Table 10: 18-task EMT 10D sensitivity / 表 10：18 任务 EMT 10D 敏感性")
    verify_paired_20run_csv(sens_dir / "sensitivity_cec2022_10d_20runs.csv", "Default",
                            "Table 10: CEC2022 10D sensitivity / 表 10：CEC2022 10D 敏感性")
    verify_paired_20run_csv(sens_dir / "ablation_landmine_svm_2d_20runs.csv", "RPCGS",
                            "Table SX: Landmine SVM 2D ablation / 表 SX：地雷 SVM 2D 消融", ref_first_wl=True)


if __name__ == "__main__":
    main()
