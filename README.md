# RPCGS: Federated Proposal Transfer with Local Expected Improvement

Official code, configurations, and experimental records for the manuscript:

> **Federated Proposal Transfer with Local Expected Improvement for Many-Task Expensive Black-Box Optimization**

---

## Overview / 项目简介

**Robust Proposal Consensus and Guided Search (RPCGS)** addresses federated many-task expensive black-box optimization by decoupling cross-client knowledge transfer from candidate scoring:

- **Proposal transfer (candidate generation)**: The server computes an equal-weight average of clients' quantile-conditioned proposal generators (consensus generator) and forwards compact elite centers (mean and coordinate-wise spread of each client's best solutions) unchanged—requiring no task-similarity matrix or client clustering.
- **Strictly local scoring (pre-screening)**: Each client constructs a 240-point candidate pool (96 uniform, 48 adaptive trust-region, 64 transferred proposals, and 32 boundary candidates) and selects every expensive query by maximizing **local expected improvement (EI)** under its own Gaussian RBF surrogate and 5-model bootstrap ensemble.

> **中文简介**：RPCGS 面向联邦多任务昂贵黑盒优化问题，将跨客户端知识迁移与候选评分相分离——服务器仅对客户端条件提议生成器作等权参数平均（共识生成器）并原样转发紧凑精英中心（无需任务相似度矩阵或聚类），各客户端则在 240 点结构化候选池上仅依据本地高斯 RBF 代理模型与 bootstrap 集成的**本地期望改进（EI）**筛选下一个昂贵评估点。

---

## Repository Structure / 目录结构

```text
RPCGS/
├── README.md                          # Documentation (EN / CN) | 说明文档
├── requirements.txt                   # Python dependencies | 依赖清单
├── rpcgs/                             # Core RPCGS implementation (pyfmto-compatible) | 核心算法源码
│   ├── __init__.py                    # pyfmto AlgorithmData entry point | 算法入口
│   ├── rpcgs_client.py                # Client-side loop (Algorithm 1, Sec. 4.1--4.4) | 客户端主循环
│   ├── rpcgs_server.py                # Server aggregation & elite forwarding (Eq. 10) | 服务器聚合
│   ├── rpcgs_utils.py                 # Gaussian RBF surrogate & conditional generator | RBF 与生成器
│   └── framework.py                   # Minimal in-process shim when pyfmto is absent | 轻量回退接口
├── configs/                           # Reproducible YAML configs (Sec. S1 & Table SII) | 实验配置文件
│   ├── main_benchmarks.yaml           # Main suites + baseline defaults | 主实验与基线配置
│   ├── ablations.yaml                 # Local-only, No-collab., Gen.-only, Cen.-only | 消融配置
│   └── sensitivity.yaml               # 7 sensitivity variants (Table 10, 20 runs) | 敏感性配置
├── examples/
│   └── minimal_demo.py                # Standalone 3-client demo (< 3 s) | 本地最小可运行示例
├── results/                           # Experimental records, p-values & A12 | 实验记录与统计检验
│   ├── statistics_pvalues_a12.csv     # Raw p-values, Holm p_Holm, Vargha-Delaney A12 | 全量统计结果
│   ├── runtime_communication.csv      # Table 7 communication volume & runtime | 通信量与运行时间
│   └── sensitivity_ablation_20runs/   # Per-run finals CSVs for Table 10 & Table SX | 20 次运行原始终值
└── scripts/
    └── verify_results.py              # Recompute Table 10, Table SX & summary stats | 一键验算脚本
```

---

## Installation / 环境安装

Experiments are built on the open-source federated many-task optimization library [`pyfmto`](https://pypi.org/project/pyfmto/) and benchmark suite [`fmto`](https://github.com/Xiaoxu-Zhang/fmto).

```bash
pip install -r requirements.txt
```

*(Note: `examples/minimal_demo.py` and `scripts/verify_results.py` also run standalone with only `numpy`, `scipy`, `pyDOE3`, and optionally `torch`.)*

---

## Quick Start / 快速开始

### 1. Run the minimal in-process demo / 运行本地最小示例

```bash
python examples/minimal_demo.py
```

This launches three synthetic shifted Sphere clients in-process, executes 10 synchronous rounds of Algorithm 1 (consensus generator averaging + elite center forwarding + local RBF/bootstrap EI selection), and prints each client's best objective value.

### 2. Verify published statistical tables / 一键复现统计检验与表 10 / 表 SX

```bash
python scripts/verify_results.py
```

This script verifies:
- All client-level significance counts (`+/≈/−`), Holm-adjusted Wilcoxon rank-sum `p_Holm`, and Vargha–Delaney `A12` effect sizes in `results/statistics_pvalues_a12.csv`;
- Exact 20-paired-run statistics for **Table 10** (`sensitivity_emt18_10d_20runs.csv`, `sensitivity_cec2022_10d_20runs.csv`) and **Supplementary Table SX** (`ablation_landmine_svm_2d_20runs.csv`).

### 3. Integrate with `pyfmto` / 接入 `pyfmto` 运行完整基准

Copy `rpcgs/` into your `pyfmto` algorithms directory and launch experiments using the settings in `configs/main_benchmarks.yaml`, `configs/ablations.yaml`, or `configs/sensitivity.yaml`. All RPCGS parameters are identical across all benchmarks and dimensions (Supplementary Table SII).
