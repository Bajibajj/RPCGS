"""Client-side optimization loop of RPCGS (Algorithm 1, Sections 4.1--4.4):
proposal transfer (consensus generator + forwarded elite centers) decoupled from strictly local EI scoring.
RPCGS 客户端优化循环（算法 1，第 4.1--4.4 节）：
将联邦知识限制在候选提议生成阶段（共识生成器 + 精英中心），候选评分严格由本地 RBF 代理模型与 bootstrap EI 完成。
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import norm

try:
    from pyfmto.framework import Client, record_runtime
except ImportError:  # Fallback when pyfmto is not installed | 未安装 pyfmto 时的回退导入
    from .framework import Client, record_runtime

from .rpcgs_utils import (
    Actions,
    ClientPackage,
    ConditionalGenerator,
    LeastSquaresRBF,
    RunFileLogger,
    empirical_quantiles,
    minmax_normalize,
    reduce_signature,
    to_unit_cube,
)


class RpcgsClient(Client):
    """RPCGS client executing one synchronous federated round per expensive evaluation (Algorithm 1).
    RPCGS 客户端，每次昂贵目标评估对应一轮同步联邦通信（算法 1）。

    Default parameter values match Supplementary Table SII (identical across all benchmarks).
    默认参数与补充材料表 SII 完全一致（跨所有测试基准与维度保持相同，无逐基准调参）。
    """

    def __init__(self, problem, **kwargs):
        super().__init__(problem)
        self.problem.auto_update_solutions = True
        g = kwargs.get
        # 1. Local Gaussian RBF surrogate & bootstrap ensemble (Section 4.2)
        # 1. 本地高斯 RBF 代理模型与 bootstrap 集成（第 4.2 节）
        self.rbf_ridge, self.rbf_alpha = float(g("rbf_ridge", 1e-6)), float(g("rbf_alpha", 1.0))
        self.bootstrap_num = int(g("bootstrap_num", 5))
        self.y_norm = str(g("y_norm", "zscore")).lower()

        # 2. Structured candidate pool of 240 points: uniform + trust-region + transferred + boundary (Section 4.3)
        # 2. 240 点结构化候选池：均匀采样 96 + 自适应信赖域 48 + 联邦迁移提议 64 + 边界候选 32（第 4.3 节）
        self.candidate_random = int(g("candidate_random", 96))
        self.candidate_perturb = int(g("candidate_perturb", 48))
        self.candidate_generate = int(g("candidate_generate", 64))
        self.candidate_boundary = int(g("candidate_boundary", 32))

        # Adaptive trust-region parameters following TuRBO [Eriksson et al., 2019]
        # 参照 TuRBO [Eriksson et al., 2019] 的自适应信赖域半宽更新参数
        self.local_region = bool(g("local_region", True))
        self.tr_init, self.tr_min, self.tr_max = float(g("tr_init", 0.2)), float(g("tr_min", 0.0125)), float(g("tr_max", 0.5))
        self.tr_succ_tol = int(g("tr_succ_tol", 3))
        self.tr_fail_tol = int(g("tr_fail_tol", 0)) or max(4, self.dim)
        self.tr_radius, self._tr_succ, self._tr_fail = self.tr_init, 0, 0

        # 3. Conditional generator & task embedding parameters (Section 4.4)
        # 3. 条件提议生成器与任务嵌入参数（第 4.4 节）
        self.pseudo_top_quantile = float(g("pseudo_top_quantile", 0.15))
        self.acq_lambda = float(g("acq_lambda", 2.0))
        self.generator_update_interval = int(g("generator_update_interval", 5))
        self.generator_max_true = int(g("generator_max_true", 16))
        self.generator_max_pseudo = int(g("generator_max_pseudo", 24))
        self.q_targets = list(g("q_targets", [0.2, 0.1, 0.05]))
        self.embed_dim = int(g("embed_dim", 8))
        # task_embed: "rank" (default) or "const" (constant-embedding sensitivity ablation)
        # task_embed："rank"（默认排序嵌入）或 "const"（常向量嵌入敏感性变体）
        self.task_embed = str(g("task_embed", "rank")).lower()

        # Optional ablation switches (fixed by default in RPCGS) | 可选消融开关（RPCGS 默认全固定）
        self.allocation = str(g("allocation", "fixed")).lower()
        self.alloc_prior = [float(v) for v in g("alloc_prior", [1.0, 9.0])]
        self.alloc_decay = float(g("alloc_decay", 0.95))
        self.alloc_min_share = float(g("alloc_min_share", 0.05))
        self._alloc_succ, self._alloc_tries = np.zeros(4), np.zeros(4)

        # 4. Transfer-specific hyperparameters (Table 10): rho = 0.75, n_tr = 64, kappa = 0.5
        # 4. 迁移专属超参数（表 10）：生成器占比 rho = 0.75、迁移槽位数 n_tr = 64、中心扰动尺度 kappa = 0.5
        # proposal: "hybrid" (RPCGS), "generator" (Gen.-only), or "centers" (Cen.-only)
        # proposal："hybrid"（完整 RPCGS）、"generator"（仅共识生成器）或 "centers"（仅精英中心）
        self.proposal = str(g("proposal", "hybrid")).lower()
        self.center_alloc = str(g("center_alloc", "uniform")).lower()
        self.center_scale = float(g("center_scale", 0.5))
        self.hybrid_gen_share = float(g("hybrid_gen_share", 0.75))
        self._centers: list[dict] = []
        self._arm_succ: dict = {}
        self._arm_tries: dict = {}
        self.diag_log = bool(g("diag_log", True))
        self.seed = g("seed", None)
        self.debug_level = str(g("debug_level", "INFO")).upper()
        self.pull_repeat, self.pull_interval = int(g("pull_repeat", 300)), float(g("pull_interval", 1.0))

        self.rng = np.random.default_rng(self.seed)
        self.lb_vec = self.lb if isinstance(self.lb, np.ndarray) else np.ones(self.dim) * self.lb
        self.ub_vec = self.ub if isinstance(self.ub, np.ndarray) else np.ones(self.dim) * self.ub
        new_rbf = lambda: LeastSquaresRBF(self.dim, 2 * self.dim + 1, ridge=self.rbf_ridge, alpha=self.rbf_alpha)
        self.local_model = new_rbf()
        self.bootstrap_models = [new_rbf() for _ in range(max(1, self.bootstrap_num))]
        self.generator = ConditionalGenerator(
            self.dim, self.embed_dim, latent_dim=int(g("generator_latent", 8)), hidden_dim=int(g("generator_hidden", 64)),
            lr=float(g("generator_lr", 1e-3)), epochs=int(g("generator_epochs", 50)),
            batch_size=int(g("generator_batch_size", 32)), backend=g("generator_backend", "auto"), seed=self.seed,
            loss=g("generator_loss", "mse"))
        self._yn = (0.0, 1.0)
        self.version = 1
        self.d_share = None
        self.file_logger = None
        self._diag_path = None
        self._last_generator_update_ver = 0
        self._last_choice = None

    # ---------------------------------------------------------------- rounds / 联邦优化轮次
    def optimize(self):
        if self.d_share is None:
            self._initializing()
        else:
            self._optimizing()

    def _initializing(self):
        """Register client box bounds and download the shared reference set Z.
        注册客户端搜索边界并下载共享参考点集 Z。
        """
        self.request_server(ClientPackage(cid=self.id, action=Actions.PUSH_INIT,
                                          data={"dim": self.dim, "bound": (self.lb_vec, self.ub_vec)}))
        resp = self.request_server(ClientPackage(cid=self.id, action=Actions.PULL_INIT), repeat=100, interval=0.1)
        self.d_share = np.asarray(resp["d_share"])
        debug_dir = Path(resp["debug_dir"])
        self.file_logger = RunFileLogger(debug_dir / f"client_{self.id:02d}_{self.problem.name}.log", level=self.debug_level)
        if self.diag_log:
            self._diag_path = debug_dir / f"diag_client_{self.id:02d}.jsonl"

    @record_runtime("Total")
    def _optimizing(self):
        """Execute the five steps of one RPCGS round (Algorithm 1).
        执行一轮 RPCGS 的五个核心步骤（算法 1）。
        """
        t0 = time.perf_counter()
        self._fit_surrogates()       # Step 1: fit local RBF + M bootstrap networks | 步骤 1：拟合本地 RBF 与 M 个 bootstrap 网络
        self._exchange_generator()   # Steps 2-3: upload generator/center & receive broadcast | 步骤 2-3：上传并接收联邦广播
        t1 = time.perf_counter()
        pool = self._build_pool()    # Step 4: construct 240-point pool & score locally | 步骤 4：构建 240 候选池并本地预测
        if self.proposal != "centers" and (
                self.version == 1 or self.version - self._last_generator_update_ver >= max(1, self.generator_update_interval)):
            self._train_generator(pool)
            self._last_generator_update_ver = self.version
        t2 = time.perf_counter()
        prev_best, radius = float(self.y_min), float(self.tr_radius)
        next_x = self._select_by_ei(pool)  # Step 5: select argmax local EI (Eq. (6)) | 步骤 5：最大化本地 EI 选点（式 (6)）
        t3 = time.perf_counter()
        next_y = float(np.asarray(self.problem.evaluate(next_x)).reshape(-1)[0])
        self._update_local_region(prev_best - next_y, prev_best)
        self._update_allocation(pool, next_y < prev_best)
        self._update_arms(pool, next_y < prev_best)
        if self._diag_path is not None:
            self._write_diagnostics(pool, next_y, prev_best, radius, {"fit_comm": t1 - t0, "pool_gen": t2 - t1, "select": t3 - t2})
        self.record_round_info("FE", self.solutions.size)
        self.record_round_info("Best", f"{self.solutions.y_min:.4f}")
        self.version += 1

    def _exchange_generator(self):
        """Upload generator parameters & elite center; download consensus generator & all elite centers.
        Local surrogates and evaluated archives never leave the client.
        上传生成器参数与精英中心；下载共识生成器与全体精英中心。本地代理模型和已评估数据永不离开客户端。
        """
        data = {}
        if self.proposal in ("centers", "hybrid"):
            data["center"] = self._elite_center()
        if self.proposal in ("generator", "hybrid"):
            data["generator"] = self.generator.get_state()
        self.request_server(ClientPackage(cid=self.id, action=Actions.PUSH_UPDATE, version=self.version, data=data))
        payload = self.request_server(ClientPackage(cid=self.id, action=Actions.PULL_UPDATE, version=self.version),
                                      repeat=self.pull_repeat, interval=self.pull_interval) or {}
        self.generator.set_state(payload.get("generator"))
        self._centers = list(payload.get("centers") or [])

    def _elite_center(self) -> dict:
        """Compute elite center (mean m_i^t and clipped coordinate-wise std v_i^t) in [0, 1]^d (Section 4.4).
        在单位超立方体 [0, 1]^d 中计算精英中心（前 k_i 个最优解的均值 m_i^t 与下限截断标准差 v_i^t，第 4.4 节）。
        """
        y = self.y.reshape(-1)
        k = int(min(self.generator_max_true, max(2, np.ceil(self.pseudo_top_quantile * y.size))))
        elite = to_unit_cube(self.x[np.argsort(y)[:k]], self.lb_vec, self.ub_vec)
        return {"mean": elite.mean(axis=0), "spread": np.maximum(elite.std(axis=0), 0.01)}

    # ---------------------------------------------------------------- local surrogate / 本地代理模型
    def _ty(self, y) -> np.ndarray:
        y = np.asarray(y, dtype=float)
        return y if self.y_norm == "none" else (y - self._yn[0]) / self._yn[1]

    def _fit_surrogates(self):
        """Standardize observed objectives and fit local RBF + M bootstrap RBF models (Section 4.2).
        对本地观测目标值标准化，并拟合主高斯 RBF 模型与 M 个 bootstrap RBF 集成模型（第 4.2 节）。
        """
        y = np.asarray(self.y, dtype=float).reshape(-1)
        self._yn = (float(np.mean(y)), float(np.std(y)) or 1.0)
        ty = self._ty(self.y)
        self.local_model.train(self.x, ty)
        xu, idx = np.unique(self.x, axis=0, return_index=True)
        for model in self.bootstrap_models:
            if xu.shape[0] <= 3:
                model.copy_from(self.local_model)
                continue
            b = self.rng.integers(0, xu.shape[0], size=xu.shape[0])
            model._kernel_size = 2 * self.dim + 1
            model.train(xu[b], ty[idx][b])

    def _predict(self, X: np.ndarray):
        """Predict local RBF mean mu_i(x) and bootstrap predictive spread s_hat_i(x) (Eq. (4)).
        预测本地 RBF 均值 mu_i(x) 与 bootstrap 预测标准差 s_hat_i(x)（式 (4)）。
        """
        mu = self.local_model.predict(X).reshape(-1)
        boot = np.stack([m.predict(X).reshape(-1) for m in self.bootstrap_models])
        return mu, np.std(boot, axis=0)

    def _task_embedding(self) -> np.ndarray:
        """Compute 8D rank-based task embedding e_i^t on shared reference points Z (Section 4.4).
        在共享参考点集 Z 上根据本地代理预测排序计算 8 维任务嵌入 e_i^t（第 4.4 节）。
        """
        if self.task_embed == "const":
            return np.full(self.embed_dim, 0.5)
        rank = self.local_model.predict(self.d_share).reshape(-1).argsort().argsort().astype(float)
        return reduce_signature(minmax_normalize(rank), self.embed_dim)

    # ---------------------------------------------------------------- candidate pool / 候选池构建
    def _pool_sizes(self) -> np.ndarray:
        base = np.array([self.candidate_random, self.candidate_perturb, self.candidate_generate, self.candidate_boundary], float)
        if self.allocation != "bandit":
            return base.astype(int)
        a, b = self.alloc_prior
        rate = (self._alloc_succ + a) / (self._alloc_tries + a + b)
        share = base * rate / (base * rate).sum()
        share = np.maximum(share, self.alloc_min_share * (base > 0))
        share /= share.sum()
        sizes = np.floor(share * base.sum()).astype(int)
        sizes[np.argmax(share)] += int(base.sum()) - sizes.sum()
        return sizes

    def _update_allocation(self, pool: dict, success: bool):
        self._alloc_succ *= self.alloc_decay
        self._alloc_tries *= self.alloc_decay
        if self._last_choice is not None and pool["source"][self._last_choice] < 4:
            s = int(pool["source"][self._last_choice])
            self._alloc_tries[s] += 1.0
            self._alloc_succ[s] += float(success)

    @record_runtime("Pool")
    def _build_pool(self) -> dict:
        """Build structured candidate pool C_i^t = C_U U C_L U C_T U C_B and evaluate solely with local RBF.
        构建结构化候选池 C_i^t = C_U U C_L U C_T U C_B，并仅使用本地代理模型预测均值与不确定性。
        """
        n_uni, n_loc, n_gen, n_bnd = self._pool_sizes()
        blocks = [self.problem.random_uniform_x(n_uni).reshape(-1, self.dim),
                  self._local_candidates(n_loc),
                  self._generated_candidates(n_gen),
                  self._boundary_candidates(n_bnd)]
        arms = np.concatenate([np.full(len(blocks[0]) + len(blocks[1]), -1), self._gen_arms,
                               np.full(len(blocks[3]), -1)])
        X = np.vstack([b for b in blocks if b.size > 0])
        source = np.concatenate([np.full(len(b), i) for i, b in enumerate(blocks)])  # 0:C_U, 1:C_L, 2:C_T, 3:C_B
        mu, unc = self._predict(X)
        return {"X": X, "source": source, "arm": arms, "mu": mu, "unc": unc}

    def _local_candidates(self, num: int) -> np.ndarray:
        """Sample C_L uniformly inside the adaptive trust region around the incumbent (Section 4.3).
        在当前最优解周围的自适应信赖域超矩形内均匀采样本地精细候选集 C_L（第 4.3 节）。
        """
        if num <= 0:
            return np.empty((0, self.dim))
        span = self.ub_vec - self.lb_vec
        if self.local_region:
            center = self.x[int(np.argmin(self.y.reshape(-1)))]
            return np.clip(center + self.rng.uniform(-1.0, 1.0, size=(num, self.dim)) * span * self.tr_radius,
                           self.lb_vec, self.ub_vec)
        elites = self.x[np.argsort(self.y.reshape(-1))[:5]]
        base = elites[self.rng.integers(0, len(elites), size=num)]
        return np.clip(base + self.rng.normal(scale=0.1 * span, size=(num, self.dim)), self.lb_vec, self.ub_vec)

    def _generated_candidates(self, num: int) -> np.ndarray:
        self._gen_arms = np.full(max(num, 0), -1)
        if num <= 0:
            return np.empty((0, self.dim))
        if self.proposal in ("centers", "hybrid"):
            return self._center_candidates(num)
        return self._generator_samples(num)

    def _generator_samples(self, num: int) -> np.ndarray:
        """Sample proposals equally across target quantiles q in {0.2, 0.1, 0.05}.
        在目标分位数 q in {0.2, 0.1, 0.05} 上等额采样共识生成器候选提议。
        """
        if num <= 0:
            return np.empty((0, self.dim))
        emb = self._task_embedding()
        counts = [num // len(self.q_targets) + (i < num % len(self.q_targets)) for i in range(len(self.q_targets))]
        return np.vstack([self.generator.sample(c, float(q), emb, self.lb_vec, self.ub_vec)
                          for q, c in zip(self.q_targets, counts)])

    def _center_candidates(self, num: int) -> np.ndarray:
        """Construct C_T combining consensus generator (share rho) and forwarded elite centers (share 1 - rho).
        Center slots follow equal fractional quota (1 - rho)*n_tr / K with largest-remainder rounding
        (ties broken by ascending client ID); extra slots per center use Eq. (7) Gaussian perturbation.

        构建迁移提议集 C_T：结合共识生成器（占比 rho）与转发精英中心（占比 1 - rho）。
        精英中心名额按等额配额 (1 - rho)*n_tr / K 结合最大余数法分配（同余数按客户端 ID 升序）；
        同一中心的额外槽位按式 (7) 施加高斯扰动。
        """
        if not self._centers:
            self._gen_arms = np.full(0, -1)
            return np.empty((0, self.dim))
        arms = {int(c["cid"]): (np.asarray(c["mean"]), np.asarray(c["spread"])) for c in self._centers}
        hybrid = self.proposal == "hybrid"
        if not hybrid:
            arms[0] = (np.mean([m for m, _ in arms.values()], axis=0), np.mean([s for _, s in arms.values()], axis=0))
        keys = sorted(arms) if not hybrid else [0] + sorted(arms)
        n_cen = len(keys) - 1 if hybrid else len(keys)
        base = np.array([self.hybrid_gen_share if (hybrid and k == 0) else
                         (1.0 - self.hybrid_gen_share if hybrid else 1.0) / n_cen for k in keys])
        if self.center_alloc == "bandit":
            a, b = self.alloc_prior
            w = base * np.array([(self._arm_succ.get(k, 0.0) + a) / (self._arm_tries.get(k, 0.0) + a + b) for k in keys])
        else:
            w = base
        share = w / w.sum() * num
        counts = np.floor(share).astype(int)
        for i in np.argsort(-(share - counts))[:num - counts.sum()]:
            counts[i] += 1
        blocks, labels = [], []
        for k, n in zip(keys, counts):
            if n <= 0:
                continue
            if hybrid and k == 0:
                blocks.append(to_unit_cube(self._generator_samples(n), self.lb_vec, self.ub_vec))
                labels.append(np.full(n, 0))
                continue
            mean, spread = arms[k]
            pts = np.vstack([mean, mean + self.center_scale * spread * self.rng.normal(size=(n - 1, self.dim))])
            blocks.append(np.clip(pts, 0.0, 1.0))
            labels.append(np.full(n, k))
        self._gen_arms = np.concatenate(labels)
        return self.lb_vec + np.vstack(blocks) * (self.ub_vec - self.lb_vec)

    def _update_arms(self, pool: dict, success: bool):
        for k in self._arm_tries:
            self._arm_tries[k] *= self.alloc_decay
            self._arm_succ[k] *= self.alloc_decay
        if self._last_choice is not None and pool["arm"][self._last_choice] >= 0:
            k = int(pool["arm"][self._last_choice])
            self._arm_tries[k] = self._arm_tries.get(k, 0.0) + 1.0
            self._arm_succ[k] = self._arm_succ.get(k, 0.0) + float(success)

    def _boundary_candidates(self, num: int) -> np.ndarray:
        """Build C_B by projecting incumbent coordinates to bounds (2d points) plus random boundary samples.
        构建边界候选集 C_B：将当前最优解逐维投影至上下界（2d 个点），其余槽位以单坐标固定边界的均匀采样补齐。
        """
        if num <= 0:
            return np.empty((0, self.dim))
        inc = self.x[int(np.argmin(self.y.reshape(-1)))]
        proj = np.repeat(inc[None, :], 2 * self.dim, axis=0)
        for j in range(self.dim):
            proj[2 * j, j], proj[2 * j + 1, j] = self.lb_vec[j], self.ub_vec[j]
        extra = max(0, num - len(proj))
        rand = self.problem.random_uniform_x(extra).reshape(-1, self.dim) if extra else np.empty((0, self.dim))
        if extra:
            cols, side = self.rng.integers(0, self.dim, size=extra), self.rng.integers(0, 2, size=extra)
            rand[np.arange(extra), cols] = np.where(side == 0, self.lb_vec[cols], self.ub_vec[cols])
        return np.vstack([proj, rand])[:num]

    # ---------------------------------------------------------------- generator refit & local EI / 生成器训练与本地 EI 选择
    @record_runtime("Gen")
    def _train_generator(self, pool: dict):
        """Refit local generator on top evaluated points T_{i,eval}^t and optimistic pool points T_{i,pool}^t (Eq. (9)).
        使用最优已评估点 T_{i,eval}^t 与乐观代理高分候选点 T_{i,pool}^t 重新拟合本地生成器（式 (9)）。
        """
        y = self.y.reshape(-1)
        q_true = empirical_quantiles(y)
        true_idx = np.where(q_true <= max(self.pseudo_top_quantile, min(self.q_targets)))[0]
        true_idx = true_idx[np.argsort(y[true_idx])[:self.generator_max_true]]
        q_pool = empirical_quantiles(pool["mu"] - self.acq_lambda * minmax_normalize(pool["unc"]))
        pseudo_idx = np.where(q_pool <= self.pseudo_top_quantile)[0]
        pseudo_idx = pseudo_idx[np.argsort(q_pool[pseudo_idx])[:self.generator_max_pseudo]]
        X = np.vstack([self.x[true_idx], pool["X"][pseudo_idx]])
        if X.size == 0:
            return
        q = np.concatenate([q_true[true_idx], q_pool[pseudo_idx]])
        self.generator.fit(to_unit_cube(X, self.lb_vec, self.ub_vec), q, self._task_embedding(), np.ones(len(X)))

    @record_runtime("Select")
    def _select_by_ei(self, pool: dict) -> np.ndarray:
        """Select next unevaluated infill point maximizing strictly local expected improvement (Eqs. (5)--(6)).
        在排除已评估点后，选择最大化纯本地期望改进 EI_i(x) 的下一个填充点（式 (5)--(6)）。
        """
        mu, sigma = pool["mu"], np.maximum(pool["unc"], 1e-12)
        best = float(self._ty(np.array([self.y_min])).reshape(-1)[0])
        z = (best - mu) / sigma
        pool["ei"] = (best - mu) * norm.cdf(z) + sigma * norm.pdf(z)
        for idx in np.argsort(-pool["ei"]):
            if not np.any(np.all(np.isclose(self.x, pool["X"][idx]), axis=1)):
                self._last_choice = int(idx)
                return pool["X"][idx].copy()
        self._last_choice = None
        return self.problem.random_uniform_x(1).reshape(-1)

    def _update_local_region(self, improvement: float, prev_best: float):
        """Update adaptive trust-region half-width r_i^t (Section 4.3, threshold 10^-3 |b_i^t|).
        更新自适应信赖域半宽 r_i^t（第 4.3 节，有效改进阈值 10^-3 |b_i^t|）。
        """
        if not self.local_region:
            return
        if improvement > 1e-3 * max(abs(prev_best), 1e-12):
            self._tr_succ, self._tr_fail = self._tr_succ + 1, 0
        else:
            self._tr_succ, self._tr_fail = 0, self._tr_fail + 1
        if self._tr_succ >= self.tr_succ_tol:
            self.tr_radius, self._tr_succ = min(2.0 * self.tr_radius, self.tr_max), 0
        elif self._tr_fail >= self.tr_fail_tol:
            self.tr_radius, self._tr_fail = 0.5 * self.tr_radius, 0
            if self.tr_radius < self.tr_min:
                self.tr_radius = self.tr_init

    def _write_diagnostics(self, pool: dict, y: float, prev_best: float, radius: float, timing: dict):
        rec = {"ver": int(self.version), "fe": int(self.solutions.size), "y": y, "best_before": prev_best,
               "improved": bool(y < prev_best), "tr_radius": radius, "pool_size": int(len(pool["X"])),
               "pool_sources": np.bincount(pool["source"], minlength=4).tolist(),
               "timing": {k: round(v, 4) for k, v in timing.items()}}
        i = self._last_choice
        if i is not None:
            rec["chosen"] = {"source": int(pool["source"][i]), "arm": int(pool["arm"][i]), "mu": float(pool["mu"][i]),
                             "unc": float(pool["unc"][i]), "ei": float(pool["ei"][i])}
        with self._diag_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")

    @property
    def x(self):
        return self.solutions.x

    @property
    def y(self):
        return self.solutions.y

    @property
    def y_min(self):
        return self.solutions.y_min
