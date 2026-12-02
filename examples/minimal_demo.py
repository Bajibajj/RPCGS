"""Minimal synchronous in-process demo of RPCGS on three shifted Sphere tasks.
RPCGS 在三个平移 Sphere 任务上的最小同步进程内示例（无需启动 HTTP 服务器，数秒即可运行）。

Runs cleanly both with and without `pyfmto` installed.
无论是否安装 `pyfmto` 均可直接运行。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rpcgs import RpcgsClient, RpcgsServer
from rpcgs.rpcgs_utils import Actions, ClientPackage


class SolutionArchive:
    """In-memory archive storing evaluated (x, y) pairs for one client.
    存储单个客户端已评估解与目标值 (x, y) 的内存存档。
    """
    def __init__(self):
        self.x = np.empty((0, 0), dtype=float)
        self.y = np.empty((0, 1), dtype=float)
        self.num_updated = 0

    def add(self, x: np.ndarray, y: np.ndarray):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1, 1)
        self.x = x.copy() if self.x.size == 0 else np.vstack([self.x, x])
        self.y = np.vstack([self.y, y])
        self.num_updated = x.shape[0]

    @property
    def size(self):
        return self.y.shape[0]

    @property
    def y_min(self):
        return float(np.min(self.y))


class ShiftedSphereProblem:
    """Simple d-dimensional shifted Sphere black-box task for quick verification.
    用于快速验证的 d 维平移 Sphere 黑盒优化任务。
    """
    def __init__(self, cid: int, shift: np.ndarray, dim: int = 3, fe_init: int = 7, fe_max: int = 17, seed: int = 0):
        self.id = cid
        self.name = f"shifted_sphere_{cid}"
        self.dim = dim
        self.obj = 1
        self.fe_init = fe_init
        self.fe_max = fe_max
        self.lb = -5.0 * np.ones(dim)
        self.ub = 5.0 * np.ones(dim)
        self.shift = np.asarray(shift, dtype=float).reshape(1, -1)
        self.rng = np.random.default_rng(seed)
        self.auto_update_solutions = True
        self.solutions = SolutionArchive()
        self.evaluate(self.random_uniform_x(fe_init))

    def random_uniform_x(self, n: int):
        return self.rng.uniform(self.lb, self.ub, size=(int(n), self.dim))

    def evaluate(self, x: np.ndarray):
        x = np.asarray(x, dtype=float).reshape(-1, self.dim)
        y = np.sum((x - self.shift) ** 2, axis=1, keepdims=True)
        self.solutions.add(x, y)
        return y


class InProcessRpcgsClient(RpcgsClient):
    """Thin adapter routing request_server() directly to an in-process RpcgsServer.
    轻量适配器：将 request_server() 直接转发至进程内 RpcgsServer，便于单进程演示。
    """
    def __init__(self, problem, server: RpcgsServer, **kwargs):
        super().__init__(problem, **kwargs)
        self._local_server = server
        if hasattr(server, "register_client"):
            server.register_client(self.id)
        elif hasattr(server, "_active_clients"):
            server._active_clients.add(int(self.id))

    def request_server(self, package: ClientPackage, repeat: int = 1, interval: float = 0.0, msg: str | None = None):
        return self._local_server.handle_request(package)


def run_synchronous_round(clients: list[InProcessRpcgsClient], server: RpcgsServer):
    """Execute one synchronous federated round matching Algorithm 1.
    执行一轮与算法 1 完全对应的同步联邦优化。
    """
    # Phase 1: fit local RBF + bootstrap ensemble and upload generator & elite center
    # 阶段 1：拟合本地 RBF 与 bootstrap 集成，上传生成器参数与精英中心
    for c in clients:
        c._fit_surrogates()
        data = {"center": c._elite_center(), "generator": c.generator.get_state()}
        c.request_server(ClientPackage(cid=c.id, action=Actions.PUSH_UPDATE, version=c.version, data=data))

    # Phase 2: server equal-weight averaging + unchanged elite center forwarding (Eq. (10))
    # 阶段 2：服务器等权平均生成器并原样转发所有精英中心（式 (10)）
    server.aggregate()

    # Phase 3: download broadcast, construct pool, refit generator periodically, select argmax local EI
    # 阶段 3：下载联邦广播、构建候选池、定期重训生成器，并最大化本地 EI 选点评估
    for c in clients:
        payload = c.request_server(ClientPackage(cid=c.id, action=Actions.PULL_UPDATE, version=c.version)) or {}
        c.generator.set_state(payload.get("generator"))
        c._centers = list(payload.get("centers") or [])
        pool = c._build_pool()
        if c.version == 1 or c.version - c._last_generator_update_ver >= c.generator_update_interval:
            c._train_generator(pool)
            c._last_generator_update_ver = c.version
        prev_best = float(c.y_min)
        next_x = c._select_by_ei(pool)
        next_y = float(np.asarray(c.problem.evaluate(next_x)).reshape(-1)[0])
        c._update_local_region(prev_best - next_y, prev_best)
        c.version += 1


def main():
    server = RpcgsServer(d_share_size=50, collaborate=True, debug_dir="out/rpcgs-demo", debug_level="ERROR")
    # Ensure server knows total participating clients | 确保服务器记录全部参与客户端 ID
    shifts = [
        np.array([0.0, 0.0, 0.0]),
        np.array([0.3, 0.3, 0.3]),
        np.array([1.5, -1.0, 0.5]),
    ]
    clients = [
        InProcessRpcgsClient(
            ShiftedSphereProblem(cid=cid, shift=shift, dim=3, fe_init=7, fe_max=17, seed=100 + cid),
            server=server,
            seed=200 + cid,
            diag_log=False,
            debug_level="ERROR",
        )
        for cid, shift in enumerate(shifts, start=1)
    ]
    # Register bounds and download shared reference set Z | 注册边界并下载共享参考点集 Z
    for c in clients:
        c.request_server(ClientPackage(cid=c.id, action=Actions.PUSH_INIT, data={"dim": c.dim, "bound": (c.lb_vec, c.ub_vec)}))
    for c in clients:
        resp = c.request_server(ClientPackage(cid=c.id, action=Actions.PULL_INIT))
        c.d_share = np.asarray(resp["d_share"])

    # Run 10 rounds (7 initial + 10 infill = 17 evaluations per client) | 运行 10 轮联邦优化
    for _ in range(10):
        run_synchronous_round(clients, server)

    print("RPCGS minimal demo completed / 最小示例运行完成:")
    for c in clients:
        print(f"  Client {c.id}: evaluations={c.solutions.size}, best_y={c.y_min:.6f}")


if __name__ == "__main__":
    main()
