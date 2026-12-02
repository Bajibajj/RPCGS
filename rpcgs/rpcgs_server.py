"""Server-side aggregation of RPCGS (Section 4.4, Eq. (10)):
equal-weight averaging of client generators and unchanged forwarding of elite centers.
RPCGS 服务器端聚合模块（第 4.4 节，式 (10)）：
对所有客户端生成器执行等权参数平均，并原样转发各客户端精英中心，无需相似度矩阵或客户端聚类。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

try:
    from pyfmto.framework import Server, SyncDataManager
except ImportError:  # Fallback when pyfmto is not installed | 未安装 pyfmto 时的回退导入
    from .framework import Server, SyncDataManager

from .rpcgs_utils import Actions, ClientPackage, RunFileLogger, average_generator_states, init_samples, make_run_tag


class RpcgsServer(Server):
    """RPCGS federation server (no similarity matrix, routing, or surrogate aggregation).
    RPCGS 联邦服务器（不计算任务相似度矩阵，不执行路由，也不聚合本地代理模型）。

    Default YAML parameters / 默认参数:
        d_share_size: 50         # Shared Latin-hypercube reference points | 共享拉丁超立方参考点数
        collaborate: true        # false = No-collab. ablation | false 表示无协作消融
        debug_dir: out/rpcgs-debug
        debug_level: INFO
    """

    def __init__(self, **kwargs):
        super().__init__()
        self.d_share_size = int(kwargs.get("d_share_size", 50))
        # collaborate=True: equal-weight consensus generator + all elite centers
        # collaborate=False: No-collab. ablation (each client receives only its own center)
        # collaborate=True：等权平均共识生成器 + 转发全部精英中心；False：无协作消融（仅返回自身中心）
        self.collaborate = bool(kwargs.get("collaborate", True))
        self.debug_root = Path(kwargs.get("debug_dir", "out/rpcgs-debug"))
        self.debug_level = str(kwargs.get("debug_level", "INFO")).upper()
        self.run_tag = make_run_tag()
        self.session_dir = self.debug_root / self.run_tag
        self.file_logger = RunFileLogger(self.session_dir / "server.log", level=self.debug_level)
        self.clients_data = SyncDataManager()
        self.client_bounds: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self.d_share = None
        self.dim = None
        self.done_vers: set[int] = {-1}

    def handle_request(self, pkg: ClientPackage) -> Any:
        """Handle client init/update push and pull requests.
        处理客户端的初始化与每轮上传/下载请求。
        """
        if pkg.action == Actions.PUSH_INIT:
            data = pkg.data or {}
            self.dim = int(data["dim"])
            lb, ub = data["bound"]
            self.client_bounds[pkg.cid] = (np.asarray(lb, dtype=float), np.asarray(ub, dtype=float))
            self._create_d_share_if_ready()
            return "success"
        if pkg.action == Actions.PULL_INIT:
            if self.d_share is None:
                return None
            return {"d_share": self.d_share, "debug_dir": str(self.session_dir)}
        if pkg.action == Actions.PUSH_UPDATE:
            self.clients_data.update_src(pkg.cid, pkg.version, pkg)
            return "success"
        if pkg.action == Actions.PULL_UPDATE:
            return self.clients_data.get_res(pkg.cid, pkg.version)
        raise ValueError(f"Unknown action: {pkg.action}")

    def _create_d_share_if_ready(self):
        """Generate the shared reference set Z (50 LHS points over the union of client boxes) once.
        所有客户端注册完成后，一次性在各客户端盒约束并集上生成 50 个共享拉丁超立方参考点 Z。
        """
        if self.d_share is not None or self.num_clients <= 0 or len(self.client_bounds) < self.num_clients:
            return
        lbs, ubs = zip(*self.client_bounds.values())
        self.d_share = init_samples(lb=np.min(lbs, axis=0), ub=np.max(ubs, axis=0), dim=self.dim, size=self.d_share_size)

    @property
    def should_agg(self) -> bool:
        return (self.clients_data.num_clients == self.num_clients
                and self.clients_data.available_src_ver not in self.done_vers)

    def aggregate(self):
        """Perform round-t server aggregation (Eq. (10)):
        1) equal-weight average of all uploaded generator weights;
        2) unchanged forwarding of all clients' elite centers ordered by client ID.

        执行第 t 轮服务器聚合（式 (10)）：
        1) 对所有上传的生成器参数进行等权平均得到共识生成器；
        2) 按客户端 ID 升序原样转发所有客户端的精英中心。
        """
        if not self.should_agg:
            return
        version = self.clients_data.available_src_ver
        uploads = [self.clients_data.get_src(cid, version).data or {} for cid in self.sorted_ids]
        states = [u.get("generator") for u in uploads]
        shared = average_generator_states(states, np.full(len(states), 1.0 / len(states))) if self.collaborate else None
        centers = [dict(u["center"], cid=int(cid)) for cid, u in zip(self.sorted_ids, uploads) if u.get("center")]
        for cid in self.sorted_ids:
            mine = centers if self.collaborate else [c for c in centers if c["cid"] == int(cid)]
            self.clients_data.update_res(cid=cid, version=version, data={"generator": shared, "centers": mine})
        self.done_vers.add(version)
        self.file_logger.info(f"aggregate version={version} shared={'yes' if shared is not None else 'no'}")
