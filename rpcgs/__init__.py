"""RPCGS: Robust Proposal Consensus and Guided Search for federated many-task expensive optimization.
RPCGS：面向联邦多任务昂贵黑盒优化的鲁棒提议共识与引导搜索算法包。
"""
from __future__ import annotations

try:
    from pyfmto.framework import AlgorithmData
except ImportError:  # Fallback for standalone / in-process demo without pyfmto | 无 pyfmto 时的独立回退接口
    from .framework import AlgorithmData

from .rpcgs_client import RpcgsClient
from .rpcgs_server import RpcgsServer


class RPCGS(AlgorithmData):
    """pyfmto algorithm entry point binding RpcgsClient and RpcgsServer.
    pyfmto 框架算法入口，绑定客户端 RpcgsClient 与服务器端 RpcgsServer。
    """
    client = RpcgsClient
    server = RpcgsServer


__all__ = ["RPCGS", "RpcgsClient", "RpcgsServer"]
