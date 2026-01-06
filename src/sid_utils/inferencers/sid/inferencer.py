from __future__ import annotations

import logging
from typing import List

import grpc
import numpy as np

from sid_utils.protos.sid import engine_pb2 as pb
from sid_utils.protos.sid import engine_pb2_grpc as pb_grpc

logger = logging.getLogger(__name__)


class Inferencer:
    """
    说话人识别 (Speaker Identification) 推理器，封装 gRPC 调用。
    """

    def __init__(
        self,
        grpc_server_address: str,
        vad_alg: str = "",
        sid_alg: str = "",
        l2_normalize: bool = True,
    ):
        """
        初始化推理器。

        :param grpc_server_address: gRPC 服务器地址 (host:port)
        :param vad_alg: VAD 算法名称
        :param sid_alg: SID 算法名称
        :param l2_normalize: 是否对输出特征向量进行 L2 归一化，默认开启
        """
        self.target = grpc_server_address
        self.vad_alg = vad_alg
        self.sid_alg = sid_alg
        self.l2_normalize = l2_normalize
        self.channel = grpc.insecure_channel(grpc_server_address)
        self.stub = pb_grpc.EngineStub(self.channel)

    def feature(self, audio: np.ndarray) -> np.ndarray:
        """
        提取说话人特征向量。

        :param audio: 音频数据，float32 格式，[-1.0, 1.0] 范围
        :return: 特征向量 (numpy array)
        """
        if audio.dtype == np.float32:
            # 将 float32 音频转换为 int16 PCM
            audio = (audio * 32767).astype(np.int16)
        pcm_bytes = audio.tobytes()

        request = pb.FeatRequest(
            vadAlg=self.vad_alg,
            sidAlg=self.sid_alg,
            pcm=pcm_bytes,
        )

        try:
            response = self.stub.Feature(request)
            # 将 bytes 转换回 float32 numpy array
            feat = np.frombuffer(response.feat, dtype=np.float32)
            # 如果开启 L2 归一化，则进行归一化
            if self.l2_normalize:
                norm = np.linalg.norm(feat)
                if norm > 0:
                    feat = feat / norm
            return feat
        except grpc.RpcError as e:
            logger.error(
                f"gRPC Feature call failed: code={e.code()} details={e.details()}"
            )
            raise

    def close(self):
        """关闭 gRPC 通道。"""
        if hasattr(self, "channel"):
            self.channel.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
