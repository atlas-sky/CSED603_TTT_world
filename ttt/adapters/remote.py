"""격리된 env 에서 도는 WAM 을 위한 클라이언트 어댑터."""

from __future__ import annotations

import numpy as np
import torch.nn as nn

from ttt.adapters.base import AdaptSpec, RolloutWindow, WamAdapter
from ttt.serve import protocol as P


class RemoteAdapter(WamAdapter):
    """모델은 다른 프로세스(다른 conda env / docker)에 있다.

    torch.Tensor 가 경계를 못 넘으므로 gradient 를 쓰는 일은 전부 원격에서 한다.
    """

    supports_local_grad = False

    def __init__(self, host: str = "127.0.0.1", port: int = P.DEFAULT_PORT, timeout_ms: int = 120_000):
        import zmq

        self._ctx = zmq.Context.instance()
        self._sock = self._ctx.socket(zmq.REQ)
        self._sock.setsockopt(zmq.RCVTIMEO, timeout_ms)
        self._sock.setsockopt(zmq.LINGER, 0)
        self._sock.connect(f"tcp://{host}:{port}")
        self._call(P.PING)  # 연결 확인 (worker 가 안 떠 있으면 여기서 바로 죽는다)

    def _call(self, method: str, **kwargs):
        self._sock.send(P.encode({"method": method, "kwargs": kwargs}))
        reply = P.decode(self._sock.recv())
        if reply.get("error"):
            raise RuntimeError(f"[remote:{self.name}] {reply['error']}")
        return reply.get("result")

    def predict_action(self, example: dict, window: RolloutWindow | None = None) -> np.ndarray:
        return self._call(P.PREDICT, example=example, window=window)

    def remote_adapt(self, window: RolloutWindow, inner_steps: int = 1) -> float | None:
        return self._call(P.ADAPT, window=window, inner_steps=inner_steps)

    def ttt_loss(self, window: RolloutWindow):
        raise RuntimeError("원격 어댑터는 ttt_loss 대신 remote_adapt 를 쓴다.")

    def adapt_parameters(self, spec: AdaptSpec) -> list[nn.Parameter]:
        raise RuntimeError("원격 어댑터의 파라미터 선택은 worker 쪽 설정으로 한다.")

    def snapshot(self, spec: AdaptSpec) -> None:
        self._call(P.SNAPSHOT)

    def restore(self) -> None:
        self._call(P.RESTORE)

    def close(self) -> None:
        self._sock.close()
