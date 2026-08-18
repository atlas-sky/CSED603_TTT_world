"""ttt/ 와 격리 env 의 worker 사이 RPC. 단일 머신 전제라 zmq REQ/REP + pickle 로 충분하다.

starVLA 의 deployment/model_server 는 '액션만' 돌려주는 policy server 라
TTT 에는 부족하다 — 적응 루프가 모델과 같은 프로세스에 있어야 하므로
worker 가 predict / adapt / snapshot / restore 를 전부 서비스한다.
"""

from __future__ import annotations

import pickle
from typing import Any

DEFAULT_PORT = 5599

# --- 메서드 이름 ---
PREDICT = "predict_action"
ADAPT = "remote_adapt"
SNAPSHOT = "snapshot"
RESTORE = "restore"
PING = "ping"


def encode(obj: Any) -> bytes:
    return pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)


def decode(buf: bytes) -> Any:
    return pickle.loads(buf)
