"""cosmos-policy 어댑터.

env 가 절대 안 섞인다:
    starVLA / LDA : torch 2.6.0, torchvision 0.21.0, transformers 4.57.0, numpy 1.26.4
    cosmos-policy : torch 2.7.0 또는 2.9.0 (cu128/cu130), numpy>=2.0 override, uv + docker

따라서 항상 out-of-process 로 쓴다. 먼저 cosmos 쪽 env 에서 worker 를 띄운 뒤
이 어댑터로 붙는다:

    # cosmos-policy env / docker 안에서
    python -m ttt.serve.worker --adapter cosmos_policy_local --checkpoint <ckpt> --port 5599

cosmos-policy 는 비디오 확산 모델을 policy 로 파인튜닝한 것이라
미래 프레임 예측 objective 를 원래부터 갖고 있다 — WM4A 계열과 달리
test-time objective 를 새로 만들 필요가 없다. worker 쪽에서 그 loss 를 노출하면 된다.
"""

from __future__ import annotations

from ttt.adapters.registry import register
from ttt.adapters.remote import RemoteAdapter
from ttt.serve import protocol as P


@register("cosmos_policy")
class CosmosPolicyAdapter(RemoteAdapter):
    def __init__(self, host: str = "127.0.0.1", port: int = P.DEFAULT_PORT, timeout_ms: int = 120_000):
        super().__init__(host=host, port=port, timeout_ms=timeout_ms)
