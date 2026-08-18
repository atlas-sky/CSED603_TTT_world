"""(a) 미래 latent 예측 objective.

WAM 에 가장 자연스러운 test-time objective. 정답이 '다음 실제 관측' 이므로
label 이 필요 없다. 대신 한 스텝 이상 지연된다.

LDA 는 이 경로가 이미 있으므로 LdaAdapter.ttt_loss 가 직접 쓴다.
starVLA WM4A 는 없으므로, 백본은 동결한 채 가벼운 forecasting head 를
여기서 새로 얹는 방식이 된다(head 만 test time 에 학습하면 발산 위험도 낮다).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ttt.adapters.base import RolloutWindow
from ttt.objectives.base import TTTObjective, register_objective


@register_objective("latent_forecast")
class LatentForecast(TTTObjective):
    def __init__(self, adapter, lag: int = 1, hidden_dim: int | None = None):
        super().__init__(adapter)
        self.lag = lag
        self.head: nn.Module | None = None   # lazy: 백본 hidden dim 을 봐야 만들 수 있다
        self.hidden_dim = hidden_dim

    def __call__(self, window: RolloutWindow) -> torch.Tensor | None:
        if len(window) <= self.lag:
            return None
        # TODO(구현):
        #   1) window.examples[-1-lag] 로 백본 hidden state 를 뽑는다.
        #      WM4A 는 forward() 안에서 hook 으로 hidden 을 모으므로
        #      (_register_all_hooks / _capture_all_hook, 예: WM4A/WanPI.py:141)
        #      그 경로를 재사용하되 inference_mode 를 타지 않도록 주의한다.
        #   2) window.examples[-1] 의 latent 를 target 으로 삼는다 (no_grad).
        #   3) self.head(hidden_t) 와 target 의 MSE.
        raise NotImplementedError("LatentForecast: WM4A hidden-state 경로 연결 미구현")
