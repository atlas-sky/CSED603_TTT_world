"""(b) label 이 전혀 필요 없는 대리 objective.

같은 관측에 대해 서로 다른 augmentation 을 넣었을 때 예측 액션이 같아야 한다.
정답도 미래 관측도 필요 없어서 지연이 0 이고, forecasting head 가 없는
starVLA WM4A 계열에도 바로 걸 수 있다. 대신 신호가 약하다.
"""

from __future__ import annotations

import torch

from ttt.adapters.base import RolloutWindow
from ttt.objectives.base import TTTObjective, register_objective


@register_objective("action_consistency")
class ActionConsistency(TTTObjective):
    def __init__(self, adapter, n_views: int = 2):
        super().__init__(adapter)
        self.n_views = n_views

    def __call__(self, window: RolloutWindow) -> torch.Tensor | None:
        if len(window) == 0:
            return None
        # TODO(구현):
        #   predict_action() 은 @torch.inference_mode() 라 쓸 수 없다.
        #   grad 가 흐르는 경로로 액션을 n_views 번 뽑아 분산을 loss 로 삼는다.
        #   WM4A 라면 backbone -> wm_projector -> action_model.predict_action 을
        #   inference_mode 없이 직접 호출하는 얇은 함수를 어댑터에 하나 두는 게 낫다.
        raise NotImplementedError("ActionConsistency: grad 가 흐르는 액션 경로 미구현")
