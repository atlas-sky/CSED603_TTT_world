"""LDA-1B 어댑터.

세 WAM 중 TTT 준비도가 가장 높다. QwenMMDiT.forward() 가
    {"loss", "action_loss", "dynamics_loss"}
를 반환하고, 헤더가 latent forecasting 경로를 직접 노출한다:
    lda/model/modules/action_model/MMDiT_ActionHeader.py
        encode_future_img() / get_next_obs_tokens() / video_gen()

dynamics_loss(=obs_loss) 는 DINOv3 latent 공간에서의 미래 관측 예측 MSE 이고
action label 이 필요 없다. 따라서 test time 에 그대로 쓸 수 있다 —
단, 정답이 '다음 실제 관측' 이므로 한 스텝 지연된다(RolloutWindow 참조).

주의: LDA 는 starVLA 하드포크라 패키지명이 lda 다. starVLA 와 클래스 이름이
겹치므로 두 어댑터를 한 프로세스에 동시에 올리지 말 것 (sys.path 충돌).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from ttt.adapters.base import AdaptSpec, RolloutWindow, WamAdapter
from ttt.adapters.registry import register
from ttt.engine.param_selection import select_parameters

_LDA_ROOT = Path(__file__).resolve().parents[2] / "third_party" / "LDA-1B"


@register("lda")
class LdaAdapter(WamAdapter):
    def __init__(
        self,
        checkpoint: str,
        config_overrides: list[str] | None = None,
        device: str = "cuda",
        future_obs_lag: int = 1,
    ):
        if str(_LDA_ROOT) not in sys.path:
            sys.path.insert(0, str(_LDA_ROOT))
        from lda.model.framework.base_framework import baseframework  # noqa: E402

        self.model = baseframework.from_pretrained(checkpoint, config_overrides=config_overrides)
        self.model.to(device).eval()
        self.device = device
        self.future_obs_lag = future_obs_lag

    def predict_action(self, example: dict) -> np.ndarray:
        out = self.model.predict_action([example])
        return out["normalized_actions"][0]

    def ttt_loss(self, window: RolloutWindow) -> torch.Tensor | None:
        """latent dynamics loss 를 test time objective 로 재사용한다.

        window 의 (o_{t-lag}, a_{t-lag}, o_t) 로 batch 를 만들어
        forward() 의 dynamics_loss 만 뽑아 쓴다. action label 은 쓰지 않는다.
        """
        lag = self.future_obs_lag
        if len(window) <= lag or len(window.actions_taken) < lag:
            return None  # supervision 아직 없음

        # TODO(구현): window -> LDA batch 변환.
        #   1) lda/model/framework/QwenMMDiT.py:76 forward 의 batch 스키마 확인
        #   2) next_obs 자리에 window.examples[-1] 의 image 를 넣고
        #      현재 obs 자리에 window.examples[-1-lag] 를 넣는다
        #   3) task 를 forward-dynamics / video-gen 으로 강제해서
        #      policy_act_loss 가 섞이지 않게 한다 (action label 이 없으므로)
        #   4) 반환 dict 에서 "dynamics_loss" 가 아니라 grad 가 살아있는
        #      total loss 경로를 써야 한다 — forward() 는 dynamics_loss 를
        #      .detach() 해서 돌려주므로 그대로 쓰면 gradient 가 흐르지 않는다.
        #      (MMDiT_ActionHeader.py:838-840 확인)
        raise NotImplementedError(
            "LdaAdapter.ttt_loss: window->batch 변환 미구현. 위 TODO 참고."
        )

    def adapt_parameters(self, spec: AdaptSpec) -> list[nn.Parameter]:
        return select_parameters(self.model, spec)
