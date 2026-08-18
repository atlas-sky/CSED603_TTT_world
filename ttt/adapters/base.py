"""모든 WAM 이 TTT 엔진에 대해 만족해야 하는 최소 계약.

이 파일이 이 레포에서 가장 중요한 설계 산출물이다. 여기가 좁을수록
새 WAM 을 붙이는 비용이 낮아진다.
"""

from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Iterable, Literal, Sequence

import numpy as np
import torch
import torch.nn as nn


ParamScope = Literal["norm", "lora", "action_head", "backbone_last_n", "full"]


@dataclass
class AdaptSpec:
    """test time 에 '무엇을' 업데이트할지.

    full 은 1B 급 모델에서 사실상 불가능하다(옵티마이저 상태 + 에피소드마다
    되돌리기 비용). norm / lora 가 현실적인 기본값이다.
    """

    scope: ParamScope = "norm"
    backbone_last_n: int = 0          # scope="backbone_last_n" 일 때만 사용
    include_patterns: Sequence[str] = field(default_factory=tuple)
    exclude_patterns: Sequence[str] = field(default_factory=tuple)


@dataclass
class RolloutWindow:
    """TTT loss 를 계산하기 위해 엔진이 들고 있는 최근 관측/행동 구간.

    중요: WAM 의 self-supervised objective 는 '다음 관측' 을 정답으로 쓴다.
    따라서 시점 t 에서 계산 가능한 loss 는 t-k 시점의 예측에 대한 것이다
    (한 스텝 이상 지연된다). 엔진은 이 지연을 window 로 표현하고,
    supervision 이 아직 부족하면 adapter 가 None 을 돌려주면 된다.
    """

    examples: list[dict]              # starVLA raw example dict 의 시계열
    actions_taken: list[np.ndarray]   # 실제로 환경에 보낸 액션
    step: int                         # 에피소드 내 현재 스텝
    episode_id: str | None = None

    def __len__(self) -> int:
        return len(self.examples)


class WamAdapter(ABC):
    """하나의 WAM 을 TTT 엔진이 다룰 수 있는 형태로 감싼다."""

    name: str = "unnamed"

    #: False 면 모델이 다른 프로세스에 있다는 뜻. torch.Tensor 는 프로세스 경계를
    #: 넘지 못하므로 엔진은 ttt_loss/backward/step 대신 remote_adapt() 를 부른다.
    #: cosmos-policy 처럼 env 가 충돌해서 격리해야만 하는 WAM 용.
    supports_local_grad: bool = True

    # ------------------------------------------------------------------ 추론
    @abstractmethod
    def predict_action(self, example: dict, window: "RolloutWindow | None" = None) -> np.ndarray:
        """정규화 해제된 액션 청크를 반환. (T, action_dim)

        window 는 현재 관측을 포함한 최근 구간이다. obs_horizon > 1 인 모델
        (예: LDA-robocasa 는 obs_horizon=2)은 예측에도 히스토리 프레임이
        필요하므로 example 하나만으로는 부족하다 — 그래서 window 를 함께 넘긴다.
        히스토리가 필요 없는 모델은 무시하면 된다.
        """

    # ---------------------------------------------------------------- TTT
    @abstractmethod
    def ttt_loss(self, window: RolloutWindow) -> torch.Tensor | None:
        """label 없이 계산되는 self-supervised loss.

        supervision 이 아직 모이지 않았으면 None 을 반환한다(엔진이 스킵).
        gradient 가 흘러야 하므로 no_grad / inference_mode 안에서 부르면 안 된다.
        """

    @abstractmethod
    def adapt_parameters(self, spec: AdaptSpec) -> list[nn.Parameter]:
        """spec 이 지정한 범위의 파라미터를 반환하고, 그것만 requires_grad=True 로 만든다."""

    # ------------------------------------------------------- 에피소드 경계
    # TTT 구현에서 가장 흔한 버그: 에피소드마다 파라미터를 건드려 놓고 되돌리지 않아
    # 적응 효과가 에피소드를 넘어 누적되고, 평가가 오염된다.
    # 기본 구현은 '적응 대상 파라미터만' 복사하므로 norm/lora scope 에서는 저렴하다.

    def snapshot(self, spec: AdaptSpec) -> None:
        params = self.adapt_parameters(spec)
        self._snapshot = [p.detach().clone() for p in params]
        self._snapshot_refs = params

    def restore(self) -> None:
        if getattr(self, "_snapshot", None) is None:
            return
        with torch.no_grad():
            for p, saved in zip(self._snapshot_refs, self._snapshot):
                p.copy_(saved)

    def remote_adapt(self, window: RolloutWindow, inner_steps: int = 1) -> float | None:
        """supports_local_grad=False 인 어댑터만 구현.

        loss 계산 + backward + optimizer.step 을 전부 원격에서 수행하고
        loss 값(float)만 돌려준다. supervision 이 부족하면 None.
        """
        raise NotImplementedError

    # ------------------------------------------------------------- 부가정보
    def unnorm_key(self) -> str | None:
        return None

    def close(self) -> None:
        """원격 어댑터 등 자원 정리."""
