"""test time 에 label 없이 계산할 수 있는 objective 들.

★ 공통 제약 (실측으로 확인한 것)
   starVLA WM4A 6종과 LDA 의 predict_action() 은 전부 @torch.inference_mode() 다.
     third_party/starVLA/starVLA/model/framework/WM4A/*.py
     third_party/LDA-1B/lda/model/framework/QwenMMDiT.py
   LDA 의 video_gen() 도 마찬가지다 — 프레임워크 레벨은 @torch.inference_mode(),
   헤더 레벨(MMDiT_ActionHeader.video_gen)은 @torch.no_grad() 로 이중으로 막혀 있다.
   inference_mode 안에서 만들어진 텐서는 이후 autograd 에도 쓸 수 없다.
   따라서 어떤 objective 도 predict_action()/video_gen() 위에 얹을 수 없고,
   반드시 grad 가 살아있는 forward() 경로를 직접 타야 한다.
   (실측: job 739002, experiments/lda_smoke/RESULTS.md)

★ WAM 별 objective 가용성
   LDA-1B        : ✅ 실측 확인. 전 샘플 assigned_task="video_gen" 으로 forward() 하면
                   total_loss == obs_loss 만 남고 action_loss==0, grad 가 흐른다.
                   구현: ttt/adapters/lda.py: LdaAdapter.ttt_loss
   cosmos-policy : 비디오 확산 objective 내장 → worker 쪽에서 노출하면 사용 가능
   starVLA WM4A  : 없음. forward() 가 action_loss 만 반환하고
                   월드모델 백본의 생성 loss 는 upstream 이 TODO 로 비워둠
                   (world_model/Wan2.py:361) → 아래 (a) 나 (b) 를 직접 붙여야 한다
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable

import torch

from ttt.adapters.base import RolloutWindow

_OBJECTIVES: dict[str, Callable] = {}


def register_objective(name: str):
    def deco(cls):
        _OBJECTIVES[name] = cls
        return cls

    return deco


def build_objective(name: str, **kwargs) -> "TTTObjective":
    if name not in _OBJECTIVES:
        raise KeyError(f"unknown objective {name!r}. 등록된 것: {sorted(_OBJECTIVES)}")
    return _OBJECTIVES[name](**kwargs)


class TTTObjective(ABC):
    def __init__(self, adapter):
        self.adapter = adapter

    @abstractmethod
    def __call__(self, window: RolloutWindow) -> torch.Tensor | None:
        """supervision 이 부족하면 None."""
