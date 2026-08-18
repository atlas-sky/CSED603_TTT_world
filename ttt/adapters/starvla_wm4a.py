"""starVLA 의 WM4A 계열(WanPI/OFT/GR00T, CosmoPredict2PI/OFT/GR00T) 어댑터.

★ 반드시 알고 있어야 할 제약
   WM4A 프레임워크 6종은 forward() 가 {"action_loss"} 하나만 반환한다.
   월드모델 백본은 hidden state 추출기로만 쓰이고, 생성/재구성 loss 는
   upstream 이 TODO 로 비워 뒀다:

       third_party/starVLA/starVLA/model/modules/world_model/Wan2.py:361
       self.loss = loss  # TODO ... image reconstruction or other auxiliary objectives

   즉 이 계열은 '공짜 test-time objective' 가 없다. TTT 를 걸려면 둘 중 하나:
     (a) forecasting head 를 ttt/objectives 쪽에서 새로 얹는다 (백본은 동결)
     (b) label 이 필요 없는 대리 objective 를 쓴다 (action consistency / entropy 등)
   기본값은 (b) 로 두고, (a) 는 실험적으로 붙인다.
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

_STARVLA_ROOT = Path(__file__).resolve().parents[2] / "third_party" / "starVLA"


def _ensure_importable() -> None:
    if str(_STARVLA_ROOT) not in sys.path:
        sys.path.insert(0, str(_STARVLA_ROOT))


@register("starvla_wm4a")
class StarVLAWm4aAdapter(WamAdapter):
    """in-process. starVLA 와 같은 env(torch 2.6 / transformers 4.57 / numpy 1.26)에서 돈다."""

    def __init__(
        self,
        checkpoint: str,
        config_overrides: list[str] | None = None,
        device: str = "cuda",
        objective: str = "action_consistency",
    ):
        _ensure_importable()
        from starVLA.model.framework.base_framework import baseframework  # noqa: E402

        self.model = baseframework.from_pretrained(checkpoint, config_overrides=config_overrides)
        self.model.to(device).eval()
        self.device = device
        self.objective_name = objective
        self._objective = None  # lazy

    # -------------------------------------------------------------- 추론
    def predict_action(self, example: dict, window: RolloutWindow | None = None) -> np.ndarray:
        out = self.model.predict_action([example])  # WM4A 는 obs_horizon=1 이라 window 불필요
        return out["normalized_actions"][0]

    # ---------------------------------------------------------------- TTT
    def ttt_loss(self, window: RolloutWindow) -> torch.Tensor | None:
        if self._objective is None:
            from ttt.objectives import build_objective

            self._objective = build_objective(self.objective_name, adapter=self)
        return self._objective(window)

    def adapt_parameters(self, spec: AdaptSpec) -> list[nn.Parameter]:
        return select_parameters(self.model, spec)

    def unnorm_key(self) -> str | None:
        return getattr(self.model, "norm_stats", None) and next(iter(self.model.norm_stats), None)
