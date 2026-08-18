"""엔진의 모델 무관 부분을 WAM 없이 검증한다.

여기서 잡고 싶은 버그는 딱 두 종류다:
  1. 에피소드 경계에서 파라미터가 원복되지 않아 적응이 누적되는 것 (평가 오염)
  2. loss 발산 시 모델이 망가진 채로 롤아웃이 계속되는 것
"""

import numpy as np
import pytest
import torch
import torch.nn as nn

from ttt.adapters.base import AdaptSpec, RolloutWindow, WamAdapter
from ttt.engine import TTTConfig, TTTEngine
from ttt.engine.param_selection import select_parameters


class _Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(4)
        self.fc = nn.Linear(4, 2)

    def forward(self, x):
        return self.fc(self.norm(x))


# LayerNorm 은 입력 분산이 0 이면 weight gradient 가 0 이 된다.
# 더미가 그 함정에 빠지면 엔진 버그로 오인하게 되므로 비상수 입력을 쓴다.
_X = torch.tensor([[-1.0, 0.5, 2.0, -0.25]])


class DummyAdapter(WamAdapter):
    name = "dummy"

    def __init__(self, blow_up=False):
        self.model = _Tiny()
        self.blow_up = blow_up
        self.target = torch.zeros(1, 2)
        self._calls = 0

    def predict_action(self, example, window=None):
        with torch.no_grad():
            return self.model(_X).numpy()[0]

    def ttt_loss(self, window):
        if len(window) < 2:
            return None            # supervision 부족 -> 엔진이 스킵해야 함
        self._calls += 1
        out = self.model(_X)
        loss = ((out - self.target) ** 2).mean()
        return loss * (1e6 if self.blow_up and self._calls > 1 else 1.0)

    def adapt_parameters(self, spec):
        return select_parameters(self.model, spec)


def _run(engine, n=6):
    for i in range(n):
        engine.step({"image": None, "lang": "x", "state": np.zeros(4)})


def test_norm_scope_selects_only_layernorm():
    a = DummyAdapter()
    params = a.adapt_parameters(AdaptSpec(scope="norm"))
    assert len(params) == 2                                   # LayerNorm weight + bias
    assert all(p.requires_grad for p in params)
    assert not a.model.fc.weight.requires_grad                # 나머지는 동결


def test_adaptation_actually_moves_params_and_lowers_loss():
    a = DummyAdapter()
    e = TTTEngine(a, TTTConfig(lr=0.1, every_k=1, reset="never"))
    before = a.model.norm.weight.detach().clone()
    _run(e, 8)
    assert len(e.stats) > 0, "적응이 한 번도 일어나지 않았다"
    assert not torch.allclose(before, a.model.norm.weight), "파라미터가 안 움직였다"
    assert e.stats[-1]["loss"] < e.stats[0]["loss"], "loss 가 안 줄었다"


def test_per_episode_reset_reverts_parameters():
    """이게 깨지면 에피소드 간 drift 로 평가 전체가 오염된다."""
    a = DummyAdapter()
    e = TTTEngine(a, TTTConfig(lr=0.1, every_k=1, reset="per_episode"))
    original = a.model.norm.weight.detach().clone()

    e.on_episode_start("ep0")
    _run(e, 8)
    assert not torch.allclose(original, a.model.norm.weight)  # 에피소드 중에는 움직임
    e.on_episode_end()

    assert torch.allclose(original, a.model.norm.weight), "에피소드 종료 후 원복 실패"


def test_blowup_guard_aborts_and_restores():
    a = DummyAdapter(blow_up=True)
    e = TTTEngine(a, TTTConfig(lr=0.1, every_k=1, reset="per_episode", loss_blowup_factor=10.0))
    original = a.model.norm.weight.detach().clone()
    e.on_episode_start("ep0")
    _run(e, 8)
    assert e._disabled_this_episode, "발산을 감지하지 못했다"
    assert torch.allclose(original, a.model.norm.weight), "발산 후 원복 실패"


def test_buffer_does_not_leak_across_episodes():
    a = DummyAdapter()
    e = TTTEngine(a, TTTConfig(lr=0.0, every_k=1))
    e.on_episode_start("ep0"); _run(e, 5)
    e.on_episode_start("ep1")
    assert len(e.buffer) == 0 and e.buffer.episode_id == "ep1"


def test_empty_scope_fails_loudly():
    a = DummyAdapter()
    with pytest.raises(RuntimeError, match="0개"):
        a.adapt_parameters(AdaptSpec(scope="lora"))          # LoRA 안 붙은 모델
