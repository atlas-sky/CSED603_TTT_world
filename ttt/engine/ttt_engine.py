"""Test-Time Training 엔진. 모델을 모른다 — WamAdapter 만 안다."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import torch

from ttt.adapters.base import AdaptSpec, WamAdapter
from ttt.engine.buffer import RolloutBuffer

logger = logging.getLogger(__name__)

ResetPolicy = Literal["per_episode", "per_task", "never"]
Schedule = Literal["episode_start", "every_k_steps", "never"]


@dataclass
class TTTConfig:
    # 언제 적응하나
    schedule: Schedule = "every_k_steps"
    every_k: int = 1
    inner_steps: int = 1              # 한 번의 적응에서 gradient step 수

    # 무엇을 적응하나
    adapt: AdaptSpec = field(default_factory=AdaptSpec)

    # 어떻게 적응하나
    lr: float = 1e-5
    optimizer: Literal["sgd", "adamw"] = "sgd"   # adamw 는 상태가 커서 되돌리기 비용이 큼
    momentum: float = 0.0
    weight_decay: float = 0.0
    grad_clip: float | None = 1.0

    # 언제 되돌리나  ★ 이걸 never 로 두면 에피소드 간 drift 가 누적되어 평가가 오염된다
    reset: ResetPolicy = "per_episode"

    # 버퍼
    buffer_capacity: int = 16

    # 안전장치: loss 가 발산하면 그 에피소드의 적응을 포기하고 원본으로 되돌린다
    loss_blowup_factor: float = 10.0


class TTTEngine:
    def __init__(self, adapter: WamAdapter, cfg: TTTConfig):
        self.adapter = adapter
        self.cfg = cfg
        self.buffer = RolloutBuffer(cfg.buffer_capacity)

        self.local = adapter.supports_local_grad
        if self.local:
            self.params = adapter.adapt_parameters(cfg.adapt)
            n_elem = sum(p.numel() for p in self.params)
            logger.info(
                "[TTT] %s: scope=%s, %d tensors / %.2fM params 적응 대상",
                adapter.name, cfg.adapt.scope, len(self.params), n_elem / 1e6,
            )
            self.adapter.snapshot(cfg.adapt)  # 원본 보관 (되돌리기용)
            self._opt = self._build_optimizer()
        else:
            # 모델이 다른 프로세스에 있다. snapshot/restore/optimizer 는 원격이 관리한다.
            self.params, self._opt = [], None
            logger.info("[TTT] %s: out-of-process 어댑터 (원격에서 적응)", adapter.name)
        self._baseline_loss: float | None = None
        self._disabled_this_episode = False
        self.stats: list[dict] = []

    # ------------------------------------------------------------------ 훅
    def on_episode_start(self, episode_id: str | None = None) -> None:
        self.buffer.reset(episode_id)
        self._disabled_this_episode = False
        self._baseline_loss = None
        if self.cfg.reset == "per_episode":
            self.adapter.restore()
            if self.local:
                self._opt = self._build_optimizer()
        if self.cfg.schedule == "episode_start":
            pass  # 첫 관측이 들어와야 loss 를 만들 수 있으므로 step() 에서 처리

    def on_task_start(self, task_id: str | None = None) -> None:
        if self.cfg.reset == "per_task":
            self.adapter.restore()
            if self.local:
                self._opt = self._build_optimizer()

    def step(self, example: dict) -> np.ndarray:
        """관측 하나 -> (필요시 적응) -> 액션."""
        self.buffer.push_observation(example)

        if self._should_adapt():
            self._adapt()

        action = self.adapter.predict_action(example, self.buffer.window())
        self.buffer.push_action(action)
        return action

    def on_episode_end(self) -> None:
        if self.cfg.reset == "per_episode":
            self.adapter.restore()

    # -------------------------------------------------------------- 내부
    def _should_adapt(self) -> bool:
        if self._disabled_this_episode or self.cfg.schedule == "never":
            return False
        if self.cfg.schedule == "episode_start":
            return self.buffer._step == 0
        return self.buffer._step % max(1, self.cfg.every_k) == 0

    def _adapt(self) -> None:
        window = self.buffer.window()

        if not self.local:
            value = self.adapter.remote_adapt(window, inner_steps=self.cfg.inner_steps)
            if value is None:
                return
            if not np.isfinite(value) or (
                self._baseline_loss is not None and value > self._baseline_loss * self.cfg.loss_blowup_factor
            ):
                logger.warning("[TTT] 원격 loss 발산 -> 이 에피소드 적응 중단")
                self._abort_episode()
                return
            self._baseline_loss = self._baseline_loss if self._baseline_loss is not None else value
            self.stats.append({"step": window.step, "loss": value})
            return

        for _ in range(self.cfg.inner_steps):
            loss = self.adapter.ttt_loss(window)
            if loss is None:
                return                      # supervision 아직 부족 (정상)
            if not torch.isfinite(loss):
                logger.warning("[TTT] non-finite loss -> 이 에피소드 적응 중단")
                self._abort_episode()
                return

            value = float(loss.detach())
            if self._baseline_loss is None:
                self._baseline_loss = value
            elif value > self._baseline_loss * self.cfg.loss_blowup_factor:
                logger.warning(
                    "[TTT] loss 발산 (%.4f -> %.4f) -> 이 에피소드 적응 중단", self._baseline_loss, value
                )
                self._abort_episode()
                return

            self._opt.zero_grad(set_to_none=True)
            loss.backward()
            if self.cfg.grad_clip:
                torch.nn.utils.clip_grad_norm_(self.params, self.cfg.grad_clip)
            self._opt.step()
            self.stats.append({"step": window.step, "loss": value})

    def _abort_episode(self) -> None:
        self.adapter.restore()
        if self.local:
            self._opt = self._build_optimizer()
        self._disabled_this_episode = True

    def _build_optimizer(self) -> torch.optim.Optimizer:
        if self.cfg.optimizer == "adamw":
            return torch.optim.AdamW(self.params, lr=self.cfg.lr, weight_decay=self.cfg.weight_decay)
        return torch.optim.SGD(
            self.params, lr=self.cfg.lr, momentum=self.cfg.momentum, weight_decay=self.cfg.weight_decay
        )
