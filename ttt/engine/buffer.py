"""롤아웃 버퍼. WAM 의 self-supervised loss 는 '다음 관측' 이 정답이므로
과거 구간을 들고 있어야 test time 에 label 없이 loss 를 만들 수 있다."""

from __future__ import annotations

from collections import deque

import numpy as np

from ttt.adapters.base import RolloutWindow


class RolloutBuffer:
    def __init__(self, capacity: int = 16):
        self.capacity = capacity
        self._examples: deque[dict] = deque(maxlen=capacity)
        self._actions: deque[np.ndarray] = deque(maxlen=capacity)
        self._step = 0
        self.episode_id: str | None = None

    def reset(self, episode_id: str | None = None) -> None:
        """에피소드 경계. 이전 에피소드의 관측이 loss 에 새면 안 된다."""
        self._examples.clear()
        self._actions.clear()
        self._step = 0
        self.episode_id = episode_id

    def push_observation(self, example: dict) -> None:
        self._examples.append(example)

    def push_action(self, action: np.ndarray) -> None:
        self._actions.append(np.asarray(action))
        self._step += 1

    def window(self) -> RolloutWindow:
        return RolloutWindow(
            examples=list(self._examples),
            actions_taken=list(self._actions),
            step=self._step,
            episode_id=self.episode_id,
        )

    def __len__(self) -> int:
        return len(self._examples)
