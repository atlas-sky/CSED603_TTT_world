"""벤치마크 롤아웃 + TTT 훅. 환경(env)과 어댑터 모두에 대해 중립적이다.

벤치마크 구현은 third_party/starVLA/examples/simBenchmarks/* 를 그대로 쓰고,
여기서는 '에피소드 경계' 와 '스텝' 만 엔진에 알려준다.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Iterable

from ttt.engine import TTTEngine

logger = logging.getLogger(__name__)


def run_episode(engine: TTTEngine, env: Any, obs_to_example: Callable[[Any], dict],
                max_steps: int = 600, episode_id: str | None = None) -> dict:
    engine.on_episode_start(episode_id)
    obs, done, steps, success = env.reset(), False, 0, False

    while not done and steps < max_steps:
        action = engine.step(obs_to_example(obs))
        obs, _, done, info = env.step(action)
        success = bool(info.get("success", success)) if isinstance(info, dict) else success
        steps += 1

    engine.on_episode_end()
    return {"episode_id": episode_id, "steps": steps, "success": success,
            "ttt_losses": [s["loss"] for s in engine.stats]}


def run_suite(engine: TTTEngine, episodes: Iterable[tuple[str, Any]],
              obs_to_example: Callable[[Any], dict], **kw) -> list[dict]:
    results = []
    for ep_id, env in episodes:
        results.append(run_episode(engine, env, obs_to_example, episode_id=ep_id, **kw))
        logger.info("[%s] success=%s steps=%d", ep_id, results[-1]["success"], results[-1]["steps"])
    return results
