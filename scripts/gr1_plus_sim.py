"""LDA 의 simulation_env 를 GR1-Plus 평가용으로 부르는 얇은 진입점.

simulation_env.py 의 CLI 로는 비디오 끄기(None)와 비디오 압축률(crf)을 줄 수 없어서
SimulationConfig 를 직접 만든다. --video-dir 를 안 주면 비디오 없이, 주면 crf 로 저장한다
(기본 crf 22 는 에피소드당 ~6MB -> 1,920 에피소드 ~12GB 라 28 로 낮춰 쓴다).
LDA 레포 루트에서 실행한다:

    cd third_party/LDA-1B && PYTHONPATH=$LDA:$REPO python $REPO/scripts/gr1_plus_sim.py \
        --env-name ttt.envs.gr1_plus:gr1_plus/<TASK>_..._Env__camera --port 6150 --n-episodes 10 --ckpt <pt>
"""

from __future__ import annotations

import argparse

from examples.Robocasa_tabletop.eval_files.model2robocasa_interface_with_history import PolicyWarper
import numpy as np
from examples.Robocasa_tabletop.eval_files.simulation_env import (
    MultiStepConfig, SimulationConfig, SimulationInferenceEnv, VideoConfig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env-name", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--n-episodes", type=int, required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--max-episode-steps", type=int, default=720)   # robolab_eval_one_task.sh 와 같은 값
    ap.add_argument("--n-action-steps", type=int, default=12)
    ap.add_argument("--video-dir", default=None)
    ap.add_argument("--video-crf", type=int, default=28)
    args = ap.parse_args()

    model = PolicyWarper(policy_ckpt_path=args.ckpt, host="127.0.0.1", port=args.port,
                         image_size=[224, 224], n_action_steps=args.n_action_steps)
    # run_evaluation() 과 같은 구성이되 VideoConfig 의 crf 만 바꾼다
    config = SimulationConfig(
        env_name=args.env_name, n_episodes=args.n_episodes, n_envs=1,
        video=VideoConfig(video_dir=args.video_dir, crf=args.video_crf),
        multistep=MultiStepConfig(n_action_steps=args.n_action_steps, max_episode_steps=args.max_episode_steps))
    results = SimulationInferenceEnv(model=model).run_simulation(config)
    print(f"Results for {args.env_name}:")
    print(f"Success rate: {np.mean(results[1]):.2f}")


if __name__ == "__main__":
    main()
