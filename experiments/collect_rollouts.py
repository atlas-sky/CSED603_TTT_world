"""frozen LDA 로 RoboCasa-GR1 rollout 을 돌리며, 정책이 받은 입력과 실제로 실행한 행동을 전부 기록한다.
experiments/replay_ttt.py --rollouts 가 이 기록을 데모 대신 재생한다.

R1 평가(simulation_env.py)와 같은 env 생성 함수 · wrapper · PolicyWarper · 정책 서버를 쓴다. 다른 점은 둘:
  - n_action_steps=16: 예측한 16개를 전부 실행한다. 그래서 다음 쿼리의 현재 프레임이 곧 o_{t+16} 이고,
    LDA 가 학습한 미래 관측 위치(future_obs_index=16)와 맞는다. (R1 평가는 12개만 실행)
  - vector env 없이 wrapper 하나를 직접 돌리며 에피소드마다 env.reset(seed) 를 부른다.
    gymnasium 1.x 의 next-step autoreset 때문에 에피소드 경계가 흐려지지 않게 하려는 것이다.

에피소드 하나 = <out>/<task>/ep{i:03d}.npz (K = 쿼리 수)
  curr    (K+1, 256, 256, 3) uint8  쿼리 k 의 현재 프레임 o_{16k}. 마지막 하나는 마지막 청크를 실행한 뒤의 프레임
  hist    (K, 256, 256, 3)   uint8  쿼리 k 의 과거 프레임 o_{16k-5} (에피소드 앞쪽은 첫 프레임 반복, wrapper 가 채운다)
  state   (K, 2, 29)                [o_{16k-5}, o_{16k}] 시점의 상태, 키 순서 left_arm, right_arm, left_hand, right_hand, waist
  action  (K, 16, 29)               실행한 행동 (PolicyWarper 가 clip + unnormalize 한 값, env 에 들어간 그대로)
  n_exec  (K,)                      청크에서 실제로 실행된 스텝 수. env 가 중간에 done 이면 16 보다 작다
  success (K,)                      청크 안에서 success 가 떴는지
  lang, seed

  (robocasa-gr1 env, 정책 서버가 떠 있어야 한다 — scripts/collect_rollouts.sh 가 둘 다 띄운다)
  python experiments/collect_rollouts.py --task PnPCanToDrawerClose --episodes 0:4 --port 5800 --out results/rollouts/r16

--shift camera 이면 정책이 받는 화면(과 기록)에 오프라인 실험과 같은 카메라 이동을 건다 (ttt.envs.view_shift).

--gr1-plus <selector> 이면 gr1_unified 대신 GR1-Plus 섭동 env(ttt.envs.gr1_plus, 예: camera, noise_L3, clean)를 쓴다.
이때 에피소드 번호 i 는 seed 가 아니라 그 selector 의 i 번째 변형이고, 장면 seed · 섭동 값은 변형 목록
(datasets/seungjoo/robocasa_gr1_plus*/variants.jsonl)이 정한다. episode_key 는 변형 id 라서 frozen 과 TTT 가
같은 변형 · 같은 첫 행동에서 출발한다. 성공 여부는 GR1_PLUS_EPISODE_LOG 에도 남는다 (eval_gr1_plus 와 같은 형식).
쿼리마다 episode_start / episode_key 를 함께 보낸다. LDA 서버는 무시하고, experiments/ttt_policy_server.py 는
이것으로 에피소드마다 가중치를 되돌리고 난수를 맞춘다.
"""

import argparse
import os
import time
from pathlib import Path

import numpy as np

from examples.Robocasa_tabletop.eval_files.model2robocasa_interface_with_history import PolicyWarper
from examples.Robocasa_tabletop.eval_files.simulation_env import (
    MultiStepConfig,
    SimulationConfig,
    VideoConfig,
    _create_single_env,
)

from ttt.envs.view_shift import SHIFTS, apply_shift

KEYS = ("left_arm", "right_arm", "left_hand", "right_hand", "waist")   # PolicyWarper 의 행동 분할 순서
VIEW = "video.ego_view_bg_crop_pad_res256_freq20"                       # SimulationInferenceEnv.get_action 이 쓰는 뷰
H = 16


class EpisodeClient:
    """PolicyWarper 의 websocket 클라이언트를 감싸 에피소드 첫 쿼리에 episode_start / episode_key 를 싣는다."""

    def __init__(self, client):
        self.client, self.key, self.start = client, "", False

    def begin(self, key: str):
        self.key, self.start = key, True

    def predict_action(self, request: dict) -> dict:
        request = {**request, "episode_start": self.start, "episode_key": self.key}
        self.start = False
        return self.client.predict_action(request)


def run_episode(env, policy, seed: int, max_queries: int, shift: str, key: str) -> dict:
    # reset(seed) 는 np.random 만 맞추고, 장면 배치는 robosuite 가 env 를 만들 때 seed 없이 만든 self.rng 를 쓴다.
    # 그대로면 프로세스마다 같은 seed 에서 다른 장면이 나온다 — frozen 과 TTT 를 같은 장면으로 짝짓기 위해 맞춘다.
    # (GR1-Plus env 는 reset 안에서 변형의 scene_seed 로 다시 맞추므로 여기 값은 덮어써진다)
    env.unwrapped.env.rng = np.random.default_rng(seed)
    obs, _ = env.reset(seed=seed)
    policy.client.begin(key)
    lang = obs["annotation.human.coarse_action"]
    rec = {k: [] for k in ("curr", "hist", "state", "action", "n_exec", "success")}
    for _ in range(max_queries):
        obs[VIEW] = apply_shift(obs[VIEW], shift)
        rec["hist"].append(obs[VIEW][0])
        rec["curr"].append(obs[VIEW][1])
        rec["state"].append(np.concatenate([obs[f"state.{k}"] for k in KEYS], axis=-1))
        # PolicyWarper 는 vector env 의 배치 관측을 받는다 — 배치 1 로 감싼다
        batch = {"video.ego_view": obs[VIEW][None], "annotation.human.coarse_action": (lang,)}
        batch.update({f"state.{k}": obs[f"state.{k}"][None] for k in KEYS})
        act = {k: v[0] for k, v in policy.step(batch)["actions"].items()}
        rec["action"].append(np.concatenate([act[f"action.{k}"] for k in KEYS], axis=-1))
        obs, _, done, truncated, info = env.step(act)
        rec["n_exec"].append(len(info["dones"]))
        rec["success"].append(bool(np.any(info["success"])))
        if done or truncated:
            break
    rec["curr"].append(apply_shift(obs[VIEW], shift)[1])
    out = {k: np.asarray(v) for k, v in rec.items()}
    out["lang"], out["seed"] = np.asarray(lang), np.asarray(seed)
    v = getattr(env.unwrapped, "variant", None)   # GR1-Plus env (wrapper 가 reset 의 info 를 바꿔 넘겨서 env 에서 직접 읽는다)
    if v is not None:
        out["variant"] = np.asarray(v["id"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, help="예) PnPCanToDrawerClose")
    ap.add_argument("--episodes", default="0:4", help="에피소드 번호 구간 a:b. 번호가 곧 reset seed")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--ckpt", required=True, help="unnormalize 통계를 읽을 체크포인트 (서버와 같은 것)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-episode-steps", type=int, default=720)   # R1 평가와 같다
    ap.add_argument("--shift", choices=SHIFTS, default="none")
    ap.add_argument("--gr1-plus", default=None, metavar="SELECTOR",
                    help="GR1-Plus 섭동 env 를 쓴다 (예: camera, noise_L3, clean). 에피소드 번호 = 변형 번호")
    args = ap.parse_args()

    env_name = f"gr1_unified/{args.task}_GR1ArmsAndWaistFourierHands_Env"
    if args.gr1_plus:
        env_name = f"ttt.envs.gr1_plus:gr1_plus/{args.task}_GR1ArmsAndWaistFourierHands_Env__{args.gr1_plus}"
    cfg = SimulationConfig(env_name=env_name, n_episodes=1, n_envs=1, video=VideoConfig(video_dir=None),
                           multistep=MultiStepConfig(n_action_steps=H, max_episode_steps=args.max_episode_steps))
    env = _create_single_env(cfg, 0)
    policy = PolicyWarper(policy_ckpt_path=args.ckpt, host="127.0.0.1", port=args.port,
                          image_size=[224, 224], n_action_steps=H)
    policy.client = EpisodeClient(policy.client)
    out_dir = args.out / args.task
    out_dir.mkdir(parents=True, exist_ok=True)
    a, b = (int(x) for x in args.episodes.split(":"))
    for i in range(a, b):
        path = out_dir / f"ep{i:03d}.npz"
        if path.exists():
            continue
        t0 = time.time()
        key = f"{args.task}:{i}"
        if args.gr1_plus:
            gp = env.unwrapped
            gp._ep = i                                   # 이미 끝난 에피소드를 건너뛰어도 i 번째 변형을 돈다
            key = gp.variants[i % len(gp.variants)]["id"]
        rec = run_episode(env, policy, seed=i, max_queries=-(-args.max_episode_steps // H),
                          shift=args.shift, key=key)
        # 탐색처럼 에피소드가 많을 때 용량 줄이기. ROLLOUT_SAVE_FRAMES: 1 = 전부(기본), 0 = 화면 없음,
        # k > 1 = 정책 화면(curr)을 k 쿼리마다 하나 + 마지막 화면만 (curr_idx = 쿼리 번호), hist 는 뺀다
        every = int(os.environ.get("ROLLOUT_SAVE_FRAMES", "1"))
        if every != 1:
            curr = rec["curr"]
            rec = {k: v for k, v in rec.items() if k not in ("hist", "curr")}
            if every > 1:
                idx = sorted(set(range(0, len(curr), every)) | {len(curr) - 1})
                rec["curr"], rec["curr_idx"] = curr[idx], np.asarray(idx)
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **rec)
        tmp.rename(path)   # 중간에 죽어도 반쯤 쓴 파일이 완료로 보이지 않게
        print(f"{args.task} ep{i} {key}: {len(rec['action'])} chunks, success={bool(rec['success'].any())}, "
              f"{time.time() - t0:.0f}s", flush=True)
    env.close()   # GR1-Plus env 는 close 에서 마지막 에피소드 결과를 GR1_PLUS_EPISODE_LOG 에 쓴다


if __name__ == "__main__":
    main()
