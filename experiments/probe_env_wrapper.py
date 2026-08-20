"""마스킹 env 래퍼가 실제로 팔/물체를 가리는지 확인하고 결과를 그림으로 남긴다.

여기서 반드시 눈으로 확인해야 하는 것: 세그멘테이션 맵과 관측 이미지의 상하 정렬.
어긋나면 엉뚱한 영역이 가려지는데 성공률만 봐서는 절대 알아챌 수 없다.
"""
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, "/home1/khj20343/TTT_world")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import robocasa  # noqa: F401
import gymnasium as gym
import ttt.envs.masked_gr1  # noqa: F401  (등록 부수효과)

TASK = "PnPMilkToMicrowaveClose_GR1ArmsAndWaistFourierHands_Env"
OUT = "/home/khj20343/TTT_world/results/mask_env_probe.png"

ids = [i for i in gym.registry if i.startswith("gr1_masked/")]
print(f"등록된 masked env: {len(ids)}개")
print("  예:", sorted(i for i in ids if TASK in i))

frames = {}
for target in ("none", "arm", "object", "distractor"):
    env_id = f"gr1_masked/{TASK}__{target}"
    env = gym.make(env_id, enable_render=True)
    obs, _ = env.reset(seed=7)
    # 팔이 화면에 들어오도록 몇 스텝 굴린다
    for _ in range(25):
        obs, *_ = env.step(env.action_space.sample())
    frames[target] = np.asarray(obs["video.ego_view_pad_res256_freq20"])
    env.close()
    print(f"  {target}: obs shape {frames[target].shape}")

fig, axes = plt.subplots(1, len(frames), figsize=(4 * len(frames), 4.4))
for ax, (name, img) in zip(axes, frames.items()):
    ax.imshow(img)
    d = np.abs(img.astype(int) - frames["none"].astype(int)).mean()
    ax.set_title(f"{name}\n(mean |diff| vs none = {d:.2f})")
    ax.axis("off")
plt.tight_layout()
plt.savefig(OUT, dpi=110)
print("저장:", OUT)
