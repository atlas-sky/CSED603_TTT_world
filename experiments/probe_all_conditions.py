"""9개 조건 전부의 정책 입력 예시를 한 장에 모은다 (같은 장면, 같은 물리 상태).

면적 대조군(*_shuffled)은 마스크의 모양과 면적을 그대로 두고 위치만 옮긴 것이다.
성능 변화가 '무엇을 가려서'인지 '얼마나 가려서'인지 분리하기 위한 것이라,
그림에서 면적이 원본 조건과 같은지 눈으로 확인할 수 있어야 한다.
"""
import copy
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, "/home1/khj20343/TTT_world")

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import robocasa  # noqa: F401
import gymnasium as gym
import ttt.envs.masked_gr1 as M  # noqa: F401

TASK = "PnPMilkToMicrowaveClose_GR1ArmsAndWaistFourierHands_Env"
CONDS = ["none", "robot", "arm", "hand", "object", "distractor",
         "robot_shuffled", "hand_shuffled", "object_shuffled"]
OUT = "/home/khj20343/TTT_world/results/mask_all_conditions.png"
# 정책이 실제로 받는 키 (simulation_env.py:91-93 이 이걸 video.ego_view 로 넘긴다)
IMG_KEY = "video.ego_view_bg_crop_pad_res256_freq20"
CROP = (310, 770, 110, 1130)   # process_img_cotrain 의 크롭

env = gym.make(f"gr1_masked/{TASK}__none", enable_render=True)
core = env.unwrapped
core.mask_target, core.shuffle = "none", False
env.reset(seed=7)
cam = core.camera_names[0]
h, w = np.asarray(core._last_raw[f"{cam}_image"]).shape[:2]

core.mask_target = "robot"
robot_ids = core._resolve_geom_ids()
core.mask_target, core._geom_ids = "none", None

# 로봇이 잘 보이는 상태에서 멈춘다
for t in range(60):
    ids_now = core._segmentation(cam, w, h)
    if float(np.isin(ids_now, robot_ids).mean()) >= 0.12:
        break
    env.step(env.action_space.sample())
raw_now = copy.deepcopy(core._last_raw)
print(f"검증 상태: 로봇이 raw 화면의 {100*np.isin(ids_now, robot_ids).mean():.2f}%")

r0, r1, c0, c1 = CROP
panels, areas = {}, {}
for cond in CONDS:
    core.shuffle = cond.endswith(M.SHUFFLE_SUFFIX)
    core.mask_target = cond[:-len(M.SHUFFLE_SUFFIX)] if core.shuffle else cond
    core._geom_ids = None
    core._rng = np.random.default_rng(3)     # 그림 재현성
    panels[cond] = np.asarray(
        core.get_groot_observation(copy.deepcopy(raw_now))[IMG_KEY])

    if cond == "none":
        areas[cond] = 0.0
        continue
    gids = core._resolve_geom_ids()
    region = np.isin(ids_now, gids)
    if core.shuffle and region.any():
        # 로직을 복제하지 않고 래퍼의 것을 그대로 쓴다 (한쪽만 고치면 어긋난다)
        core._rng = np.random.default_rng(3)
        region = core._shuffle_region(region, h, w)
    if core.dilate_px > 0 and region.any():
        region = cv2.dilate(region.astype(np.uint8),
                            np.ones((core.dilate_px,) * 2, np.uint8)).astype(bool)
    areas[cond] = 100 * region[r0:r1, c0:c1].mean()
    print(f"  {cond:18} 가린 면적(정책 입력) {areas[cond]:5.2f}%")

fig, axes = plt.subplots(2, 5, figsize=(19, 8.2))
for ax, cond in zip(axes.ravel(), CONDS):
    img = panels[cond]
    d = np.abs(img.astype(int) - panels["none"].astype(int)).sum(-1)
    ax.imshow(img)
    if d.max() > 0:
        ov = np.zeros((*d.shape, 4)); ov[..., 0] = 1.0
        ov[..., 3] = (d > 6) * 0.35
        ax.imshow(ov)
    tag = " (area control)" if cond.endswith(M.SHUFFLE_SUFFIX) else ""
    ax.set_title(f"{cond}{tag}\narea={areas[cond]:.2f}%", fontsize=11)
    ax.axis("off")
axes.ravel()[-1].axis("off")
fig.suptitle("policy input under each masking condition  "
             "(same scene & state; red = changed pixels)", fontsize=13)
plt.tight_layout()
plt.savefig(OUT, dpi=115)
print("저장:", OUT)
env.close()
