"""마스킹 래퍼 검증 — 같은 장면, 같은 물리 상태에서 비교한다.

앞선 probe 는 조건마다 gym.make 를 새로 호출했는데, RoboCasa 가 layout/style 을
무작위화해서 네 패널이 서로 다른 방이 나왔다. 그러면 마스크 동작을 알 수 없다.

여기서는 env 하나만 만들고, 팔이 가장 잘 보이는 상태를 찾은 뒤, 그 시점의
raw 관측 **하나**에 mask_target 만 바꿔 가며 적용한다.

raw 관측은 env.sim 에서 다시 뽑지 않고 래퍼가 실제로 받은 것(_last_raw)을 쓴다.
_get_observations() 를 직접 부르면 key_converter 가 요구하는 키가 빠져 있다
(KeyError: robot0_right_gripper).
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
TARGETS = ["robot", "arm", "hand", "object", "distractor"]
OUT_DIR = "/home/khj20343/TTT_world/results"
N_SEARCH = 60
# 정책이 실제로 받는 키. simulation_env.py:91-93 이 bg_crop 을 video.ego_view 로
# 이름만 바꿔서 PolicyWarper 에 넘긴다. 전체 뷰(_pad_res256_)가 아니다.
IMG_KEY = "video.ego_view_bg_crop_pad_res256_freq20"
FULL_KEY = "video.ego_view_pad_res256_freq20"
# process_img_cotrain 의 크롭 영역 (raw 1280x800 기준)
CROP = (310, 770, 110, 1130)

env = gym.make(f"gr1_masked/{TASK}__none", enable_render=True)
core = env.unwrapped
core.mask_target = "none"
env.reset(seed=7)

cam = core.camera_names[0]
raw0 = core._last_raw
h, w = np.asarray(raw0[f"{cam}_image"]).shape[:2]
print(f"raw 카메라 해상도: {w}x{h}")

core.mask_target = "robot"
arm_ids = core._resolve_geom_ids()
core.mask_target = "none"
core._geom_ids = None

# 시뮬을 되감을 수 없으므로, 로봇이 충분히 보이는 상태를 만나면 거기서 멈춘다.
THRESH = 0.12
print(f"로봇이 화면의 {100*THRESH:.0f}% 이상 보이는 상태를 {N_SEARCH} 스텝 안에서 탐색...")
frac = 0.0
for t in range(N_SEARCH):
    ids_now = core._segmentation(cam, w, h)
    frac = float(np.isin(ids_now, arm_ids).mean())
    if frac >= THRESH:
        print(f"  스텝 {t}: 로봇이 raw 화면의 {100*frac:.2f}% -> 여기서 검증")
        break
    env.step(env.action_space.sample())
else:
    print(f"  임계값 미달, 마지막 상태 사용 (로봇 {100*frac:.2f}%)")
raw_now = copy.deepcopy(core._last_raw)

panels, areas, regions, panels_full = {}, {}, {}, {}
core.mask_target = "none"
_o = core.get_groot_observation(copy.deepcopy(raw_now))
panels["none"] = np.asarray(_o[IMG_KEY]); panels_full["none"] = np.asarray(_o[FULL_KEY])

for target in TARGETS:
    core.mask_target = target
    core._geom_ids = None
    gids = core._resolve_geom_ids()
    region = np.isin(ids_now, gids)
    if core.dilate_px > 0 and region.any():
        region = cv2.dilate(region.astype(np.uint8),
                            np.ones((core.dilate_px,) * 2, np.uint8)).astype(bool)
    regions[target] = region
    # 면적은 정책이 실제로 보는 크롭 영역 기준으로 재는 게 맞다
    r0, r1, c0, c1 = CROP
    areas[target] = 100 * region[r0:r1, c0:c1].mean()
    core._geom_ids = gids
    _o = core.get_groot_observation(copy.deepcopy(raw_now))
    panels[target] = np.asarray(_o[IMG_KEY]); panels_full[target] = np.asarray(_o[FULL_KEY])
    print(f"  {target:11} geom {len(gids):4}개  가린 면적(정책 입력 기준) {areas[target]:5.2f}%")

# ---- 그림 1: 정책이 실제로 보는 256x256 관측 (bg_crop)
n = len(panels)
fig, axes = plt.subplots(2, n, figsize=(3.5 * n, 7.4))
for j, (name, img) in enumerate(panels.items()):
    d = np.abs(img.astype(int) - panels["none"].astype(int)).mean()
    axes[0, j].imshow(img)
    axes[0, j].set_title(f"{name}\narea={areas.get(name, 0.0):.2f}%   mean|diff|={d:.2f}")
    axes[0, j].axis("off")
    diff = np.abs(img.astype(int) - panels["none"].astype(int)).sum(-1)
    axes[1, j].imshow(panels["none"])
    if diff.max() > 0:
        ov = np.zeros((*diff.shape, 4)); ov[..., 0] = 1.0
        ov[..., 3] = np.clip(diff / diff.max() * 3.0, 0, 1) * 0.8
        axes[1, j].imshow(ov)
    axes[1, j].set_title("changed pixels (red)")
    axes[1, j].axis("off")
fig.suptitle("what the policy actually sees  (video.ego_view = bg_crop)", y=1.0)
plt.tight_layout(); p1 = f"{OUT_DIR}/mask_policy_input.png"
plt.savefig(p1, dpi=115); print("저장:", p1)

# ---- 그림 2: raw 해상도에서 마스크 영역
rgb_raw = np.asarray(raw_now[f"{cam}_image"])
fig, axes = plt.subplots(1, len(TARGETS) + 1, figsize=(4.4 * (len(TARGETS) + 1), 3.2))
axes[0].imshow(rgb_raw); axes[0].set_title(f"raw ego view {w}x{h}"); axes[0].axis("off")
for j, target in enumerate(TARGETS, start=1):
    axes[j].imshow(rgb_raw)
    ov = np.zeros((*regions[target].shape, 4)); ov[..., 0] = 1.0
    ov[..., 3] = regions[target] * 0.6
    axes[j].imshow(ov)
    axes[j].set_title(f"{target} mask  {areas[target]:.2f}%")
    axes[j].axis("off")
# 크롭 경계 표시
import matplotlib.patches as mp
r0, r1, c0, c1 = CROP
for ax in axes:
    ax.add_patch(mp.Rectangle((c0, r0), c1 - c0, r1 - r0, fill=False,
                              edgecolor="lime", lw=2.0, linestyle="--"))
axes[0].set_title(f"raw ego view {w}x{h}\n(green = policy crop)")
plt.tight_layout(); p2 = f"{OUT_DIR}/mask_regions_raw.png"
plt.savefig(p2, dpi=115); print("저장:", p2)

env.close()
