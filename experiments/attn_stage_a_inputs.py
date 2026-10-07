"""[Stage A / robocasa-gr1 env] 어텐션 probe 용 마스킹 입력 생성.

같은 장면·같은 물리 상태의 raw 관측 하나에 각 mask_target 을 적용해,
정책이 실제로 받는 형식(bg_crop 256 -> 인터페이스에서 224 리사이즈)으로 저장한다.
state 는 인터페이스와 동일하게 sin/cos concat (29 -> 58차원).

Stage B(ttt-world env)가 이 npz 를 읽어 모델 내부 어텐션을 뽑는다.
"""
import copy
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, "/home1/khj20343/TTT_world")

import cv2
import numpy as np
import robocasa  # noqa: F401
import gymnasium as gym
import ttt.envs.masked_gr1 as M  # noqa: F401

TASK = "PnPMilkToMicrowaveClose_GR1ArmsAndWaistFourierHands_Env"
CONDS = ["none", "robot", "hand", "arm", "object"]
FILL = os.environ.get("TTT_MASK_FILL", "black")
DILATE = int(os.environ.get("TTT_MASK_DILATE", "7"))
OUT = os.environ.get("ATTN_OUT", "/home/khj20343/TTT_world/results/attn_probe")
IMG_KEY = "video.ego_view_bg_crop_pad_res256_freq20"
STATE_KEYS = ["state.left_arm", "state.right_arm", "state.left_hand",
              "state.right_hand", "state.waist"]   # 인터페이스 concat 순서

os.makedirs(OUT, exist_ok=True)

env = gym.make(f"gr1_masked/{TASK}__none", enable_render=True)
core = env.unwrapped
core.mask_target, core.shuffle = "none", False
obs, _ = env.reset(seed=7)
cam = core.camera_names[0]
h, w = np.asarray(core._last_raw[f"{cam}_image"]).shape[:2]

core.mask_target = "robot"
robot_ids = core._resolve_geom_ids()
core.mask_target, core._geom_ids = "none", None

# 로봇이 충분히 보이는 상태에서 멈춘다
for t in range(60):
    ids_now = core._segmentation(cam, w, h)
    if float(np.isin(ids_now, robot_ids).mean()) >= 0.12:
        break
    obs, *_ = env.step(env.action_space.sample())
raw_now = copy.deepcopy(core._last_raw)
print(f"검증 상태: step {t}, 로봇 {100*np.isin(ids_now, robot_ids).mean():.2f}%")

# state / lang 은 마스킹과 무관하므로 none 관측에서 한 번만 뽑는다
core.mask_target = "none"
obs_none = core.get_groot_observation(copy.deepcopy(raw_now))
state29 = np.concatenate([np.asarray(obs_none[k], dtype=np.float32) for k in STATE_KEYS])
state58 = np.concatenate([np.sin(state29), np.cos(state29)])[None]   # (1, 58)
lang = str(obs_none["annotation.human.coarse_action"])
print(f"lang: {lang!r}")
print(f"state29 {state29.shape} -> state58 {state58.shape}")

for cond in CONDS:
    core.shuffle = False
    core.mask_target = cond
    core.mask_fill = FILL
    core.dilate_px = DILATE
    core._geom_ids = None
    o = core.get_groot_observation(copy.deepcopy(raw_now))
    img256 = np.asarray(o[IMG_KEY])
    img224 = cv2.resize(img256, (224, 224), interpolation=cv2.INTER_AREA)
    np.savez(f"{OUT}/input_{cond}.npz",
             image224=img224, image256=img256, state=state58,
             lang=np.array(lang), cond=np.array(cond))
    d = 0.0 if cond == "none" else float(np.abs(
        img256.astype(int) - np.asarray(obs_none[IMG_KEY]).astype(int)).mean())
    print(f"  {cond:8} 저장  |diff vs none|={d:.2f}")

env.close()
print("Stage A 완료:", OUT)
