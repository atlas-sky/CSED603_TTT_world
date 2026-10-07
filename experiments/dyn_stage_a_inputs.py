"""[Stage A] 프레임별 static/dynamic 마스킹 입력 생성.

마스크가 프레임마다 달라지므로 고정 var_map 을 쓸 수 없다. 정책이 실제로 받는
[과거, 현재] 프레임 쌍이 있어야 그 시점의 움직임을 잴 수 있어서, env 를 띄워
n_action_steps(12) 간격의 연속 관측 두 장을 뽑는다.

마스킹은 masked_policy_server 와 같다: 두 프레임 밝기 차 -> 유효 픽셀 순위 반반 ->
가우시안 블러(sigma=12). 과거·현재에 같은 마스크를 걸어 히스토리와 어긋나지 않게 한다.

주의: 여기서는 정책 대신 무작위 행동으로 팔을 움직인다. 움직이는 위치가 실제
롤아웃과 다를 수 있으나, 이 probe 가 보는 것은 '움직이는 곳을 가렸을 때 내부가
어떻게 달라지는가' 이므로 움직임이 팔에서 나오면 목적에는 부합한다.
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
from ttt.analysis.masking import frame_motion_masks, gaussian_blur_region

TASK = "PnPMilkToMicrowaveClose_GR1ArmsAndWaistFourierHands_Env"
GAP = int(os.environ.get("ATTN_FRAME_GAP", "12"))      # n_action_steps 와 동일
SIGMA = float(os.environ.get("ATTN_BLUR_SIGMA", "12.0"))
OUT = os.environ.get("ATTN_OUT", "/home/khj20343/TTT_world/results/attn_dyn")
IMG_KEY = "video.ego_view_bg_crop_pad_res256_freq20"
STATE_KEYS = ["state.left_arm", "state.right_arm", "state.left_hand",
              "state.right_hand", "state.waist"]
os.makedirs(OUT, exist_ok=True)


def policy_view(core, raw):
    """정책이 받는 224x224 프레임."""
    o = core.get_groot_observation(copy.deepcopy(raw))
    return cv2.resize(np.asarray(o[IMG_KEY]), (224, 224), interpolation=cv2.INTER_AREA), o


env = gym.make(f"gr1_masked/{TASK}__none", enable_render=True)
core = env.unwrapped
core.mask_target, core.shuffle = "none", False
obs, _ = env.reset(seed=7)
cam = core.camera_names[0]

h, w = np.asarray(core._last_raw[f"{cam}_image"]).shape[:2]
R0, R1, C0, C1 = M.POLICY_CROP          # 정책은 raw 전체가 아니라 이 상자만 본다


def geom_ids(prefixes, drop=("robot0_floor",)):
    m = core.env.sim.model
    out = []
    for i in range(m.ngeom):
        n = m.geom_id2name(i) or ""
        if any(n.startswith(p) for p in prefixes) and not any(n.startswith(d) for d in drop):
            out.append(i)
    return np.asarray(out, dtype=int)


# ★ 정지 조건은 '정책 크롭 안에서 손이 보이는가' 로 잰다.
#   raw 전체 기준으로 재면 (a) 크롭 밖 픽셀까지 세고 (b) robot0_floor(바닥)가
#   접두사를 공유해 같이 잡혀서, 팔이 화면에 없는데도 조건이 만족된다
#   (실측: 리셋 직후 step 0 에서 바로 통과 -> Original 에 팔이 안 보였다).
hand_ids = geom_ids(("gripper0_",))
arm_ids = geom_ids(("robot0_",))


def visible(ids):
    seg = core._segmentation(cam, w, h)[R0:R1, C0:C1]
    return float(np.isin(seg, ids).mean())


for t in range(120):
    fh, fa = visible(hand_ids), visible(arm_ids)
    if t % 10 == 0:
        print(f"  step {t:3d}  크롭 내 손 {100*fh:5.2f}%  팔 {100*fa:5.2f}%")
    if fh >= 0.04:                      # 손이 크롭 안에 확실히 들어왔다
        break
    obs, *_ = env.step(env.action_space.sample())
else:
    raise SystemExit("손이 정책 크롭 안으로 들어오지 않았다")
print(f"프레임 선택: step {t}, 크롭 내 손 {100*visible(hand_ids):.2f}% "
      f"팔 {100*visible(arm_ids):.2f}%")
prev_img, _ = policy_view(core, core._last_raw)

# n_action_steps 만큼 더 진행해 '현재' 프레임을 만든다
for _ in range(GAP):
    obs, *_ = env.step(env.action_space.sample())
curr_img, o_curr = policy_view(core, core._last_raw)

state29 = np.concatenate([np.asarray(o_curr[k], dtype=np.float32) for k in STATE_KEYS])
state58 = np.concatenate([np.sin(state29), np.cos(state29)])[None]
lang = str(o_curr["annotation.human.coarse_action"])
print(f"프레임 쌍: step {t} -> {t+GAP}  |prev-curr| = "
      f"{np.abs(curr_img.astype(int)-prev_img.astype(int)).mean():.2f}")
print(f"lang: {lang!r}")

mm = frame_motion_masks(prev_img, curr_img)
if mm is None:
    raise SystemExit("두 프레임에 움직임이 없다 — GAP 을 늘려라")
print(f"유효 {100*mm['valid'].mean():.1f}%  static {100*mm['static'].mean():.1f}%  "
      f"dynamic {100*mm['dynamic'].mean():.1f}%  겹침 {int((mm['static']&mm['dynamic']).sum())}")

VARIANTS = {"none": None, "static": mm["static"], "dynamic": mm["dynamic"]}
for cond, m in VARIANTS.items():
    p = prev_img if m is None else gaussian_blur_region(prev_img, m, SIGMA)
    c = curr_img if m is None else gaussian_blur_region(curr_img, m, SIGMA)
    np.savez(f"{OUT}/input_{cond}.npz",
             image224=c, image224_prev=p, image256=c,
             state=state58, lang=np.array(lang), cond=np.array(cond))
    print(f"  {cond:8} 저장  |diff vs none| = "
          f"{np.abs(c.astype(int)-curr_img.astype(int)).mean():.2f}")

np.savez(f"{OUT}/masks.npz", static=mm["static"], dynamic=mm["dynamic"],
         valid=mm["valid"], motion=mm["motion"], prev=prev_img, curr=curr_img)
env.close()
print("Stage A 완료:", OUT)
