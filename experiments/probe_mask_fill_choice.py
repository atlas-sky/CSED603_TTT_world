"""차폐 색을 무엇으로 할지 결정하기 위한 측정.

문제: GR1 로봇(특히 Fourier hands)은 렌더링 자체가 거의 검은색이다. 검은색으로
칠하면 '검정 위에 검정'이 되어 픽셀이 바뀌지 않는다 — 정책 입장에서 입력이
거의 그대로다. 실제로 robot/hand 조건의 |diff| 가 3.29/2.67 밖에 안 됐다.

같은 원본 관측 하나에 대해 여러 채움 색을 적용해, 영역 안에서 실제로 몇 %의
픽셀이 얼마나 바뀌는지 잰다. 마스크 자체도 저장해 이후 그림을 오프라인으로
만들 수 있게 한다(장면 랜덤화 때문에 프로세스가 달라지면 비교가 깨진다).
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
import ttt.envs.masked_gr1 as M

TASK = "PnPMilkToMicrowaveClose_GR1ArmsAndWaistFourierHands_Env"
CONDS = ["robot", "hand", "arm", "object"]
OUT = os.environ.get("OUT_DIR", "/home/khj20343/TTT_world/results/mask_fill_choice")
DILATE = 7
os.makedirs(OUT, exist_ok=True)

env = gym.make(f"gr1_masked/{TASK}__none", enable_render=True)
core = env.unwrapped
core.mask_target, core.shuffle = "none", False
obs, _ = env.reset(seed=7)
cam = core.camera_names[0]

core.mask_target = "robot"
robot_ids = core._resolve_geom_ids()
core.mask_target, core._geom_ids = "none", None

h, w = np.asarray(core._last_raw[f"{cam}_image"]).shape[:2]
for t in range(60):
    ids_now = core._segmentation(cam, w, h)
    if float(np.isin(ids_now, robot_ids).mean()) >= 0.12:
        break
    obs, *_ = env.step(env.action_space.sample())
raw = copy.deepcopy(core._last_raw)
img = np.asarray(raw[f"{cam}_image"])
print(f"장면 고정: step {t}, 로봇 {100*np.isin(ids_now, robot_ids).mean():.2f}%, raw {img.shape}")

ids = core._segmentation(cam, w, h)
kern = np.ones((DILATE, DILATE), np.uint8)

# 정책 크롭 기준으로도 면적을 재야 의미가 있다
r0, r1, c0, c1 = M.POLICY_CROP

regions = {}
for cond in CONDS:
    core.mask_target, core._geom_ids = cond, None
    gids = core._resolve_geom_ids()
    reg = cv2.dilate(np.isin(ids, gids).astype(np.uint8), kern).astype(bool)
    regions[cond] = reg
    print(f"{cond:8} geom {len(gids):3d}개  전체면적 {100*reg.mean():5.2f}%  "
          f"크롭내 {100*reg[r0:r1, c0:c1].mean():5.2f}%")

mean_col = img.reshape(-1, 3).mean(axis=0).astype(np.uint8)
blurred = cv2.GaussianBlur(img, (0, 0), sigmaX=12.0, sigmaY=12.0)
rng = np.random.default_rng(0)


def fill(cond, mode):
    reg = regions[cond]
    out = img.copy()
    if mode == "blur":
        out[reg] = blurred[reg]
    elif mode == "black":
        out[reg] = 0
    elif mode == "white":
        out[reg] = 255
    elif mode == "gray":
        out[reg] = 128
    elif mode == "mean":
        out[reg] = mean_col
    elif mode == "noise":
        out[reg] = rng.integers(0, 256, size=(int(reg.sum()), 3), dtype=np.uint8)
    return out


MODES = ["blur", "black", "mean", "gray", "white", "noise"]

# 영역 안 원본 밝기 — 왜 검정이 안 통하는지 보이려고
print("\n영역 내 원본 밝기 (0-255)")
for cond in CONDS:
    v = img[regions[cond]].mean(axis=-1)
    print(f"  {cond:8} 평균 {v.mean():6.1f}  중앙값 {np.median(v):6.1f}  "
          f"어두운(<40) 픽셀 {100*(v < 40).mean():5.1f}%")

print("\n영역 안에서 실제로 지워진 정도 (region-내 |diff|, 크롭 기준 전체 |diff|)")
hdr = f"{'조건':8}" + "".join(f"{m:>18}" for m in MODES)
print(hdr)
stats = {}
for cond in CONDS:
    reg = regions[cond]
    row = f"{cond:8}"
    for m in MODES:
        f_img = fill(cond, m)
        d_in = np.abs(f_img[reg].astype(int) - img[reg].astype(int)).mean()
        d_crop = np.abs(f_img[r0:r1, c0:c1].astype(int)
                        - img[r0:r1, c0:c1].astype(int)).mean()
        stats[(cond, m)] = (d_in, d_crop)
        row += f"{d_in:9.1f} /{d_crop:6.2f}"
    print(row)

np.savez_compressed(f"{OUT}/fills.npz",
                    raw=img, ids=ids,
                    **{f"region_{c}": regions[c] for c in CONDS},
                    **{f"{c}__{m}": fill(c, m) for c in CONDS for m in MODES},
                    stats=np.array([[stats[(c, m)][0] for m in MODES] for c in CONDS]),
                    conds=np.array(CONDS), modes=np.array(MODES))

# 정책이 실제로 받는 형태(bg_crop 256)로도 저장 — 그림용
for cond in CONDS:
    for m in MODES:
        rr = copy.deepcopy(raw)
        rr[f"{cam}_image"] = fill(cond, m)
        core.mask_target = "none"
        o = core.get_groot_observation(rr)
        np.save(f"{OUT}/pol_{cond}_{m}.npy",
                np.asarray(o["video.ego_view_bg_crop_pad_res256_freq20"]))
rr = copy.deepcopy(raw)
core.mask_target = "none"
np.save(f"{OUT}/pol_none.npy",
        np.asarray(core.get_groot_observation(rr)["video.ego_view_bg_crop_pad_res256_freq20"]))

env.close()
print("\n저장:", OUT)
