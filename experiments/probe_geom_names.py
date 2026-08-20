"""로봇 팔/손 geom 이 어떤 이름 규칙을 쓰는지 확인한다.

arm 마스크가 손을 거의 덮지 못했다. robot0_ 접두사로 64개를 잡았지만
Fourier hands 는 다른 접두사를 쓸 가능성이 있다.
"""
import os
import sys
from collections import Counter

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, "/home1/khj20343/TTT_world")

import numpy as np
import robocasa  # noqa: F401
import gymnasium as gym
import ttt.envs.masked_gr1  # noqa: F401

TASK = "PnPMilkToMicrowaveClose_GR1ArmsAndWaistFourierHands_Env"
env = gym.make(f"gr1_masked/{TASK}__none", enable_render=True)
core = env.unwrapped
env.reset(seed=7)

m = core.env.sim.model
names = []
for i in range(m.ngeom):
    try:
        names.append(m.geom_id2name(i) or "")
    except Exception:
        names.append("")

print(f"전체 geom: {len(names)}")
pref = Counter(n.split("_")[0] for n in names if n)
print("\n=== geom 이름 접두사(첫 토큰) 상위 ===")
for k, v in pref.most_common(20):
    print(f"  {k:32} {v}")

print("\n=== hand / finger / gripper 관련 이름 예시 ===")
for kw in ("hand", "finger", "gripper", "thumb", "palm"):
    hits = [n for n in names if kw in n.lower()]
    print(f"  {kw:9} {len(hits):4}개  예) {hits[:4]}")

print("\n=== robot0_ 로 시작하는 이름 예시 ===")
r0 = [n for n in names if n.startswith("robot0_")]
print(f"  {len(r0)}개, 예) {r0[:8]}")

# 실제 화면에서 로봇 계열이 차지하는 비율 비교
from robosuite.utils.camera_utils import get_camera_segmentation
cam = core.camera_names[0]
seg = np.asarray(get_camera_segmentation(sim=core.env.sim, camera_name=cam,
                                         camera_height=800, camera_width=1280))[..., 1]
for label, pref_list in [
    ("robot0_", ("robot0_",)),
    ("robot0_+gripper", ("robot0_", "gripper0_")),
    ("hand 포함", None),
]:
    if pref_list:
        ids = [i for i, n in enumerate(names) if any(n.startswith(p) for p in pref_list)]
    else:
        ids = [i for i, n in enumerate(names) if "hand" in n.lower()]
    print(f"  {label:18} geom {len(ids):4}개 -> 화면 {100*np.isin(seg, ids).mean():.2f}%")

env.close()
