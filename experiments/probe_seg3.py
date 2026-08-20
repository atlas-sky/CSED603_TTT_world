"""third_party 수정 없이 팔/물체 픽셀 라벨을 얻는 두 가지 우회로를 시험한다.

배경: Tabletop.__init__ 이 파라미터 43개를 명시적으로 받고 **kwargs 가 없어
camera_segmentations 를 ManipulationEnv 까지 전달하지 못한다. 따라서 robosuite 의
정식 세그멘테이션 관측 경로는 막혀 있다.

  방법 A: env.sim.render(..., segmentation=True) 를 직접 호출
          -> geom id 맵을 바로 얻는다. 가장 싸다.
  방법 B: 로봇 geom 의 알파를 0 으로 만들고 다시 렌더 -> 원본과 차분
          -> 팔 마스크. 렌더가 한 번 더 필요하지만 확실하다.
"""
import numpy as np
import robocasa  # noqa: F401
import robosuite
from robosuite.controllers import load_composite_controller_config

from robocasa.models.robots import (
    GROOT_ROBOCASA_ENVS_GR1_ARMS_AND_WAIST,
    make_key_converter,
)

ENV_NAME = "PnPMilkToMicrowaveClose"
ROBOTS_NAME = "GR1ArmsAndWaistFourierHands"

kc = make_key_converter(ROBOTS_NAME)
_, camera_names, cam_w, cam_h = kc.get_camera_config()
cc = load_composite_controller_config(controller=None, robot=ROBOTS_NAME.split("_")[0])
if ROBOTS_NAME in GROOT_ROBOCASA_ENVS_GR1_ARMS_AND_WAIST:
    cc["type"] = "BASIC"
    cc["composite_controller_specific_configs"] = {}
    cc["control_delta"] = False

env = robosuite.make(
    env_name=ENV_NAME, robots=ROBOTS_NAME.split("_"), controller_configs=cc,
    camera_names=camera_names, camera_widths=cam_w, camera_heights=cam_h,
    has_renderer=False, has_offscreen_renderer=True, ignore_done=True,
    use_object_obs=True, use_camera_obs=True, camera_depths=False,
    seed=7, translucent_robot=False,
)
obs = env.reset()
cam = camera_names[0]
print("env OK. camera:", cam, "| RGB obs shape:", np.asarray(obs[f"{cam}_image"]).shape)

# ---------------------------------------------------------------- 방법 A
print("\n=== 방법 A: sim.render(segmentation=True) ===")
segmap = None
try:
    segmap = env.sim.render(width=cam_w, height=cam_h, camera_name=cam, segmentation=True)
    segmap = np.asarray(segmap)
    print(f"  성공: shape={segmap.shape} dtype={segmap.dtype}")
    print(f"  고유값 수: {len(np.unique(segmap))}")
except Exception as e:
    print(f"  실패: {type(e).__name__}: {str(e)[:160]}")

# ---------------------------------------------------------------- geom 이름
print("\n=== 로봇/물체 geom 식별 ===")
m = env.sim.model
n_geom = m.ngeom
names = []
for i in range(n_geom):
    try:
        names.append(m.geom_id2name(i) or "")
    except Exception:
        names.append("")
prefix = env.robots[0].robot_model.naming_prefix
robot_geoms = [i for i, n in enumerate(names) if n.startswith(prefix)]
print(f"  전체 geom {n_geom}개, robot prefix {prefix!r} 로 시작 {len(robot_geoms)}개")
obj_names = list(getattr(env, "objects", {}) or {})
print(f"  objects: {obj_names[:8]}")
for on in obj_names[:3]:
    hits = [i for i, n in enumerate(names) if n and on in n]
    print(f"    {on}: geom {len(hits)}개  예) {[names[i] for i in hits[:3]]}")

# 방법 A 가 됐다면 geom id 로 팔/물체를 가를 수 있는지 확인
if segmap is not None:
    ids = segmap[..., -1] if segmap.ndim == 3 else segmap
    uniq = set(np.unique(ids).tolist())
    print(f"\n  세그맵의 robot geom 겹침: {len(uniq & set(robot_geoms))}개")
    arm_frac = np.isin(ids, robot_geoms).mean()
    print(f"  로봇이 차지하는 픽셀 비율: {100*arm_frac:.1f}%")

# ---------------------------------------------------------------- 방법 B
print("\n=== 방법 B: 로봇 geom 알파 0 으로 렌더 후 차분 ===")
try:
    base = np.asarray(env.sim.render(width=cam_w, height=cam_h, camera_name=cam))
    saved = m.geom_rgba[robot_geoms].copy()
    m.geom_rgba[robot_geoms, 3] = 0.0
    hidden = np.asarray(env.sim.render(width=cam_w, height=cam_h, camera_name=cam))
    m.geom_rgba[robot_geoms] = saved
    diff = np.abs(base.astype(int) - hidden.astype(int)).sum(-1)
    arm = diff > 8
    print(f"  성공: 팔 마스크 픽셀 {100*arm.mean():.1f}%  (차분 최대 {diff.max()})")
except Exception as e:
    print(f"  실패: {type(e).__name__}: {str(e)[:160]}")

env.close()
