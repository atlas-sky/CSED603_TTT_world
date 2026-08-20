"""세그멘테이션을 켠 GR1 tabletop env 을 직접 만들어 팔/물체 라벨이 나오는지 확인한다.

기존 gym 경로로는 불가능하다: RoboCasaEnv 가 **kwargs 를 create_env_robosuite 로
넘기지만, 그 함수 시그니처가 고정이라 camera_segmentations 를 받지 못한다.
그래서 create_env_robosuite 가 하는 일을 그대로 재현하되 세그멘테이션만 추가한다.
"""
import numpy as np
import robocasa  # noqa: F401  (env 등록)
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
print("camera_names:", camera_names, "| w/h:", cam_w, cam_h)

cc = load_composite_controller_config(controller=None, robot=ROBOTS_NAME.split("_")[0])
if ROBOTS_NAME in GROOT_ROBOCASA_ENVS_GR1_ARMS_AND_WAIST:
    cc["type"] = "BASIC"
    cc["composite_controller_specific_configs"] = {}
    cc["control_delta"] = False

env_kwargs = dict(
    env_name=ENV_NAME,
    robots=ROBOTS_NAME.split("_"),
    controller_configs=cc,
    camera_names=camera_names,
    camera_widths=cam_w,
    camera_heights=cam_h,
    has_renderer=False,
    has_offscreen_renderer=True,
    ignore_done=True,
    use_object_obs=True,
    use_camera_obs=True,
    camera_depths=False,
    seed=7,
    translucent_robot=False,
    camera_segmentations="instance",   # <- 이것만 추가
)

print("env 생성 중...")
env = robosuite.make(**env_kwargs)
obs = env.reset()

seg_keys = [k for k in obs if "segmentation" in k]
print("세그멘테이션 관측 키:", seg_keys)
if not seg_keys:
    raise SystemExit("세그멘테이션 관측이 없다")

k = [s for s in seg_keys if s.startswith("egoview")] or seg_keys
k = k[0]
seg = np.asarray(obs[k])
print(f"{k}: shape={seg.shape} dtype={seg.dtype} 고유값 {np.unique(seg).tolist()[:20]}")

# instance 라벨 -> 이름 매핑
mapping = getattr(env.model, "instances_to_ids", None)
if mapping is None:
    for attr in ("_instances_to_ids", "instance_to_id"):
        mapping = getattr(env.model, attr, None)
        if mapping:
            break
print("\n=== instance -> id 매핑 ===")
if mapping:
    for name, ids in list(mapping.items())[:25]:
        print(f"  {name:40} {str(ids)[:60]}")
else:
    print("  매핑 속성을 못 찾음. env.model 의 후보 속성:")
    print("  ", [a for a in dir(env.model) if "instance" in a.lower() or "id" in a.lower()][:20])

print("\n=== 로봇/물체 후보 이름 ===")
print("  robot naming prefix:", env.robots[0].robot_model.naming_prefix)
print("  objects:", list(getattr(env, "objects", {}))[:10] if hasattr(env, "objects") else "n/a")
env.close()
