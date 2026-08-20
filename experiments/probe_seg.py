"""GR1 tabletop env 이 카메라 세그멘테이션을 지원하는지 확인한다.

팔/물체를 나누려면 픽셀 라벨이 필요하다. robosuite 의 camera_segmentations 가
이 환경 클래스 경로에서 실제로 받아들여지는지 봐야 한다.
"""
import inspect

import robocasa  # noqa: F401  (env 등록)
from robosuite.environments.base import REGISTERED_ENVS

names = [k for k in REGISTERED_ENVS if "PnPMilkToMicrowaveClose" in k]
print("등록된 env 이름:", names[:3])
if not names:
    raise SystemExit("해당 env 를 못 찾음")

cls = REGISTERED_ENVS[names[0]]
print("MRO:", [c.__name__ for c in cls.__mro__[:7]])

found = None
for c in cls.__mro__:
    try:
        sig = inspect.signature(c.__init__)
    except (ValueError, TypeError):
        continue
    hits = [p for p in sig.parameters if "segment" in p]
    if hits:
        found = (c.__name__, hits)
        break

print("세그멘테이션 인자:", found or "없음")

# 있으면 실제로 켜서 관측 키가 나오는지까지 확인
if found:
    import numpy as np
    from robosuite.controllers import load_composite_controller_config

    from robocasa.models.robots import GROOT_ROBOCASA_ENVS_GR1_ARMS_AND_WAIST
    robots = GROOT_ROBOCASA_ENVS_GR1_ARMS_AND_WAIST
    print("robots:", robots)
