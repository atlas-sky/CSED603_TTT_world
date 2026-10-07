"""세그멘테이션 기반으로 관측을 가리는 GR1 tabletop env.

왜 env 쪽에서 가리는가
---------------------
정적/동적 마스킹은 시간 분산 맵으로 만든 **고정 마스크**라 정책 서버에서 적용할 수
있었다. 하지만 로봇 팔은 매 프레임 움직이므로 고정 마스크가 성립하지 않는다.
프레임별 정확한 마스크가 필요하고, 그 정보는 시뮬레이터만 갖고 있다.

왜 이런 식으로 구현했는가
------------------------
1) robosuite 의 정식 세그멘테이션 관측(camera_segmentations)은 이 환경에서 막혀 있다.
   Tabletop.__init__ 이 파라미터 43개를 명시적으로 받고 **kwargs 가 없어 그 인자를
   ManipulationEnv 까지 전달하지 못한다. third_party 는 수정하지 않으므로 MuJoCo
   렌더러를 직접 호출해(env.sim.render(segmentation=True)) geom id 맵을 얻는다.

2) upstream 은 (env, robot) 조합마다 동적 서브클래스를 만들고 그 __init__ 이
   `super(self.__class__, self).__init__(...)` 를 쓴다. 이 관용구는 다시 상속하면
   self.__class__ 가 자식이 되어 **무한 재귀**에 빠진다. 그래서 그 클래스를 상속하지
   않고, upstream 과 같은 방식으로 env_name/robots_name 을 직접 넣어 새로 만든다.

마스킹은 원본 카메라 해상도(1280x800)에서 적용한다. 그래야 이후의 pad/resize 가
RGB 에 적용될 때 마스크와 어긋나지 않는다.

사용법 (simulation_env.py 를 수정하지 않고):
    --args.env_name "ttt.envs.masked_gr1:gr1_masked/<TASK>_<ROBOT>_Env__arm"
gymnasium 의 "module:id" 문법이 모듈을 먼저 import 해 등록을 수행한다.
"""

from __future__ import annotations

import numpy as np
from gymnasium.envs.registration import register

from robocasa.utils.gym_utils.gymnasium_groot import GrootRoboCasaEnv

# geom 이름 접두사로 대상을 고른다. 실측(probe_geom_names.py):
#   robot0_   64개 -> 화면 2.18%   (몸통/팔 링크)
#   gripper0_ 48개 -> 화면 14.45%  (Fourier hands. 카메라에 가까워 훨씬 크게 잡힌다)
# 손을 빼면 로봇의 1/7 만 가리게 되므로 robot 은 반드시 둘 다 포함해야 한다.
# robot0_floor 는 바닥이라 로봇이 아니지만 접두사를 공유한다 — 화면 기여가
# 미미해 따로 빼지 않는다.
MASK_TARGETS = {
    "none": (),
    "robot": ("robot0_", "gripper0_"),      # 로봇 전체 (팔 + 손)
    "arm": ("robot0_",),                    # 팔/몸통만 (손 제외)
    "hand": ("gripper0_",),                 # 손만
    "object": ("obj_",),                    # 타깃 물체만
    "distractor": ("distractor_obj_",),     # 방해물만
}

# 면적 대조군: 마스크의 모양과 면적은 그대로 두고 위치만 무작위로 옮긴다.
# 조건별로 가리는 면적이 크게 다르기 때문에(robot 14.97% vs object 0.69%),
# 이게 없으면 성능 변화가 '무엇을 가려서'인지 '얼마나 가려서'인지 구분할 수 없다.
# 사용: mask_target="robot_shuffled" 처럼 접미사를 붙인다.
SHUFFLE_SUFFIX = "_shuffled"

# 정책은 전체 시야가 아니라 이 크롭만 본다
# (gymnasium_groot.process_img_cotrain 의 crop = (310, 770, 110, 1130), raw 1280x800 기준).
# 대조군 마스크를 아무 데나 옮기면 크롭 밖으로 나가 면적이 0 이 되어 통제가 무너진다
# (실측: object_shuffled 가 1.82% -> 0.01%). 그래서 이 상자 안에 들어오도록 옮긴다.
POLICY_CROP = (310, 770, 110, 1130)


def _fill_region(img: np.ndarray, region: np.ndarray, mode: str, sigma: float) -> np.ndarray:
    """마스크 영역을 가린다.

    mode:
      black — 완전 차폐(검은색). 블러는 저주파(색·위치)가 남아 정보가 새므로
              (object 를 블러해도 파란 얼룩으로 위치가 보인다 -> 성능 차이가 안 남),
              완전 차폐가 기본이다.
      mean  — 이미지 평균색으로 차폐 (black 보다 덜 튀는 대안)
      blur  — 가우시안 블러 (구버전 실험과의 비교용으로만 유지)
    """
    if not region.any():
        return img
    out = img.copy()
    if mode == "black":
        out[region] = 0
    elif mode == "mean":
        out[region] = img.reshape(-1, img.shape[-1]).mean(axis=0).astype(img.dtype)
    elif mode == "blur":
        import cv2
        blurred = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma)
        out[region] = blurred[region]
    else:
        raise ValueError(f"unknown fill mode: {mode!r}")
    return out


class MaskedGrootRoboCasaEnv(GrootRoboCasaEnv):
    """관측 이미지에서 특정 geom 집합을 가린다.

    upstream 의 동적 클래스를 상속하지 않고 GrootRoboCasaEnv 를 직접 상속한다
    (모듈 docstring 2번 참고). env_name / robots_name 은 등록 시 kwargs 로 고정된다.
    """

    def __init__(self, *args, mask_target: str = "none", blur_sigma: float = 12.0,
                 dilate_px: int = 7, mask_fill: str | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.shuffle = mask_target.endswith(SHUFFLE_SUFFIX)
        base_target = mask_target[:-len(SHUFFLE_SUFFIX)] if self.shuffle else mask_target
        if base_target not in MASK_TARGETS:
            raise ValueError(f"mask_target={mask_target!r}, 가능한 값 "
                             f"{sorted(MASK_TARGETS)} (+{SHUFFLE_SUFFIX})")
        self.mask_target = base_target
        self.full_target = mask_target
        # 채움 방식: 인자 > TTT_MASK_FILL 환경변수 > black
        import os
        self.mask_fill = mask_fill or os.environ.get("TTT_MASK_FILL", "black")
        self._rng = np.random.default_rng(0)
        self.blur_sigma = blur_sigma
        self.dilate_px = dilate_px
        self._geom_ids: np.ndarray | None = None
        self._area_log: list[float] = []
        self._last_raw: dict | None = None      # 디버깅/시각화용

    # ------------------------------------------------------------------ 내부
    def _resolve_geom_ids(self) -> np.ndarray:
        prefixes = MASK_TARGETS[self.mask_target]
        m = self.env.sim.model
        ids = []
        for i in range(m.ngeom):
            try:
                name = m.geom_id2name(i) or ""
            except Exception:
                continue
            if any(name.startswith(p) for p in prefixes):
                ids.append(i)
        if not ids:
            raise RuntimeError(f"mask_target={self.mask_target!r} 에 맞는 geom 이 없다")
        return np.asarray(ids, dtype=int)

    def _segmentation(self, cam: str, w: int, h: int) -> np.ndarray:
        """관측 좌표계에 정렬된 geom id 맵을 돌려준다.

        상하 반전 여부를 이미지 비교로 추정하려 했더니 호출 순서에 따라 결과가
        뒤집혔다(같은 코드가 seg_flip=True/False 를 오갔다). robosuite 자신의
        유틸리티를 쓰면 그럴 일이 없다 — camera_utils.get_camera_segmentation 은
        sim.render(..., segmentation=True)[::-1] 로 항상 뒤집어 반환한다
        (camera_utils.py:103). 반환값은 2채널이고 [..., 1] 이 geom id 다.
        """
        from robosuite.utils.camera_utils import get_camera_segmentation

        seg = np.asarray(get_camera_segmentation(
            sim=self.env.sim, camera_name=cam, camera_height=h, camera_width=w))
        return seg[..., 1] if seg.ndim == 3 else seg

    def _shuffle_region(self, region: np.ndarray, h: int, w: int) -> np.ndarray:
        """모양·면적을 유지한 채 위치만 옮긴다. 단 정책 크롭 안에 들어오게 한다.

        마스크의 bounding box 가 POLICY_CROP 안에 완전히 들어가도록 이동량을 고른다.
        그래야 대조군의 '정책 입력 기준 면적' 이 원래 조건과 같아진다.
        """
        r0, r1, c0, c1 = POLICY_CROP
        ys, xs = np.nonzero(region)
        bh, bw = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
        if bh > (r1 - r0) or bw > (c1 - c0):
            return region                      # 크롭보다 큰 마스크는 그대로 둔다
        top = int(self._rng.integers(r0, r1 - bh + 1))
        left = int(self._rng.integers(c0, c1 - bw + 1))
        out = np.zeros_like(region)
        sub = region[ys.min():ys.min() + bh, xs.min():xs.min() + bw]
        out[top:top + bh, left:left + bw] = sub
        return out

    def _apply(self, raw_obs: dict) -> dict:
        if self.mask_target == "none":
            return raw_obs
        cam = self.camera_names[0]
        key = f"{cam}_image"
        img = np.asarray(raw_obs[key])
        h, w = img.shape[:2]

        if self._geom_ids is None:
            self._geom_ids = self._resolve_geom_ids()
            print(f"[masked_gr1] target={self.full_target} fill={self.mask_fill} "
                  f"geoms={len(self._geom_ids)} shuffle={self.shuffle}", flush=True)

        ids = self._segmentation(cam, w, h)
        region = np.isin(ids, self._geom_ids)

        if self.shuffle and region.any():
            region = self._shuffle_region(region, h, w)

        if self.dilate_px > 0 and region.any():
            import cv2
            k = np.ones((self.dilate_px, self.dilate_px), np.uint8)
            region = cv2.dilate(region.astype(np.uint8), k).astype(bool)

        self._area_log.append(float(region.mean()))
        raw_obs[key] = _fill_region(img, region, self.mask_fill, self.blur_sigma)
        return raw_obs

    # -------------------------------------------------------------- override
    def get_groot_observation(self, raw_obs):
        self._last_raw = raw_obs
        return super().get_groot_observation(self._apply(raw_obs))

    def close(self):
        if self._area_log:
            a = np.asarray(self._area_log)
            print(f"[masked_gr1] target={self.full_target} 가린 면적 "
                  f"평균 {100*a.mean():.2f}% (min {100*a.min():.2f} / max {100*a.max():.2f}) "
                  f"프레임 {len(a)}개", flush=True)
        return super().close()


# --------------------------------------------------------------------- 등록
def _register_all() -> int:
    """upstream 과 동일한 (env, robot) 조합에 대해 mask 변형을 등록한다."""
    import gymnasium as gym
    from robosuite.environments.base import REGISTERED_ENVS
    from robocasa.models.robots import GROOT_ROBOCASA_ENVS_ROBOTS

    n = 0
    for env_name in REGISTERED_ENVS:
        for robot, alias in GROOT_ROBOCASA_ENVS_ROBOTS.items():
            if alias != "gr1_arms_waist_fourier_hands":
                continue                       # upstream 이 gr1_unified 로 여는 조합만
            class_name = f"{env_name}_{robot}_Env"
            variants = list(MASK_TARGETS) + [
                t + SHUFFLE_SUFFIX for t in ("robot", "hand", "object")
            ]
            for target in variants:
                new_id = f"gr1_masked/{class_name}__{target}"
                if new_id in gym.registry:
                    continue
                register(
                    id=new_id,
                    entry_point=f"{__name__}:MaskedGrootRoboCasaEnv",
                    kwargs=dict(env_name=env_name, robots_name=robot, mask_target=target),
                )
                n += 1
    return n


_N_REGISTERED = _register_all()
