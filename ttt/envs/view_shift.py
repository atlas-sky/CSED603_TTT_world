"""정책이 받는 화면 전체에 거는 합성 시각 이동 (오프라인 replay 와 closed-loop 실험의 --shift).

**재구성본 (2026-12-11).** 원본은 robolab 서버에서 만들어졌지만 .gitignore 의 `envs/` 패턴이
`ttt/envs/` 까지 숨겨서 커밋되지 않았다. 아래는 docs/replay_ttt_results.md §1.4 의 스펙만으로
다시 쓴 것이라 원본과 픽셀 단위로 같다는 보장은 없다. 이 파일로 만든 숫자를 원본으로 만든
숫자(docs/*_ttt_results.md)와 섞어 비교하지 말 것.

    camera  1.15 배 확대(중심 기준) + (dx, dy) = (12, 8) px 이동, 256 px 기준. 빈 곳은 가장자리 복제
    light   gamma 0.8, 채널 gain (R, G, B) = (1.25, 1.05, 0.8)
    none    그대로

에피소드 전체의 모든 프레임에 같은 변환을 건다 (문맥 프레임과 정답 프레임이 같이 바뀐다).
"""

from __future__ import annotations

import cv2
import numpy as np

SHIFTS = ("none", "light", "camera", "cam05", "cam10")
# 약한 카메라 이동 (2026-12-14): 확대 1.05 / 1.10 배, 이동 px 는 (배율 - 1) / 0.15 에 비례해 줄인다.
CAMERA_LEVELS = {"camera": 1.15, "cam05": 1.05, "cam10": 1.10}

CAMERA_SCALE = 1.15
CAMERA_SHIFT_PX = (12.0, 8.0)   # (x, y), 256 px 이미지 기준. 다른 해상도면 비례해서 키운다
LIGHT_GAMMA = 0.8
LIGHT_GAIN = (1.25, 1.05, 0.8)


def _camera(img: np.ndarray, scale: float = CAMERA_SCALE) -> np.ndarray:
    h, w = img.shape[:2]
    s = w / 256.0 * (scale - 1.0) / (CAMERA_SCALE - 1.0)
    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 0.0, scale)
    m[0, 2] += CAMERA_SHIFT_PX[0] * s
    m[1, 2] += CAMERA_SHIFT_PX[1] * s
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _light(img: np.ndarray) -> np.ndarray:
    x = (img.astype(np.float32) / 255.0) ** LIGHT_GAMMA
    x = x * np.asarray(LIGHT_GAIN, dtype=np.float32)
    return (np.clip(x, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def apply_shift(frames: np.ndarray, shift: str) -> np.ndarray:
    """frames: (..., H, W, 3) uint8. 같은 모양 · dtype 으로 돌려준다."""
    if shift == "none":
        return frames
    if shift not in SHIFTS:
        raise ValueError(f"unknown shift {shift!r}, expected one of {SHIFTS}")
    if shift in CAMERA_LEVELS:
        sc = CAMERA_LEVELS[shift]
        fn = lambda f: _camera(f, sc)  # noqa: E731
    else:
        fn = _light
    arr = np.asarray(frames)
    flat = arr.reshape((-1,) + arr.shape[-3:])
    out = np.stack([fn(np.ascontiguousarray(f)) for f in flat])
    return out.reshape(arr.shape)
