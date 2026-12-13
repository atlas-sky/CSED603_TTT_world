"""LIBERO-Plus 의 센서 노이즈 5종을 그대로 옮긴 것.

원본: LIBERO-plus (github.com/sylvestf/LIBERO-plus @4976dc3)
      libero/libero/envs/env_wrapper.py  motion_blur / gaussian_blur / zoom_blur / fog / glass_blur
심각도 표(c 값)는 원본의 10단계 표를 한 글자도 바꾸지 않았다.

원본과 다른 점 (robocasa-gr1 env 에 scikit-image 와 ImageMagick(wand) 가 없어서):
  * skimage.filters.gaussian(x, sigma, channel_axis=-1)
      -> scipy.ndimage.gaussian_filter(x, (sigma, sigma, 0), mode="nearest", truncate=4.0)
      skimage 의 기본값(mode='nearest', truncate=4.0)과 같은 연산이다.
  * ImageMagick MotionBlurImage(radius, sigma, angle)
      -> 같은 정의의 커널을 직접 만든다: 길이 2*radius+1 의 한쪽 방향 가우시안 가중
         (w_i = exp(-i^2 / (2 sigma^2)), i = 0..2r) 을 angle 방향으로 늘어놓고 정규화.
         ImageMagick 의 MotionBlurImage 가 쓰는 커널과 같은 형태다.
  * glass_blur 의 픽셀 교환은 원본이 파이썬 이중 루프라
      정책 루프 안에서 쓰기에 너무 느리다(측정하지 않은 추정). 같은 범위(±max_delta)의 무작위 이웃에서 값을 가져오는
      벡터 연산으로 바꿨다. 분포(국소 픽셀 뒤섞기 + 앞뒤 가우시안)는 같고, 원본의
      '순차 교환' 에서 생기는 연쇄 이동만 없다.
원본처럼 매 프레임 새 난수를 쓴다(모션 블러 각도, 안개 프랙탈, 유리 블러 이동).
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.ndimage import zoom as scizoom

NOISE_TYPES = ("motion_blur", "gaussian_blur", "zoom_blur", "fog", "glass_blur")

# ---- 원본 심각도 표 (severity 1..10) ----
MOTION_C = [(5, 2), (8, 3), (10, 4), (12, 5), (15, 6), (18, 8), (20, 10), (25, 12), (30, 15), (35, 20)]
GAUSS_C = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
ZOOM_C = [np.arange(1, 1.11, 0.01), np.arange(1, 1.16, 0.01), np.arange(1, 1.21, 0.02),
          np.arange(1, 1.26, 0.02), np.arange(1, 1.31, 0.03), np.arange(1, 1.36, 0.01),
          np.arange(1, 1.41, 0.01), np.arange(1, 1.46, 0.02), np.arange(1, 1.51, 0.02),
          np.arange(1, 1.56, 0.03)]
FOG_C = [(0.5, 3), (1.0, 2.8), (1.5, 2.5), (2.0, 2.2), (2.5, 2.0), (3.0, 1.8), (3.5, 1.6),
         (4.0, 1.5), (4.5, 1.4), (5.0, 1.3)]
GLASS_C = [(0.5, 1, 3), (0.7, 1, 3), (0.9, 2, 3), (1.0, 2, 2), (1.1, 3, 2), (1.3, 3, 2),
           (1.5, 4, 2), (1.8, 4, 2), (2.2, 5, 1), (2.5, 5, 1)]


def _gaussian(x: np.ndarray, sigma: float) -> np.ndarray:
    return gaussian_filter(x, sigma=(sigma, sigma, 0), mode="nearest", truncate=4.0)


def motion_blur(x: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
    radius, sigma = MOTION_C[severity - 1]
    angle = rng.uniform(-45, 45)
    width = 2 * radius + 1
    w = np.exp(-(np.arange(width) ** 2) / (2.0 * sigma ** 2))
    w /= w.sum()
    # 커널 캔버스 중앙에서 angle 방향으로 한쪽만 뻗는 선
    size = 2 * width + 1
    k = np.zeros((size, size), np.float32)
    c = width
    t = np.deg2rad(angle)
    for i, wi in enumerate(w):
        u = int(round(c + i * np.cos(t)))
        v = int(round(c + i * np.sin(t)))
        k[v, u] += wi
    out = cv2.filter2D(x.astype(np.float32), -1, k, borderType=cv2.BORDER_REPLICATE)
    return np.clip(out, 0, 255)


def gaussian_blur(x: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
    c = GAUSS_C[severity - 1]
    return np.clip(_gaussian(x / 255.0, c), 0, 1) * 255


def _clipped_zoom(img: np.ndarray, zoom_factor: float) -> np.ndarray:
    # 원본은 정사각 이미지만 가정했다(h 하나로 두 축을 자른다). 레터박스를 뺀 내용 영역은
    # 직사각형이라 같은 연산을 축마다 따로 한다.
    h, w = img.shape[:2]
    ch, cw = int(np.ceil(h / float(zoom_factor))), int(np.ceil(w / float(zoom_factor)))
    top, left = (h - ch) // 2, (w - cw) // 2
    img = scizoom(img[top:top + ch, left:left + cw], (zoom_factor, zoom_factor, 1), order=1)
    trim_top, trim_left = (img.shape[0] - h) // 2, (img.shape[1] - w) // 2
    return img[trim_top:trim_top + h, trim_left:trim_left + w]


def zoom_blur(x: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
    c = ZOOM_C[severity - 1]
    x = (x / 255.0).astype(np.float32)
    out = np.zeros_like(x)
    for z in c:
        out += _clipped_zoom(x, z)
    x = (x + out) / (len(c) + 1)
    return np.clip(x, 0, 1) * 255


def _plasma_fractal(rng: np.random.Generator, mapsize: int = 256, wibbledecay: float = 3) -> np.ndarray:
    """원본 그대로 (diamond-square). np.random 대신 rng 를 쓴다."""
    assert mapsize & (mapsize - 1) == 0
    maparray = np.empty((mapsize, mapsize), dtype=np.float64)
    maparray[0, 0] = 0
    stepsize = mapsize
    wibble = 100

    def wibbledmean(array):
        return array / 4 + wibble * rng.uniform(-wibble, wibble, array.shape)

    def fillsquares():
        cornerref = maparray[0:mapsize:stepsize, 0:mapsize:stepsize]
        squareaccum = cornerref + np.roll(cornerref, shift=-1, axis=0)
        squareaccum += np.roll(squareaccum, shift=-1, axis=1)
        maparray[stepsize // 2:mapsize:stepsize, stepsize // 2:mapsize:stepsize] = wibbledmean(squareaccum)

    def filldiamonds():
        n = maparray.shape[0]
        drgrid = maparray[stepsize // 2:n:stepsize, stepsize // 2:n:stepsize]
        ulgrid = maparray[0:n:stepsize, 0:n:stepsize]
        ldrsum = drgrid + np.roll(drgrid, 1, axis=0)
        lulsum = ulgrid + np.roll(ulgrid, -1, axis=1)
        maparray[0:n:stepsize, stepsize // 2:n:stepsize] = wibbledmean(ldrsum + lulsum)
        tdrsum = drgrid + np.roll(drgrid, 1, axis=1)
        tulsum = ulgrid + np.roll(ulgrid, -1, axis=0)
        maparray[stepsize // 2:n:stepsize, 0:n:stepsize] = wibbledmean(tdrsum + tulsum)

    while stepsize >= 2:
        fillsquares()
        filldiamonds()
        stepsize //= 2
        wibble /= wibbledecay
    maparray -= maparray.min()
    return maparray / maparray.max()


def fog(x: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
    c = FOG_C[severity - 1]
    x = x / 255.0
    max_val = x.max()
    h, w = x.shape[:2]
    mapsize = 1 << int(np.ceil(np.log2(max(h, w, 2))))
    x = x + c[0] * _plasma_fractal(rng, mapsize=mapsize, wibbledecay=c[1])[:h, :w][..., None]
    return np.clip(x * max_val / (max_val + c[0]), 0, 1) * 255


def glass_blur(x: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
    sigma, max_delta, iterations = GLASS_C[severity - 1]
    x = np.uint8(_gaussian(x / 255.0, sigma) * 255)
    h, w = x.shape[:2]
    rows, cols = np.mgrid[0:h, 0:w]
    for _ in range(iterations):
        # 원본: randint(-d, d) -> [-d, d-1]
        dy = rng.integers(-max_delta, max_delta, size=(h, w))
        dx = rng.integers(-max_delta, max_delta, size=(h, w))
        x = x[np.clip(rows + dy, 0, h - 1), np.clip(cols + dx, 0, w - 1)]
    return np.clip(_gaussian(x / 255.0, sigma), 0, 1) * 255


_FUNCS = dict(motion_blur=motion_blur, gaussian_blur=gaussian_blur, zoom_blur=zoom_blur,
              fog=fog, glass_blur=glass_blur)


def corrupt(img: np.ndarray, noise_type: str, severity: int, rng: np.random.Generator) -> np.ndarray:
    """uint8 HxWx3 -> uint8 HxWx3."""
    if not 1 <= severity <= 10:
        raise ValueError(f"severity 는 1..10 이다: {severity}")
    out = _FUNCS[noise_type](np.asarray(img, dtype=np.float64), severity, rng)
    return np.clip(out, 0, 255).astype(np.uint8)
