"""관측 이미지의 일부 영역을 가리는 도구.

가설: WAM 은 움직임에서 액션을 뽑으므로, 정적인 영역을 가려도 성능이 크게
떨어지지 않아야 한다. 이를 검증하려면 '정적'을 위치가 아니라 실제 시간 변화량으로
정의해야 한다 -> variance_map.py 가 만든 픽셀별 시간 분산 맵을 쓴다.

가리는 방식은 가우시안 블러다. 검은색으로 채우면 학습 때 본 적 없는 인공 패턴이
생겨서, 측정된 성능 하락이 '정보 제거' 때문인지 'OOD 자극 추가' 때문인지 구분할 수
없게 된다. 블러는 저수준 통계(밝기/색조)를 유지한 채 고주파 내용만 없앤다.
"""

from __future__ import annotations

import numpy as np


def gaussian_blur_region(img: np.ndarray, region: np.ndarray, sigma: float = 12.0) -> np.ndarray:
    """region(bool [H,W]) 안쪽만 블러 처리한다. img: [H,W,3] uint8."""
    import cv2

    if not region.any():
        return img
    blurred = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma)
    out = img.copy()
    out[region] = blurred[region]
    return out


def variance_masks(var_map: np.ndarray, frac: float = 0.5,
                   valid: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """시간 분산 맵에서 정적/동적 마스크를 만든다.

    두 마스크의 **면적을 같게** 맞추는 것이 중요하다. 면적이 다르면 성능 차이가
    '무엇을 가렸는가' 때문인지 '얼마나 가렸는가' 때문인지 알 수 없다.

    ★ 레터박스 패딩을 반드시 제외해야 한다.
      RoboCasa 의 ego_view 는 224x224 로 pad 되어 위/아래 각 36행(전체의 32.1%)이
      완전한 검은색이고 분산이 정확히 0 이다. 이를 포함해 분위수를 잡으면
      static 마스크가 통째로 패딩이 되어(검은색을 블러해봐야 아무 정보도 안 지워진다)
      대조가 성립하지 않는다. 기본값은 분산>0 인 픽셀만 유효 영역으로 본다.
    """
    if valid is None:
        valid = var_map > 0
    vv = var_map[valid]
    if vv.size == 0:
        raise ValueError("유효 픽셀이 없다")
    lo = np.quantile(vv, frac)
    hi = np.quantile(vv, 1.0 - frac)
    return {
        "static": valid & (var_map <= lo),
        "dynamic": valid & (var_map >= hi),
        "valid": valid,
    }


def grid_mask(shape: tuple[int, int], n: int, index: int) -> np.ndarray:
    """n x n 격자의 index 번째 셀(행 우선)만 True 인 마스크."""
    h, w = shape
    r, c = divmod(index, n)
    m = np.zeros((h, w), dtype=bool)
    m[r * h // n:(r + 1) * h // n, c * w // n:(c + 1) * w // n] = True
    return m


def build_mask(mode: str, shape: tuple[int, int], var_map: np.ndarray | None = None,
               frac: float = 0.5) -> np.ndarray | None:
    """mode -> bool 마스크. 'none' 이면 None.

    mode 형식:
      none                 마스킹 없음
      static / dynamic     시간 분산 기준 (var_map 필요)
      grid:<n>:<index>     n x n 격자의 index 셀
      invert:<mode>        위 마스크의 여집합
    """
    if mode == "none":
        return None
    if mode.startswith("invert:"):
        inner = build_mask(mode[len("invert:"):], shape, var_map, frac)
        return None if inner is None else ~inner
    if mode.startswith("grid:"):
        _, n, idx = mode.split(":")
        return grid_mask(shape, int(n), int(idx))
    if mode in ("static", "dynamic"):
        if var_map is None:
            raise ValueError(f"mode={mode!r} 에는 variance map 이 필요하다")
        return variance_masks(var_map, frac)[mode]
    raise ValueError(f"unknown mask mode: {mode!r}")


def letterbox_valid(img: np.ndarray) -> np.ndarray:
    """레터박스 패딩을 뺀 유효 영역. 완전히 검은 '행/열' 만 제외한다.

    픽셀 단위로 검은색을 빼면 검은 물체(GR1 손 등)까지 빠지므로 행/열 기준으로 본다.
    """
    h, w = img.shape[:2]
    rows = (img.reshape(h, -1) != 0).any(axis=1)
    cols = (img.transpose(1, 0, 2).reshape(w, -1) != 0).any(axis=1)
    return np.outer(rows, cols)


def frame_motion_masks(prev: np.ndarray, curr: np.ndarray,
                       valid: np.ndarray | None = None,
                       blur: float = 3.0, seed: int = 0) -> dict | None:
    """**매 프레임** 그 시점의 움직임으로 정적/동적 영역을 가른다.

    왜 프레임마다 새로 만드는가
    --------------------------
    한 태스크의 롤아웃으로 만든 고정 마스크를 전 태스크에 쓰면, '정적'이라고 이름
    붙인 영역이 다른 태스크에서는 조작이 일어나는 곳이 된다(실측: PnPCanToDrawer
    에서 static 4% / dynamic 71% 로 결론이 뒤집혔다). 정적/동적은 화면 위치가 아니라
    그 순간의 상태이므로 매 관측마다 다시 계산해야 한다.

    prev/curr 은 정책이 받는 [과거, 현재] 프레임 쌍이다. 두 장의 밝기 차가 곧 움직임
    이고, 유효 픽셀을 그 값으로 정렬해 아래 절반을 static, 위 절반을 dynamic 으로
    삼는다. 순위로 자르므로 **면적이 정확히 같다**(동점은 결정적 난수로 가른다).

    에피소드 첫 호출은 히스토리가 현재로 패딩되어 차이가 0 이다 -> None 을 돌려
    그 호출만 마스킹하지 않는다.
    """
    import cv2

    g0 = np.asarray(prev, dtype=np.float32).mean(axis=-1)
    g1 = np.asarray(curr, dtype=np.float32).mean(axis=-1)
    d = np.abs(g1 - g0)
    if blur > 0:
        d = cv2.GaussianBlur(d, (0, 0), sigmaX=blur, sigmaY=blur)

    if valid is None:
        valid = letterbox_valid(np.asarray(curr))
    idx = np.flatnonzero(valid.ravel())
    dv = d.ravel()[idx]
    if idx.size < 2 or dv.max() <= 0:
        return None                       # 에피소드 시작: 움직임 정보가 없다

    jitter = np.random.default_rng(seed).random(idx.size) * 1e-6
    order = np.argsort(dv + jitter)
    half = idx.size // 2
    static = np.zeros(d.size, dtype=bool)
    dynamic = np.zeros(d.size, dtype=bool)
    static[idx[order[:half]]] = True
    dynamic[idx[order[-half:]]] = True
    return {"static": static.reshape(d.shape),
            "dynamic": dynamic.reshape(d.shape),
            "valid": valid, "motion": d}
