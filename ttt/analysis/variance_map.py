"""정책이 실제로 본 프레임에서 픽셀별 시간 분산 맵을 만든다.

'정적 영역'을 위치가 아니라 실제 시간 변화량으로 정의하기 위한 것이다.
masked_policy_server 가 --record-dir 로 떨군 .npy 프레임을 읽는다.

주의: 에피소드 경계에서 장면이 완전히 바뀌므로, 프레임 간 차이는 에피소드 안에서만
의미가 있다. 여기서는 연속 프레임 차분의 평균 절대값을 쓰고, 상위 이상치는
분위수로 잘라 장면 전환 영향을 억제한다.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def build_variance_map(frame_dir: str, max_frames: int = 2000,
                       jump_quantile: float = 0.95,
                       stride: int = 2, offset: int = 1) -> np.ndarray:
    """stride/offset 기본값은 서버가 저장하는 순서에 맞춘 것이다.

    페이로드가 [과거프레임, 현재프레임] 쌍으로 오므로 저장 순서도 교차한다
    (실측: 에피소드 첫 호출에서 |f0-f1|=0 -> 히스토리가 현재로 패딩됨).
    홀수 인덱스만 = 현재 프레임만 골라야 균일한 시계열이 된다.
    """
    files = sorted(Path(frame_dir).glob("f*.npy"))[offset::stride][:max_frames]
    if len(files) < 2:
        raise SystemExit(f"프레임이 부족하다: {len(files)}개")

    frames = np.stack([np.load(f).astype(np.float32) for f in files])   # [N,H,W,3]
    gray = frames.mean(axis=-1)                                          # [N,H,W]
    diffs = np.abs(np.diff(gray, axis=0))                                # [N-1,H,W]

    # 장면 전환(에피소드 경계) 프레임은 전체가 크게 변한다 -> 제외
    per_frame = diffs.mean(axis=(1, 2))
    keep = per_frame <= np.quantile(per_frame, jump_quantile)
    kept = diffs[keep]
    print(f"  프레임 {len(files)}개, 차분 {len(diffs)}개 중 {keep.sum()}개 사용 "
          f"(장면 전환 {len(diffs) - keep.sum()}개 제외)")

    vmap = kept.mean(axis=0)
    print(f"  분산 맵: shape={vmap.shape} min={vmap.min():.3f} "
          f"median={np.median(vmap):.3f} max={vmap.max():.3f}")
    return vmap


def save_preview(vmap: np.ndarray, path: str) -> None:
    """레터박스 패딩을 제외한 분석 결과 미리보기를 저장한다."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from ttt.analysis.masking import variance_masks

    masks = variance_masks(vmap, 0.5)
    # 미리보기에서만 레터박스 패딩을 제거한다. 저장하는 vmap과 실제 마스크의
    # 좌표계는 모델 입력(224x224)을 그대로 유지해야 한다.
    ys, xs = np.nonzero(masks["valid"])
    crop = np.s_[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(vmap[crop], cmap="magma"); axes[0].set_title("temporal change")
    axes[1].imshow(masks["static"][crop], cmap="gray"); axes[1].set_title("static (low 50% of valid)")
    axes[2].imshow(masks["dynamic"][crop], cmap="gray"); axes[2].set_title("dynamic (high 50% of valid)")
    for a in axes:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-frames", type=int, default=2000)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--offset", type=int, default=1)
    ap.add_argument("--preview", default=None, help="시각화 PNG 경로")
    args = ap.parse_args()

    vmap = build_variance_map(args.frame_dir, args.max_frames,
                              stride=args.stride, offset=args.offset)
    np.save(args.out, vmap)
    print(f"저장: {args.out}")

    from ttt.analysis.masking import variance_masks
    for frac in (0.3, 0.5):
        m = variance_masks(vmap, frac)
        v = m["valid"]
        print(f"  frac={frac}: static {100*m['static'].mean():.1f}%  "
              f"dynamic {100*m['dynamic'].mean():.1f}%  (전체 대비) | "
              f"유효영역 내 {100*m['static'].sum()/v.sum():.1f}% / "
              f"{100*m['dynamic'].sum()/v.sum():.1f}%")

    if args.preview:
        save_preview(vmap, args.preview)
        print(f"미리보기: {args.preview}")


if __name__ == "__main__":
    main()
