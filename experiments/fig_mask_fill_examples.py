"""정책이 실제로 받는 입력이 차폐 방식에 따라 어떻게 달라지는지 보인다.

같은 장면·같은 물리 상태에서 만든 두 세트를 비교한다:
  results/attn_probe        blur  (sigma=12, dilate=3)   — 구버전
  results/attn_probe_black  black (dilate=7)             — 현재

행 구성
  1) blur  입력 (정책이 받던 것)
  2) black 입력 (정책이 지금 받는 것)
  3) |black - none| 히트맵 — 실제로 지워진 픽셀
정책은 224x224 를 받으므로 image224 를 쓴다.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

RES = Path("/home/khj20343/TTT_world/results")
CONDS = ["none", "robot", "hand", "arm", "object"]
KEY = "image224"          # 정책이 실제로 받는 해상도


def load(dirname):
    return {c: np.load(RES / dirname / f"input_{c}.npz")[KEY] for c in CONDS}


blur, black = load("attn_probe"), load("attn_probe_black")

# 지워진 면적/강도 (none 대비)
stats = {}
for c in CONDS[1:]:
    for tag, S in (("blur", blur), ("black", black)):
        d = np.abs(S[c].astype(int) - S["none"].astype(int)).mean(axis=-1)
        stats[(c, tag)] = (d.mean(), 100.0 * (d > 8).mean())   # 평균|diff|, 눈에 띄게 바뀐 픽셀 %

print(f"{'조건':8} {'blur |d|':>9} {'black |d|':>10} {'배율':>6} "
      f"{'blur 변화%':>10} {'black 변화%':>11}")
for c in CONDS[1:]:
    b, k = stats[(c, "blur")], stats[(c, "black")]
    print(f"{c:8} {b[0]:9.2f} {k[0]:10.2f} {k[0]/max(b[0],1e-9):5.1f}x "
          f"{b[1]:9.1f}% {k[1]:10.1f}%")

rows = [
    ("Gaussian blur\n$\\sigma$=12, dilate 3\n(before)", blur, False),
    ("hard occlusion\nblack, dilate 7\n(now)", black, False),
    ("|now $-$ no-mask|\nerased pixels", black, True),
]
fig, axes = plt.subplots(3, len(CONDS), figsize=(2.9 * len(CONDS), 9.2))
for ax in axes.ravel():
    ax.axis("off")

for r, (rlabel, src, as_diff) in enumerate(rows):
    for c_i, cond in enumerate(CONDS):
        ax = axes[r, c_i]
        if as_diff:
            d = np.abs(src[cond].astype(int) - src["none"].astype(int)).mean(axis=-1)
            ax.imshow(d, cmap="magma", vmin=0, vmax=255)
        else:
            ax.imshow(src[cond])
        if r == 0:
            ax.set_title("no mask" if cond == "none" else cond, fontsize=13)
        if not as_diff and cond != "none":
            ax.set_xlabel(f"|d|={stats[(cond, 'blur' if r == 0 else 'black')][0]:.2f}")
            ax.axis("on"); ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
    axes[r, 0].text(-0.14, 0.5, rlabel, transform=axes[r, 0].transAxes,
                    rotation=90, va="center", ha="center", fontsize=11)

fig.suptitle("policy input (224$\\times$224) under each mask — blur leaked colour and shape, "
             "black removes the region outright", fontsize=13)
plt.tight_layout(rect=[0.02, 0, 1, 0.97])
out = RES / "mask_fill_examples.png"
plt.savefig(out, dpi=130)
print("저장:", out)
