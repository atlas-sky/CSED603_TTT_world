"""완전 차폐(black) 로 바뀐 뒤 정책 입력이 어떻게 보이는지 — 같은 장면 5조건.

attn_probe_black 은 한 프로세스에서 같은 raw 관측 하나에 각 마스크를 적용해
만든 것이라 5장이 서로 정확히 비교된다(장면 랜덤화 영향 없음).

윗줄  정책 입력 그대로
가운뎃줄 |cond - none| — 실제로 바뀐 픽셀
아랫줄 바뀐 영역을 빨강으로 덧칠 — 어디를 가렸는지 눈으로 확인
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

RES = Path("/home/khj20343/TTT_world/results")
SRC = RES / "attn_probe_black"
CONDS = ["none", "robot", "hand", "arm", "object"]
imgs = {c: np.load(SRC / f"input_{c}.npz")["image256"] for c in CONDS}
base = imgs["none"].astype(int)

fig, axes = plt.subplots(3, len(CONDS), figsize=(2.95 * len(CONDS), 9.4))
for ax in axes.ravel():
    ax.axis("off")

for j, c in enumerate(CONDS):
    d = np.abs(imgs[c].astype(int) - base).mean(axis=-1)
    changed = d > 4
    axes[0, j].imshow(imgs[c])
    axes[0, j].set_title("no mask" if c == "none" else c, fontsize=14)
    axes[1, j].imshow(d, cmap="magma", vmin=0, vmax=180)
    ov = np.zeros((*changed.shape, 4)); ov[..., 0] = 1.0; ov[..., 3] = changed * 0.55
    axes[2, j].imshow(imgs["none"]); axes[2, j].imshow(ov)
    if c != "none":
        axes[1, j].set_title(f"|d|={d.mean():.2f}", fontsize=11)
        axes[2, j].set_title(f"changed {100*changed.mean():.1f}% of frame", fontsize=11)

for r, lab in enumerate(["policy input\n(black fill)",
                         "|masked $-$ none|",
                         "changed pixels\n(red) on original"]):
    axes[r, 0].text(-0.12, 0.5, lab, transform=axes[r, 0].transAxes,
                    rotation=90, va="center", ha="center", fontsize=11)

fig.suptitle("hard occlusion — same scene, same physical state, only the mask target differs",
             fontsize=14)
plt.tight_layout(rect=[0.02, 0, 1, 0.96])
out = RES / "mask_black_inputs.png"
plt.savefig(out, dpi=130)
print("저장:", out)

for c in CONDS[1:]:
    d = np.abs(imgs[c].astype(int) - base).mean(axis=-1)
    reg = d > 4
    inside = d[reg].mean() if reg.any() else 0.0
    print(f"{c:8} 바뀐면적 {100*reg.mean():5.2f}%  영역내 평균|d| {inside:6.1f}  "
          f"프레임 평균|d| {d.mean():5.2f}")
