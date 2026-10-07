"""실험에 쓴 모든 마스킹 방식의 입력 예시를 한 장에 모은다.

윗줄  — 시간 분산 기반 (고정 마스크, 정책 서버에서 적용):
         원본 / static(변화 하위 50%) / dynamic(변화 상위 50%)
         프레임은 정책이 실제로 받았던 기록(224x224, mask_frames)에서 가져오고,
         마스크는 그 프레임들로 만든 var_map 을 그대로 쓴다.
아랫줄 — 세그멘테이션 기반 (프레임별 마스크, env 에서 적용):
         none / robot / hand / arm / object
         attn probe 가 저장한 같은 장면 입력(256x256 bg_crop)을 쓴다.
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/home1/khj20343/TTT_world")
from ttt.analysis.masking import gaussian_blur_region, variance_masks

RES = Path("/home/khj20343/TTT_world/results")

# ---------------- 윗줄: 시간 분산 기반 -----------------------------------
vmap = np.load(RES / "var_map.npy")
masks = variance_masks(vmap, 0.5)
# 손이 잘 보이는 기록 프레임 하나 고르기 (현재 프레임 = 홀수 인덱스)
frame = np.load(RES / "mask_frames" / "f000101.npy")
row_a = [
    ("no mask", frame, None),
    (f"static (low-variance {100*masks['static'].mean():.1f}%)",
     gaussian_blur_region(frame, masks["static"], 12.0), masks["static"]),
    (f"dynamic (high-variance {100*masks['dynamic'].mean():.1f}%)",
     gaussian_blur_region(frame, masks["dynamic"], 12.0), masks["dynamic"]),
]

# ---------------- 아랫줄: 세그멘테이션 기반 -------------------------------
AREAS = {"none": 0.0, "robot": 17.4, "hand": 15.3, "arm": 2.4, "object": 2.3}
row_b = []
for cond in ["none", "robot", "hand", "arm", "object"]:
    z = np.load(RES / "attn_probe" / f"input_{cond}.npz")
    label = "no mask" if cond == "none" else f"{cond} ({AREAS[cond]:.1f}%)"
    row_b.append((label, z["image256"], None))

# ---------------- 그림 ----------------------------------------------------
ncol = max(len(row_a), len(row_b))
fig, axes = plt.subplots(2, ncol, figsize=(3.3 * ncol, 7.6))

for ax in axes.ravel():
    ax.axis("off")

for j, (label, img, m) in enumerate(row_a):
    axes[0, j].imshow(img)
    if m is not None:                       # 마스크 경계 붉은 윤곽
        ov = np.zeros((*m.shape, 4)); ov[..., 0] = 1.0; ov[..., 3] = m * 0.22
        axes[0, j].imshow(ov)
    axes[0, j].set_title(label, fontsize=11)
axes[0, 0].text(-0.08, 0.5, "temporal-variance\n(fixed mask, server-side)",
                transform=axes[0, 0].transAxes, rotation=90,
                va="center", ha="center", fontsize=11)

for j, (label, img, _) in enumerate(row_b):
    axes[1, j].imshow(img)
    axes[1, j].set_title(label, fontsize=11)
axes[1, 0].text(-0.08, 0.5, "segmentation\n(per-frame mask, env-side)",
                transform=axes[1, 0].transAxes, rotation=90,
                va="center", ha="center", fontsize=11)

fig.suptitle("policy inputs under every masking strategy (Gaussian blur, $\\sigma$=12; "
             "red tint marks the masked region)", fontsize=13)
plt.tight_layout()
out = RES / "mask_gallery.png"
plt.savefig(out, dpi=120)
print("저장:", out)
