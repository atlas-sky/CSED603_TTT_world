"""static / dynamic 마스크가 화면 어디를 가리는지 — 어텐션 보기 전 확인용."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

RES = Path("/home/khj20343/TTT_world/results")
D = RES / "attn_dyn"
mk = np.load(D / "masks.npz")
CONDS = ["none", "static", "dynamic", "static_black", "dynamic_black"]
imgs = {c: np.load(D / f"input_{c}.npz")["image224"] for c in CONDS}

fig, ax = plt.subplots(2, 4, figsize=(13.5, 7.0))
for a in ax.ravel(): a.axis("off")

ax[0,0].imshow(imgs["none"]); ax[0,0].set_title("no mask", fontsize=12)
v = mk["var"]; vs = np.log1p(v)
ax[0,1].imshow(vs, cmap="viridis"); ax[0,1].set_title("temporal variance\n$\\log(1+\\sigma^2)$", fontsize=11)
for j,(name,col) in enumerate([("static","tab:blue"),("dynamic","tab:red")]):
    m = mk[name]
    ov = np.zeros((*m.shape,4)); ov[...,0 if col=="tab:red" else 2]=1.0; ov[...,3]=m*0.55
    ax[0,2+j].imshow(imgs["none"]); ax[0,2+j].imshow(ov)
    ax[0,2+j].set_title(f"{name} region ({100*m.mean():.1f}% of frame)", fontsize=11)

for j,c in enumerate(CONDS[1:]):
    ax[1,j].imshow(imgs[c])
    d = np.abs(imgs[c].astype(int)-imgs["none"].astype(int)).mean()
    ax[1,j].set_title(f"{c}  |d|={d:.1f}", fontsize=11)

fig.suptitle("static vs dynamic masking — equal area (33.9% each), letterbox padding excluded",
             fontsize=13)
plt.tight_layout(rect=[0,0,1,0.95])
p = RES / "dyn_masks.png"; plt.savefig(p, dpi=130); print("저장:", p)
