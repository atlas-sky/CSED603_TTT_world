"""중간 보고서 실패 예시 그림 (failure_task{1,2,3}.png): 같은 태스크 · 장면 · seed 에서 frozen LDA 의 clean 과 카메라 이동 rollout.

closed-loop 기록(results/rollouts/cl_clean_frozen, cl_cam_frozen)은 장면 난수를 seed 로 고정해 두 조건이 같은 장면에서
시작한다. clean 은 성공하고 카메라 이동은 실패한 쌍에서, 열마다 같은 시점(청크 경계, 0.8 초)의 정책 입력 화면을 위아래로
놓는다. "갈라짐" 은 두 rollout 의 관절 상태 차이가 처음 0.25 rad 를 넘은 청크다.

  python experiments/fig_failure_examples.py [--out results/interim_figures]
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
ROLL = REPO / "results/rollouts"
PICKS = [   # (태스크, seed) — clean 성공 · 카메라 이동 실패, 서로 다른 태스크 종류
    ("PnPCanToDrawerClose", 4),
    ("PosttrainPnPNovelFromPlacematToPlateSplitA", 7),
    ("PosttrainPnPNovelFromTrayToCardboardboxSplitA", 4),
]
DIVERGE_RAD = 0.25
CHUNK_S = 16 / 20
INK, MUTED, ACCENT, GOOD = "#0b0b0b", "#52514e", "#eb6834", "#1f7a5c"
plt.rcParams.update({"font.size": 6.5, "pdf.fonttype": 42})


def panel(task: str, seed: int, out: Path):
    c = np.load(ROLL / "cl_clean_frozen" / task / f"ep{seed:03d}.npz")
    s = np.load(ROLL / "cl_cam_frozen" / task / f"ep{seed:03d}.npz")
    assert c["success"].any() and not s["success"].any(), (task, seed)
    ks = int(np.argmax(c["success"]))
    d = np.abs(c["state"][:, 1] - s["state"][:, 1]).max(1)
    kd = int(np.argmax(d > DIVERGE_RAD))
    K = min(len(c["action"]), len(s["action"]))
    cols = [0, kd, (kd + ks) // 2, ks, min(ks + 6, K - 1)]
    notes = {kd: ("diverges", ACCENT), ks: ("clean succeeds", GOOD)}

    fig, axes = plt.subplots(2, len(cols), figsize=(3.3, 1.62), gridspec_kw={"wspace": 0.04, "hspace": 0.06})
    for j, k in enumerate(cols):
        for i, (rec, label) in enumerate(((c, "Clean"), (s, "Camera"))):
            ax = axes[i, j]
            ax.imshow(rec["curr"][k])
            ax.set_xticks([]), ax.set_yticks([])
            note = notes.get(k)
            for sp in ax.spines.values():
                sp.set_color(note[1] if note and k == kd else "#c9cdd2")
                sp.set_linewidth(1.4 if note and k == kd else 0.5)
            if j == 0:
                ax.set_ylabel(label, fontsize=6.5, color=INK, labelpad=2)
        head = f"{k * CHUNK_S:.1f} s"
        note = notes.get(k)
        axes[0, j].set_title(head + (f"\n{note[0]}" if note else "\n "), fontsize=6, color=note[1] if note else MUTED,
                             pad=2, linespacing=1.1)
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)
    return str(c["lang"]).replace("unlocked_waist: ", ""), kd, ks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=REPO / "results/interim_figures")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for i, (task, seed) in enumerate(PICKS, 1):
        lang, kd, ks = panel(task, seed, args.out / f"failure_task{i}.png")
        print(f"task{i}: {task} seed {seed} | diverges {kd * CHUNK_S:.1f} s, clean succeeds {ks * CHUNK_S:.1f} s | {lang}")


if __name__ == "__main__":
    main()
