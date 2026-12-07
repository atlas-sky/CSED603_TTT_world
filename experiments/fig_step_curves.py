"""카메라 이동 실험(cam_test)에서 청크마다 오차가 어떻게 변하는지 그린다. 저장된 결과만 쓴다 (GPU 불필요).

  step_curves.png    청크 위치별 frozen 대비 오차 변화 (72 에피소드, 에피소드 부트스트랩 95% 구간)
  step_episodes.png  에피소드 세 개의 청크별 행동 오차 (frozen vs TTT)

  python experiments/fig_step_curves.py
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from summarize_replay_ttt import load, paired  # noqa: E402

RUN = REPO / "results/replay_ttt/cam_test"
OUT = REPO / "results/replay_ttt/examples"
CHUNK_S = 16 / 20   # 청크 하나 = 16 스텝 @ 20 Hz
MIN_EP = 24         # 이만큼 에피소드가 남아 있는 청크 위치까지만 그린다 (에피소드 길이가 제각각이다)
# 고정 순서의 색. MM-DiT 는 기준선이라 회색.
SERIES = [
    ("id:action:all:0.0003", "MM-DiT (0.03%)", "#9a9893", "o"),
    ("id:vlm:all:0.0001", "Qwen LLM (0.01%)", "#eb6834", "s"),
    ("id:vit:all:0.0003", "Qwen-VL ViT (0.03%)", "#1baf7a", "^"),
    ("id:vit:all:0.001", "Qwen-VL ViT (0.1%)", "#2a78d6", "D"),
]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11, "legend.frameon": False,
})


def curve(p, metric, rng, n_boot=1000):
    """청크 위치 k 마다 Σ TTT / Σ frozen − 1 (%), 에피소드를 다시 뽑는 부트스트랩 95% 구간."""
    eps = p[["task", "ep"]].drop_duplicates().apply(tuple, axis=1).tolist()
    by_ep = {e: g.set_index("k") for e, g in p.groupby(["task", "ep"])}
    ks = [k for k in sorted(p.k.unique()) if (p.k == k).sum() >= MIN_EP]
    num = np.array([[by_ep[e][metric].get(k, np.nan) for k in ks] for e in eps])
    den = np.array([[by_ep[e][f"b_{metric}"].get(k, np.nan) for k in ks] for e in eps])

    def rel(idx):
        return 100 * (np.nansum(num[idx], 0) / np.nansum(den[idx], 0) - 1)
    mid = rel(np.arange(len(eps)))
    boot = np.stack([rel(rng.integers(0, len(eps), len(eps))) for _ in range(n_boot)])
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    return np.array(ks), mid, lo, hi


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = load(RUN)
    p = paired(df, ["act_mse", "fd_mse"])
    rng = np.random.default_rng(0)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharex=True)
    for ax, metric, title in ((axes[0], "act_mse", "action error"), (axes[1], "fd_mse", "scene error")):
        ends = []
        for cfg, label, color, marker in SERIES:
            ks, mid, lo, hi = curve(p[p.cfg == cfg], metric, rng)
            t = ks * CHUNK_S
            ax.fill_between(t, lo, hi, color=color, alpha=0.15, lw=0)
            ax.plot(t, mid, color=color, lw=2, marker=marker, ms=4, label=label)
            ends.append([mid[-1], t[-1], label])
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_title(title)
        ax.set_xlabel("time in episode (s)")
        ax.set_ylabel("change vs. frozen (%)")
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    axes[0].legend(loc="lower left", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "step_curves.png", dpi=160)
    plt.close(fig)

    # 에피소드 세 개: id → ViT (0.1%) 의 에피소드 행동 오차 변화가 가장 좋은 · 중간 · 가장 나쁜 것
    cfg = "id:vit:all:0.001"
    g = p[p.cfg == cfg].groupby(["task", "ep"])[["act_mse", "b_act_mse"]].sum()
    rel = (100 * (g.act_mse / g.b_act_mse - 1)).sort_values()
    picks = [("largest gain", rel.index[0]), ("median", rel.index[len(rel) // 2]), ("worst", rel.index[-1])]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, (name, (task, ep)) in zip(axes, picks):
        e = p[(p.cfg == cfg) & (p.task == task) & (p.ep == ep)].sort_values("k")
        t = e.k * CHUNK_S
        ax.plot(t, e.b_act_mse, color="#9a9893", lw=2, marker="o", ms=4, label="frozen")
        ax.plot(t, e.act_mse, color="#2a78d6", lw=2, marker="D", ms=4, label="Qwen-VL ViT (0.1%)")
        ax.set_title(f"{name} ({rel[(task, ep)]:+.0f}%)")
        ax.set_xlabel("time in episode (s)")
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("action error (MSE)")
    axes[0].legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "step_episodes.png", dpi=160)
    plt.close(fig)
    for name, (task, ep) in picks:
        print(f"{name}: {task} ep{ep} {rel[(task, ep)]:+.1f}%")
    print("episodes per chunk index:", p[p.cfg == cfg].groupby("k").size().to_dict())


if __name__ == "__main__":
    main()
