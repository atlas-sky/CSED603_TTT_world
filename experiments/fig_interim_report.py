"""중간 보고서(TTT_for_WAM_interim_latex) 의 Figure 2, 5.

  fig2_severity.{pdf,png}         A1: 강도 L1–L5 별 성공률 (카메라 · 이미지 노이즈), 짝지은 clean 기준선
  fig5_replay_dynamics.{pdf,png}  A2: 앞선 갱신 횟수별 frozen 대비 오차 변화 (모듈별), 남은 에피소드 수

Figure 2 의 숫자는 보고서 §4.2 본문 값이다 (레벨당 48 에피소드, clean 은 240 에피소드 기준).
Figure 5 는 results/replay_ttt/cam_test 의 청크별 기록에서 바로 만든다.

  python experiments/fig_interim_report.py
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

OUT = REPO / "results/interim_figures"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, GRAY, AQUA = "#2a78d6", "#eb6834", "#9a9893", "#1baf7a"
COL_W = 3.4   # 한 단 폭 (inch)
plt.rcParams.update({
    "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "legend.fontsize": 6.8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "axes.linewidth": 0.6, "pdf.fonttype": 42,
})


def wilson(p, n, z=1.96):
    """이항 비율의 Wilson 95% 구간 (작은 n 에서 정규 근사보다 안정적)."""
    d = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / d
    return c - h, c + h


def fig2():
    levels = np.arange(1, 6)
    series = [("Camera", BLUE, "o", [21, 15, 15, 10, 4]), ("Image noise", ORANGE, "s", [42, 42, 33, 23, 12])]
    clean, n_clean, n_level = 53.3, 240, 48
    fig, ax = plt.subplots(figsize=(COL_W, 2.2))
    lo, hi = wilson(clean / 100, n_clean)
    ax.axhspan(100 * lo, 100 * hi, color=GRAY, alpha=0.18, lw=0)
    ax.axhline(clean, color=GRAY, lw=1.2, ls="--")
    ax.text(5.15, clean, "Clean", va="center", ha="left", color=MUTED, fontsize=7)
    for (name, color, marker, vals), dx in zip(series, (-0.06, 0.06)):   # 오차 막대가 겹치지 않게 살짝 비킨다
        p = np.array(vals) / 100
        l, h = wilson(p, n_level)
        ax.errorbar(levels + dx, 100 * p, yerr=[100 * (p - l), 100 * (h - p)], color=color, marker=marker, ms=4,
                    lw=1.6, capsize=2, elinewidth=0.8, label=name)
        ax.text(5.15, vals[-1], name, va="center", ha="left", color=INK, fontsize=7)
    ax.set_xticks(levels, [f"L{i}" for i in levels])
    ax.set_xlim(0.7, 6.1)
    ax.set_ylim(0, 65)
    ax.set_xlabel("Severity level")
    ax.set_ylabel("Success (%)")
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2)
    fig.tight_layout(pad=0.3)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig2_severity.{ext}", dpi=300)
    plt.close(fig)


def curve(p, metric, ks, rng, n_boot=2000):
    """앞선 갱신 횟수 k 마다 Σ adapted / Σ frozen − 1 (%), 에피소드 부트스트랩 95% 구간."""
    eps = sorted({(t, e) for t, e in zip(p.task, p.ep)})
    by = {e: g.set_index("k") for e, g in p.groupby(["task", "ep"])}
    num = np.array([[by[e][metric].get(k, np.nan) for k in ks] for e in eps])
    den = np.array([[by[e][f"b_{metric}"].get(k, np.nan) for k in ks] for e in eps])

    def rel(idx):
        return 100 * (np.nansum(num[idx], 0) / np.nansum(den[idx], 0) - 1)
    boot = np.stack([rel(rng.integers(0, len(eps), len(eps))) for _ in range(n_boot)])
    return rel(np.arange(len(eps))), *np.percentile(boot, [2.5, 97.5], axis=0)


def fig5():
    p = paired(load(REPO / "results/replay_ttt/cam_test"), ["act_mse", "fd_mse"])
    # 표 4 의 세 행과 같은 설정 (괄호 = 청크당 갱신 크기)
    mods = [("id:action:all:0.0003", "MM-DiT", GRAY, "o"),
            ("id:vlm:all:0.0001", "Qwen LLM", ORANGE, "s"),
            ("id:vit:all:0.001", "Qwen-VL ViT", BLUE, "D")]
    n_ep = p[p.cfg == mods[0][0]].groupby("k").size()
    ks = [k for k in n_ep.index if n_ep[k] >= 24]   # 남은 에피소드가 24 개(1/3) 미만인 위치는 그리지 않는다
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(3, 1, figsize=(COL_W, 4.3), sharex=True, gridspec_kw={"height_ratios": [1, 1, 0.42]})
    for ax, metric, ylabel in ((axes[0], "act_mse", "Action MSE\nchange (%)"), (axes[1], "fd_mse", "Scene error\nchange (%)")):
        for cfg, label, color, marker in mods:
            mid, lo, hi = curve(p[p.cfg == cfg], metric, ks, rng)
            ax.fill_between(ks, lo, hi, color=color, alpha=0.15, lw=0)
            ax.plot(ks, mid, color=color, lw=1.4, marker=marker, ms=3, label=label)
        ax.axhline(0, color=MUTED, lw=0.7)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
    axes[0].text(ks[0], axes[0].get_ylim()[1], "Frozen = 0", va="top", ha="left", color=MUTED, fontsize=6.5)
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=6.5)
    axes[2].bar(ks, [n_ep[k] for k in ks], color=GRAY, width=0.7)
    axes[2].set_ylabel("Episodes")
    axes[2].set_ylim(0, 80)
    axes[2].set_yticks([0, 36, 72])
    axes[2].set_xlabel("Number of previous updates")
    axes[2].set_xticks(ks)
    fig.tight_layout(pad=0.3, h_pad=0.4)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig5_replay_dynamics.{ext}", dpi=300)
    plt.close(fig)
    return ks, n_ep


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fig2()
    ks, n_ep = fig5()
    print("fig5 positions", ks[0], "-", ks[-1], "episodes", [int(n_ep[k]) for k in ks])


if __name__ == "__main__":
    main()
