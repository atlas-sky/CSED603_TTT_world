"""Replay TTT 결과 그림 (docs/replay_ttt_results.md 용).

  q1.png  정답(Q1)별 다음 청크 예측 오차 변화 — 행: 장면 / 행동, 열: clean / light / camera (test)
  q2.png  fd 정답에서 W_down 위치(Q2)별 장면 오차 변화 (test)
  lr.png  스텝 크기별 장면 오차 변화 (dev)

  python experiments/fig_replay_ttt.py
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from summarize_replay_ttt import load, paired, summarize  # noqa: E402

RES = REPO / "results/replay_ttt"
CONDS = {"clean": "", "light": "_light", "camera": "_camera"}
TARGETS = ["recon", "vg", "fd", "id"]
# dev 에서 고른 스텝 (docs/replay_ttt_results.md §3)
LR = {
    "clean": {"recon": "0.0001", "vg": "0.0001", "fd": "0.0001", "id": "0.0003"},
    "light": {"recon": "0.0001", "vg": "0.0003", "fd": "0.0003", "id": "0.0003"},
    "camera": {"recon": "0.0003", "vg": "0.001", "fd": "0.001", "id": "0.001"},
}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]   # 고정 순서: recon, vg, fd, id
MARKERS = ["o", "s", "^", "D"]

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11,
})


def summary(run: str, metrics) -> pd.DataFrame:
    df = load(RES / run)
    return summarize(paired(df, metrics), metrics)


def se_rel(s, m, base):
    return 100 * s[f"{m}_se"] / base


def frozen_mean(run, m):
    df = load(RES / run)
    return df[df.cfg == "frozen"].groupby(["task", "ep"])[m].mean().mean()


def hbar(ax, labels, vals, errs):
    y = np.arange(len(labels))[::-1]
    ax.barh(y, vals, height=0.55, color=SERIES[0], xerr=errs, error_kw=dict(ecolor=MUTED, lw=1, capsize=2))
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_yticks(y, labels)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)


def fig_q1():
    rows = [("fd_mse", "scene prediction error change (%)"), ("act_mse", "action error change (%)")]
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.2), sharey=True)
    for j, (cond, suf) in enumerate(CONDS.items()):
        s = summary(f"test{suf}", [m for m, _ in rows])
        for i, (m, xlabel) in enumerate(rows):
            base = frozen_mean(f"test{suf}", m)
            names = [f"{t}:both:all:{LR[cond][t]}" for t in TARGETS]
            hbar(axes[i, j], TARGETS, [s.loc[n, f"{m}_rel"] for n in names],
                 [se_rel(s.loc[n], m, base) for n in names])
            axes[i, j].set_xlabel(xlabel)
        axes[0, j].set_title(cond)
    lim = max(abs(a.get_xlim()[0]) for a in axes[1])
    for a in axes[1]:
        a.set_xlim(-max(lim, 3), max(lim, 3))
    fig.tight_layout()
    fig.savefig(RES / "q1.png", dpi=160)


def fig_q2():
    places = ["both:all", "both:late", "both:early", "image:all", "image:late", "image:early", "action:all"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), sharey=True)
    for j, (cond, suf) in enumerate(CONDS.items()):
        s = summary(f"test{suf}", ["fd_mse"])
        base = frozen_mean(f"test{suf}", "fd_mse")
        names = [f"fd:{p}:{LR[cond]['fd']}" for p in places]
        hbar(axes[j], places, [s.loc[n, "fd_mse_rel"] for n in names], [se_rel(s.loc[n], "fd_mse", base) for n in names])
        axes[j].set_title(cond)
        axes[j].set_xlabel("scene prediction error change (%)")
    fig.tight_layout()
    fig.savefig(RES / "q2.png", dpi=160)


def fig_lr():
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for j, (cond, suf) in enumerate(CONDS.items()):
        s = summary(f"dev{suf}", ["fd_mse"])
        if cond == "camera":
            s = pd.concat([s, summary("dev_camera_x", ["fd_mse"])])
        ax = axes[j]
        ends = []
        for k, t in enumerate(TARGETS):
            rows = [(float(n.split(":")[3]), r["fd_mse_rel"]) for n, r in s.iterrows()
                    if n.startswith(f"{t}:both:all:") and n.count(":") == 3]
            x, y = zip(*sorted(rows))
            ax.plot(x, y, color=SERIES[k], marker=MARKERS[k], ms=5, lw=2, label=t)
            ends.append([y[-1], x[-1], t])
        # 끝점 라벨이 겹치지 않게 세로로 벌린다 (축 높이의 7%)
        lo, hi = ax.get_ylim()
        gap = 0.07 * (hi - lo)
        ends.sort()
        for a, b in zip(ends, ends[1:]):
            b[0] = max(b[0], a[0] + gap)
        for y, x, t in ends:
            ax.annotate(t, (x, y), xytext=(5, 0), textcoords="offset points", va="center", color=INK, fontsize=9)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_xscale("log")
        ax.set_title(cond)
        ax.set_xlabel("step size  ‖ΔW‖ / ‖W‖ per chunk")
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("scene prediction error change (%)")
    axes[0].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(RES / "lr.png", dpi=160)


if __name__ == "__main__":
    fig_lr()
    if all((RES / f"test{s}").exists() for s in CONDS.values()):
        fig_q1()
        fig_q2()
