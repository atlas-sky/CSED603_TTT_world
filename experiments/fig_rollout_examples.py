"""카메라 이동 실험의 예시 에피소드 그림 (docs/camshift_vlm_ttt_results.md, 발표용).

cam_test 결과에서 id → ViT 의 행동 오차 변화가 가장 좋은 · 중간 · 가장 나쁜 에피소드를 하나씩 골라,
frozen / TTT 를 replay 때와 같은 시드로 다시 돌리며 예측을 기록하고 그린다.

  actions_<label>.png  화면 띠 + 관절 두 개의 행동 궤적(전문가 / frozen / TTT) + 청크별 행동 오차
  scene_<label>.png    세 시점의 실제 다음 화면과 DINO 특징(실제 / frozen / TTT), 청크별 장면 오차
  <label>.npz          그림에 쓴 예측 전부

  python experiments/fig_rollout_examples.py            # 예측 생성 + 그림 (GPU 1장, ≈ 5분)
  python experiments/fig_rollout_examples.py --plot-only
"""

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "experiments"), str(REPO / "scripts")]
OUT = REPO / "results/replay_ttt/examples"
ACT_CFG, SCENE_CFG = "id:vit:all:0.001", "fd:both:all:0.001"
JOINTS = [("left arm", 7), ("right arm", 7), ("left hand", 6), ("right hand", 6), ("waist", 3)]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
FROZEN, TTT_ID, TTT_FD = "#9a9893", "#2a78d6", "#eb6834"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11, "legend.frameon": False,
})


def joint_name(d: int) -> str:
    for name, n in JOINTS:
        if d < n:
            return f"{name}, joint {d + 1}"
        d -= n
    raise ValueError(d)


def pick_episodes() -> dict:
    from summarize_replay_ttt import load, paired
    p = paired(load(REPO / "results/replay_ttt/cam_test"), ["act_mse"])
    g = p[p.cfg == ACT_CFG].groupby(["task", "ep"])[["act_mse", "b_act_mse"]].mean()
    rel = (100 * (g.act_mse / g.b_act_mse - 1)).sort_values()
    return {"best": rel.index[0], "median": rel.index[len(rel) // 2], "worst": rel.index[-1]}, rel


def generate(label: str, task: str, ep: int):
    import torch
    import replay_ttt as R
    from ttt.adapters import lda_dit as L

    global MODEL
    if "MODEL" not in globals():
        MODEL = L.load_model(str(R.CKPT), str(REPO / "pretrained"), "/tmp/lda_ckpt_view_fig_examples")
    model = MODEL
    stats = model.norm_stats["gr1"]["action"]
    frames, steps, lang, _ = R.demo_steps(task, ep, stats, R.H, "camera", heldout=True)
    chunks = R.build_chunks(model, frames, steps, lang, 1000, 138)
    key = (task, ep)

    frozen, rows = [], {}
    for ch in chunks[1:]:
        r = R.evaluate(model, ch, R.seed_of(*key, ch.k), 4, 8, record=frozen)
        rows.setdefault("frozen", []).append((ch.k, r["act_mse"], r["fd_mse"]))
    recs = {}
    for cfg in (ACT_CFG, SCENE_CFG):
        rec = []
        args = SimpleNamespace(samples=4, draws=8, update_draws=16, inner_steps=1, record=rec)
        out = R.run_config(model, chunks, R.Cfg.parse(cfg), args, key)
        rows[cfg] = [(r["k"], r["act_mse"], r["fd_mse"]) for r in out]
        recs[cfg] = rec
    np.savez_compressed(
        OUT / f"{label}.npz", task=task, ep=ep, lang=lang,
        t=np.array([s["t"] for s in steps]),
        curr=np.stack([frames[s["curr"]] for s in steps]), nxt=np.stack([frames[s["next"]] for s in steps]),
        act=np.stack([s["act"] for s in steps]), z_true=torch.cat([c.z_next for c in chunks]).cpu().numpy(),
        z_frozen=torch.stack([r["z_fd"] for r in frozen]).numpy(),
        a_frozen=torch.stack([r["act"] for r in frozen]).numpy()[..., :29],
        z_fd=torch.stack([r["z_fd"] for r in recs[SCENE_CFG]]).numpy(),
        a_id=torch.stack([r["act"] for r in recs[ACT_CFG]]).numpy()[..., :29],
        **{f"rows_{n.replace(':', '_')}": np.array(v) for n, v in rows.items()},
    )
    print(f"{label}: {task} ep{ep}, {len(chunks)} chunks", flush=True)


def pca_rgb(z_true: np.ndarray, *zs: np.ndarray) -> list[np.ndarray]:
    """DINO patch 토큰(196 = 14x14)을 실제 다음 장면들로 맞춘 PCA 세 성분으로 색칠한다. 모든 패널이 같은 기준."""
    patches = z_true[:, -196:].reshape(-1, z_true.shape[-1])
    mu = patches.mean(0)
    _, _, vt = np.linalg.svd(patches - mu, full_matrices=False)
    proj = (patches - mu) @ vt[:3].T
    lo, hi = np.percentile(proj, 1, axis=0), np.percentile(proj, 99, axis=0)

    def rgb(z):
        p = ((z[-196:] - mu) @ vt[:3].T - lo) / (hi - lo)
        return np.clip(p, 0, 1).reshape(14, 14, 3)
    return [[rgb(z) for z in group] for group in (z_true, *zs)]


def plot(label: str):
    d = np.load(OUT / f"{label}.npz")
    t, act, K = d["t"] / 20.0, d["act"], len(d["t"])
    rows = {n: d[f"rows_{n.replace(':', '_')}"] for n in ("frozen", ACT_CFG, SCENE_CFG)}

    # ---- 행동
    var = act.reshape(-1, act.shape[-1]).var(0)
    dims = np.argsort(var)[::-1][:2]
    fig = plt.figure(figsize=(11, 7.6))
    gs = fig.add_gridspec(4, 6, height_ratios=[1.15, 1, 1, 0.9], hspace=0.55, wspace=0.08)
    for j, k in enumerate(np.linspace(0, K - 1, 6).round().astype(int)):
        ax = fig.add_subplot(gs[0, j])
        ax.imshow(d["curr"][k])
        ax.set_axis_off()
        ax.set_title(f"{t[k]:.1f} s", fontsize=9, color=MUTED)
    for i, dim in enumerate(dims):
        ax = fig.add_subplot(gs[1 + i, :])
        tt = (d["t"][:, None] + np.arange(16)[None]) / 20.0
        ax.plot(tt.ravel(), act[:, :, dim].ravel(), color=INK, lw=2, label="expert")
        for k in range(1, K):   # 청크마다 예측한 16스텝을 그 자리에 그린다
            ax.plot(tt[k], d["a_frozen"][k - 1, :, dim], color=FROZEN, lw=2, label="frozen" if k == 1 else None)
            ax.plot(tt[k], d["a_id"][k - 1, :, dim], color=TTT_ID, lw=2, label="TTT (id → ViT)" if k == 1 else None)
        ax.set_ylabel(f"{joint_name(int(dim))}\n(normalized)")
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        if i == 0:
            ax.legend(loc="upper left", ncol=3, fontsize=9)
        ax.tick_params(labelbottom=(i == 1))
    ax = fig.add_subplot(gs[3, :])
    for n, c, lab in (("frozen", FROZEN, "frozen"), (ACT_CFG, TTT_ID, "TTT (id → ViT)")):
        r = rows[n]
        ax.plot(t[r[:, 0].astype(int)], r[:, 1], color=c, lw=2, marker="o", ms=4, label=lab)
    ax.set_ylabel("action error\n(MSE)")
    ax.set_xlabel("time (s)")
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", ncol=2, fontsize=9)
    fig.savefig(OUT / f"actions_{label}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- 장면
    true, frozen, fd = pca_rgb(d["z_true"], d["z_frozen"], d["z_fd"])
    ks = np.linspace(1, K - 1, 3).round().astype(int)
    fig = plt.figure(figsize=(9, 9.2))
    gs = fig.add_gridspec(4, 4, height_ratios=[1, 1, 1, 0.8], hspace=0.35, wspace=0.06)
    heads = ["actual next frame", "actual (DINO)", "frozen", "TTT (fd → MM-DiT)"]
    for i, k in enumerate(ks):
        panels = [d["nxt"][k], true[k], frozen[k - 1], fd[k - 1]]
        for j, img in enumerate(panels):
            ax = fig.add_subplot(gs[i, j])
            ax.imshow(img, interpolation="nearest" if j else "antialiased")
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0:
                ax.set_title(heads[j], fontsize=10)
            if j == 0:
                ax.set_ylabel(f"{t[k] + 0.8:.1f} s", color=MUTED)
    ax = fig.add_subplot(gs[3, :])
    for n, c, lab in (("frozen", FROZEN, "frozen"), (SCENE_CFG, TTT_FD, "TTT (fd → MM-DiT)")):
        r = rows[n]
        ax.plot(t[r[:, 0].astype(int)], r[:, 2], color=c, lw=2, marker="o", ms=4, label=lab)
    ax.set_ylabel("scene error\n(MSE)")
    ax.set_xlabel("time (s)")
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", ncol=2, fontsize=9)
    fig.savefig(OUT / f"scene_{label}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    picks, rel = pick_episodes()
    for label, (task, ep) in picks.items():
        print(f"{label}: {task} ep{ep}  id → ViT 행동 오차 {rel[(task, ep)]:+.1f}%")
        if not args.plot_only:
            generate(label, task, ep)
        plot(label)


if __name__ == "__main__":
    main()
