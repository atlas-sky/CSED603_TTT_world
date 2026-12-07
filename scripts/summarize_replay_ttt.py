"""experiments/replay_ttt.py 결과 집계.

청크마다 같은 노이즈로 frozen 과 비교한 paired 차이를 에피소드별로 평균낸 뒤, 에피소드 간
평균 ± 표준오차를 낸다 (같은 에피소드의 청크끼리는 독립이 아니므로 에피소드가 단위다).
상대 변화는 Σ(설정) / Σ(frozen) - 1.

  python scripts/summarize_replay_ttt.py results/replay_ttt/<run> [--metrics fd_mse act_mse] [--by-k] [--query ...]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

# 낮을수록 좋은 지표. *_cos 만 높을수록 좋다.
DEFAULT = ["fd_mse", "fd_cos", "vg_mse", "act_mse", "fd_loss", "vg_loss", "pol_loss", "id_loss"]


def load(run: Path) -> pd.DataFrame:
    rows = [json.loads(line) for f in sorted(run.glob("shard*.jsonl")) for line in open(f)]
    return pd.DataFrame(rows)


def paired(df: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    base = df[df.cfg == "frozen"].set_index(["task", "ep", "k"])[metrics]
    out = []
    for cfg, g in df[(df.cfg != "frozen") & (df.k >= 1)].groupby("cfg"):
        g = g.set_index(["task", "ep", "k"])
        b = base.loc[g.index]
        d = g[metrics] - b.values
        d.columns = [f"d_{m}" for m in metrics]
        b = b.add_prefix("b_")
        out.append(pd.concat([g[metrics + ["drift"]], b, d], axis=1).assign(cfg=cfg).reset_index())
    return pd.concat(out) if out else pd.DataFrame()


def summarize(p: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    per_ep = p.groupby(["cfg", "task", "ep"]).mean(numeric_only=True)
    rows = []
    for cfg, g in per_ep.groupby(level="cfg"):
        r = {"cfg": cfg, "n_ep": len(g), "drift": g["drift"].mean()}
        for m in metrics:
            d = g[f"d_{m}"]
            r[f"{m}"] = g[m].mean()
            r[f"{m}_d"] = d.mean()
            r[f"{m}_se"] = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else np.nan
            r[f"{m}_rel"] = 100 * (g[m].sum() / g[f"b_{m}"].sum() - 1)
            r[f"{m}_win"] = (d > 0).mean() if m.endswith("_cos") else (d < 0).mean()
        rows.append(r)
    return pd.DataFrame(rows).set_index("cfg")


def fmt_table(s: pd.DataFrame, base: pd.Series, metrics: list[str]) -> str:
    head = "| 설정 | n_ep | ‖ΔW‖/‖W‖ | " + " | ".join(metrics) + " |"
    sep = "|" + "---|" * (3 + len(metrics))
    lines = [head, sep, "| frozen | {} | — | ".format(int(base["n_ep"])) +
             " | ".join(f"{base[m]:.4g}" for m in metrics) + " |"]
    for cfg, r in s.iterrows():
        cells = []
        for m in metrics:
            if m.endswith("_cos"):
                cells.append(f"{r[f'{m}_d']:+.4f} ± {r[f'{m}_se']:.4f}")
            else:
                se_rel = 100 * r[f"{m}_se"] / base[m] if base[m] else np.nan
                cells.append(f"{r[f'{m}_rel']:+.1f}% ± {se_rel:.1f}")
        lines.append(f"| {cfg} | {int(r['n_ep'])} | {r['drift']:.2e} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--metrics", nargs="*", default=DEFAULT)
    ap.add_argument("--by-k", action="store_true", help="청크 위치별 변화(에피소드 앞/중/뒤)")
    ap.add_argument("--csv", type=Path, help="설정별 요약을 csv 로도 저장")
    ap.add_argument("--query", help='행 필터 (pandas query). rollout 예) "after_success == False", "success == False"')
    args = ap.parse_args()

    df = load(args.run)
    if "diverged" in df:
        bad = df[df.diverged == True]  # noqa: E712
        for _, r in bad.iterrows():
            print(f"발산: {r.cfg} {r.task} ep{r.ep}")
        df = df[df.diverged != True]  # noqa: E712
    if args.query:
        df = df.query(args.query)
        print(f"필터: {args.query}")
    metrics = [m for m in args.metrics if m in df]
    p = paired(df, metrics)
    s = summarize(p, metrics)
    fr = df[df.cfg == "frozen"].groupby(["task", "ep"]).mean(numeric_only=True)
    base = fr[metrics].mean()
    base["n_ep"] = len(fr)
    if "copy_mse" in fr:
        print(f"참고: 정지 예측(o_t 그대로) copy_mse={fr.copy_mse.mean():.4g}, copy_cos={fr.copy_cos.mean():.4f}")
    print("값: frozen 은 절대값, 나머지는 frozen 대비 (mse/loss: 상대 변화 %, cos: 절대 차이). ± 는 에피소드 간 표준오차.\n")
    print(fmt_table(s, base, metrics))

    if args.by_k:
        p["pos"] = pd.cut(p.k / p.groupby(["task", "ep"]).k.transform("max"), [0, 1 / 3, 2 / 3, 1],
                          labels=["앞", "중", "뒤"], include_lowest=True)
        for m in metrics:
            t = p.groupby(["cfg", "pos"], observed=True).apply(
                lambda g: 100 * (g[m].sum() / g[f"b_{m}"].sum() - 1), include_groups=False).unstack()
            print(f"\n{m}: 에피소드 위치별 상대 변화 %\n{t.round(1).to_string()}")
    if args.csv:
        s.to_csv(args.csv)


if __name__ == "__main__":
    main()
