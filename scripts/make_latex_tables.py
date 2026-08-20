"""실험 결과를 LaTeX 표로 낸다.

  table 1: RoboCasa-GR1 24태스크 재현 (우리 vs 논문 TABLE VI)
  table 2: 관측 마스킹 ablation (시드별 + 평균)
"""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

# arXiv 2602.12215 TABLE VI, LDA 열 (%)
PAPER = {
    "PnPBottleToCabinetClose": 76, "PnPCanToDrawerClose": 71, "PnPCupToDrawerClose": 41,
    "PnPMilkToMicrowaveClose": 52, "PnPPotatoToMicrowaveClose": 41, "PnPWineToCabinetClose": 57,
    "PosttrainPnPNovelFromCuttingboardToBasketSplitA": 65,
    "PosttrainPnPNovelFromCuttingboardToCardboardboxSplitA": 69,
    "PosttrainPnPNovelFromCuttingboardToPanSplitA": 75,
    "PosttrainPnPNovelFromCuttingboardToPotSplitA": 61,
    "PosttrainPnPNovelFromCuttingboardToTieredbasketSplitA": 51,
    "PosttrainPnPNovelFromPlacematToBasketSplitA": 53,
    "PosttrainPnPNovelFromPlacematToBowlSplitA": 55,
    "PosttrainPnPNovelFromPlacematToPlateSplitA": 59,
    "PosttrainPnPNovelFromPlacematToTieredshelfSplitA": 24,
    "PosttrainPnPNovelFromPlateToBowlSplitA": 53,
    "PosttrainPnPNovelFromPlateToCardboardboxSplitA": 43,
    "PosttrainPnPNovelFromPlateToPanSplitA": 55,
    "PosttrainPnPNovelFromPlateToPlateSplitA": 61,
    "PosttrainPnPNovelFromTrayToCardboardboxSplitA": 65,
    "PosttrainPnPNovelFromTrayToPlateSplitA": 63,
    "PosttrainPnPNovelFromTrayToPotSplitA": 55,
    "PosttrainPnPNovelFromTrayToTieredbasketSplitA": 51,
    "PosttrainPnPNovelFromTrayToTieredshelfSplitA": 33,
}
PAPER_AVG = 55.4


def pretty(name: str) -> str:
    """긴 env 이름을 표에 들어갈 형태로 줄인다."""
    n = name.replace("PosttrainPnPNovelFrom", "").replace("SplitA", "").replace("PnP", "")
    m = re.match(r"(.+?)To(.+?)(Close)?$", n)
    if m:
        return f"{m.group(1)} $\\rightarrow$ {m.group(2)}"
    return n


def read_rate(log: Path) -> float | None:
    if not log.exists():
        return None
    m = re.findall(r"Success rate:\s*([0-9.]+)", log.read_text(errors="ignore"))
    return float(m[-1]) * 100 if m else None


def se(p_pct: float, n: int) -> float:
    p = p_pct / 100.0
    return 100.0 * math.sqrt(max(p * (1 - p), 1e-9) / n)


# ------------------------------------------------------------------ table 1
def table_reproduction(res_root: Path, n_ep: int = 50) -> str:
    rows = []
    for task, paper in PAPER.items():
        r = read_rate(res_root / f"{task}_GR1ArmsAndWaistFourierHands_Env" / "sim.log")
        if r is not None:
            rows.append((pretty(task), r, paper, r - paper))
    ours = sum(r[1] for r in rows) / len(rows)
    papr = sum(r[2] for r in rows) / len(rows)

    L = [
        r"\begin{table}[t]", r"\centering", r"\small",
        rf"\caption{{Reproduction of LDA-1B on RoboCasa-GR1 ({len(rows)} tasks, "
        rf"{n_ep} episodes each). Paper numbers are from Table~VI of arXiv:2602.12215. "
        rf"Per-task standard error is $\approx{se(50, n_ep):.1f}$pp.}}",
        r"\label{tab:reproduction}",
        r"\begin{tabular}{lrrr}", r"\toprule",
        r"Task & Ours & Paper & $\Delta$ \\", r"\midrule",
    ]
    for name, o, p, d in rows:
        L.append(rf"{name} & {o:.1f} & {p:.1f} & {d:+.1f} \\")
    L += [
        r"\midrule",
        rf"\textbf{{Average}} & \textbf{{{ours:.1f}}} & \textbf{{{papr:.1f}}} & "
        rf"\textbf{{{ours - papr:+.1f}}} \\",
        r"\bottomrule", r"\end{tabular}", r"\end{table}",
    ]
    return "\n".join(L)


# ------------------------------------------------------------------ table 2
LABEL = {"none": "No mask (baseline)", "static": "Mask static regions",
         "dynamic": "Mask dynamic regions"}


def table_masking(root: Path, seeds: list[int], n_ep: int = 50) -> str:
    data = {}
    for mode in ("none", "static", "dynamic"):
        data[mode] = {s: read_rate(root / f"{mode}_seed{s}" / "sim.log") for s in seeds}

    def stats(vals):
        v = [x for x in vals if x is not None]
        if not v:
            return None, None, 0
        mu = sum(v) / len(v)
        sd = math.sqrt(sum((x - mu) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1 else 0.0
        return mu, sd, len(v)

    base_mu = stats(data["none"].values())[0]
    seed_cols = " & ".join(str(s) for s in seeds)

    L = [
        r"\begin{table}[t]", r"\centering", r"\small",
        rf"\caption{{Effect of masking observation regions on task success rate "
        rf"(PnPMilkToMicrowaveClose, {n_ep} episodes $\times$ {len(seeds)} seeds). "
        rf"Static and dynamic regions are defined by per-pixel temporal variance and are "
        rf"\emph{{area-matched}} (33.9\% of the frame each, i.e.\ 50\% of the non-padded "
        rf"region). Masking is Gaussian blur ($\sigma=12$).}}",
        r"\label{tab:masking}",
        rf"\begin{{tabular}}{{l{'r' * len(seeds)}rr}}", r"\toprule",
        rf"Condition & \multicolumn{{{len(seeds)}}}{{c}}{{Seed}} & Mean $\pm$ SD & $\Delta$ \\",
        rf"\cmidrule(lr){{2-{len(seeds) + 1}}}",
        rf" & {seed_cols} & & \\", r"\midrule",
    ]
    for mode in ("none", "static", "dynamic"):
        mu, sd, k = stats(data[mode].values())
        if mu is None:
            L.append(rf"{LABEL[mode]} & " + " & ".join(["--"] * len(seeds)) + r" & -- & -- \\")
            continue
        cells = " & ".join(f"{data[mode][s]:.0f}" if data[mode][s] is not None else "--"
                           for s in seeds)
        delta = "--" if mode == "none" else f"{mu - base_mu:+.1f}"
        L.append(rf"{LABEL[mode]} & {cells} & {mu:.1f} $\pm$ {sd:.1f} & {delta} \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(L)


# ------------------------------------------------------------------ table 3
# 논문 프로토콜(24 tasks x 51 trials)에 맞춘 마스킹 ablation.
# 1태스크 x 여러 시드로는 표본이 모자라고 논문 수치와 직접 비교도 안 된다.
MASK24 = [
    ("robot",  r"Robot (arm + hands)", "17.4"),
    ("hand",   r"\quad hands only",    "15.3"),
    ("arm",    r"\quad arm/torso only", "2.4"),
    ("object", r"Target object",        "2.3"),
]
PAPER_LDA_AVG = 55.4


def _task_rates(root: Path, cond: str) -> dict[str, float]:
    out = {}
    base = root / cond
    if not base.exists():
        return out
    for d in sorted(base.iterdir()):
        r = read_rate(d / "sim.log")
        if r is not None:
            out[d.name] = r
    return out


def table_mask24(root: Path, baseline_root: Path, n_ep: int = 51) -> str:
    base = {}
    for task in PAPER:
        r = read_rate(baseline_root / f"{task}_GR1ArmsAndWaistFourierHands_Env" / "sim.log")
        if r is not None:
            base[task] = r
    base_avg = sum(base.values()) / len(base) if base else float("nan")

    rows = []
    for cond, label, area in MASK24:
        rates = _task_rates(root, cond)
        if not rates:
            rows.append((label, area, None, 0)); continue
        mu = sum(rates.values()) / len(rates)
        rows.append((label, area, mu, len(rates)))

    n_tasks = len(base) or 24
    se_pp = se(50.0, n_tasks * n_ep)

    L = [
        r"\begin{table}[t]", r"\centering", r"\small",
        rf"\caption{{Which part of the scene does LDA-1B depend on? Success rate averaged over "
        rf"the full RoboCasa-GR1 suite, using the paper's protocol (24 tasks $\times$ {n_ep} "
        rf"trials, i.e.\ {n_tasks * n_ep} episodes per condition; standard error "
        rf"$\approx{se_pp:.2f}$pp). Masked regions come from the MuJoCo segmentation buffer "
        rf"(exact per-pixel geom identity) and are blurred ($\sigma=12$). Area is the mean "
        rf"fraction of the policy's input that is masked.}}",
        r"\label{tab:mask24}",
        r"\begin{tabular}{lrrr}", r"\toprule",
        r"Masked region & Area (\%) & Success (\%) & $\Delta$ \\", r"\midrule",
        rf"\emph{{No mask (baseline)}} & 0.0 & {base_avg:.1f} & -- \\",
        rf"\emph{{\quad paper, LDA-1B}} & 0.0 & {PAPER_LDA_AVG:.1f} & -- \\",
        r"\midrule",
    ]
    for label, area, mu, k in rows:
        if mu is None:
            L.append(rf"{label} & {area} & -- & -- \\")
        else:
            note = "" if k == n_tasks else rf"\,\textsuperscript{{{k}/{n_tasks}}}"
            L.append(rf"{label} & {area} & {mu:.1f}{note} & {mu - base_avg:+.1f} \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repro-root", default="/home/khj20343/TTT_world/results/rc_eval_747327")
    ap.add_argument("--mask-root", default="/home/khj20343/TTT_world/results/mask_seeds")
    ap.add_argument("--seeds", default="7,17,27,37,47")
    ap.add_argument("--mask24-root", default="/home/khj20343/TTT_world/results/mask24")
    ap.add_argument("--which", default="both", choices=["repro", "mask", "parts", "both", "all"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    parts = []
    if args.which in ("repro", "both", "all"):
        parts.append(table_reproduction(Path(args.repro_root)))
    if args.which in ("mask", "both", "all"):
        parts.append(table_masking(Path(args.mask_root),
                                   [int(s) for s in args.seeds.split(",")]))
    if args.which in ("parts", "all"):
        parts.append(table_mask24(Path(args.mask24_root), Path(args.repro_root)))
    out = "\n\n".join(parts)
    if args.out:
        Path(args.out).write_text(out)
        print(f"저장: {args.out}")
    print(out)


if __name__ == "__main__":
    main()
