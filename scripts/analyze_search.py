"""시각 교란별 탐색 집계 · 장부 (results/search 구조).

    python scripts/analyze_search.py                 # 표 출력
    python scripts/analyze_search.py --write         # docs/search_ledger.md, docs/search_adopted/<유형>.md 갱신
    python scripts/analyze_search.py --chosen s2/<칸 이름>/guided     # guided 가 고른 묶음 빈도

구조: results/search/<stage>/<칸 이름>/<조건>/<단위>/episodes/<task>.jsonl  (칸 이름 = <유형>__<강도>__<라운드>)
  pre : frozen 강도 스윕 (칸 이름 = <유형>__sweep__<스윕 이름>, 수준별 성공률)
  s1  : frozen vs all_id        s2 : 같은 칸에서 guided 등 (frozen 은 s1 것을 쓴다)
짝 = 같은 변형 id. 검정 = McNemar (scripts/analyze_geo.py 와 같다). 칸은 240 쌍이 다 찼을 때만 판정한다.
채택 기록은 docs/search_adopted.json (손으로 고치지 않고 --adopt 로 넣는다):
    python scripts/analyze_search.py --adopt s1 cam_azimuth__5__r1
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import re
from math import comb
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "results" / "search"
DATA = REPO / "datasets" / "seungjoo"
ADOPT = REPO / "docs" / "search_adopted.json"
FULL = 240
STAGE_NAME = {"s1": "1 (5.1)", "s2": "2 (5.2)"}


def mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def load(stage: str, cell: str, cond: str) -> dict[str, bool]:
    out = {}
    for f in sorted(glob.glob(str(ROOT / stage / cell / cond / "*" / "episodes" / "*.jsonl"))):
        for line in open(f):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("result"):
                out[r["variant"]] = bool(r["success"])
    return out


def band_of(cell: str) -> str:
    name = cell.rsplit("__", 1)[1]
    f = DATA / f"robocasa_gr1_plus_search_{name}" / "cells.json"
    return str(json.loads(f.read_text())["band"]) if f.exists() else "?"


def pair(fz: dict, tt: dict) -> dict:
    keys = sorted(set(fz) & set(tt))
    n = len(keys)
    a = sum(fz[k] for k in keys)
    b = sum(tt[k] for k in keys)
    only_f = sum(fz[k] and not tt[k] for k in keys)
    only_t = sum(tt[k] and not fz[k] for k in keys)
    return dict(n=n, frozen=100 * a / n if n else float("nan"), target=100 * b / n if n else float("nan"),
                diff=100 * (b - a) / n if n else float("nan"), only_f=only_f, only_t=only_t,
                p=mcnemar_p(only_t, only_f), keys=keys)


def cells_of(stage: str) -> list[str]:
    def key(c):
        typ, strength, name = c.split("__")
        m = re.search(r"(\d+)$", name)
        return (int(m[1]) if m else 0, typ, strength)
    return sorted((Path(p).name for p in glob.glob(str(ROOT / stage / "*"))), key=key)


def rows():
    """돌린 모든 (칸, 대상 조건) 한 줄씩."""
    out = []
    for stage in ("s1", "s2"):
        for cell in cells_of(stage):
            typ, strength, name = cell.split("__")
            fz = load("s1", cell, "frozen")
            for cond in sorted(Path(p).name for p in glob.glob(str(ROOT / stage / cell / "*"))):
                if cond == "frozen":
                    continue
                r = pair(fz, load(stage, cell, cond))
                r.update(stage=stage, cell=cell, type=typ, strength=strength, round=name, cond=cond,
                         n_frozen=len(fz), complete=(r["n"] == FULL and len(fz) == FULL))
                out.append(r)
    return out


def pre_tables() -> list[str]:
    lines = []
    for cell in cells_of("pre"):
        typ, _, name = cell.split("__")
        fz = load("pre", cell, "frozen")
        cj = DATA / f"robocasa_gr1_plus_search_{name}" / "cells.json"
        strength = {c["level"]: c["strength"] for c in json.loads(cj.read_text())["cells"] if c["type"] == typ}
        by = collections.defaultdict(list)
        for k, s in fz.items():
            by[int(k.split("__")[2][1:])].append(s)
        for lv in sorted(by):
            v = by[lv]
            lines.append(f"| {name} | {typ} | {strength.get(lv, lv)} | {band_of(cell)} | {len(v)} | "
                         f"{100 * sum(v) / len(v):.1f} |")
    return lines


def fmt(r: dict, adopted: dict) -> str:
    ad = adopted.get(r["stage"], {}).get(r["type"], {})
    mark = "채택" if ad.get("cell") == r["cell"] and (r["stage"] == "s1" or ad.get("cond") == r["cond"]) else ""
    if not r["complete"]:
        mark = f"미완 ({r['n']}/{FULL})"
    return (f"| {STAGE_NAME[r['stage']]} | {r['round']} | {r['type']} | {r['strength']} | {band_of(r['cell'])} | "
            f"{r['cond']} | {r['n']} | {r['frozen']:.1f} | {r['target']:.1f} | {r['diff']:+.1f} | "
            f"{r['only_f']} / {r['only_t']} | {r['p']:.3f} | {mark} |")


def per_task(stage: str, cell: str, conds: list[str]) -> str:
    data = {c: load("s1" if c in ("frozen", "all_id") else stage, cell, c) for c in conds}
    tasks = sorted({k.split("__")[0] for k in data["frozen"]})
    head = "| 태스크 | " + " | ".join(conds) + " |\n|---|" + "---:|" * len(conds)
    body = []
    for t in tasks:
        cs = []
        for c in conds:
            v = [s for k, s in data[c].items() if k.split("__")[0] == t]
            cs.append(f"{sum(v)}/{len(v)}" if v else "–")
        body.append(f"| {t} | " + " | ".join(cs) + " |")
    tot = [f"**{100 * sum(d.values()) / len(d):.1f}%**" if d else "–" for d in data.values()]
    return head + "\n" + "\n".join(body) + "\n| **전체** | " + " | ".join(tot) + " |"


def write(all_rows: list[dict], adopted: dict) -> None:
    types = list(dict.fromkeys([r["type"] for r in all_rows] + list(adopted.get("s1", {}))))   # 스윕만 하고 미달성인 유형도
    s1 = [r for r in all_rows if r["stage"] == "s1" and r["complete"]]
    s2 = [r for r in all_rows if r["stage"] == "s2" and r["complete"]]
    L = ["# 시각 교란별 5.1 · 5.2 탐색 장부", "",
         "이 탐색은 **결과를 보고 칸(교란 유형 × 강도 × 장면 seed 묶음)을 고른다.** 채택한 칸의 숫자는 여러 번의 시도 중",
         "목표(+5%p 이상)를 넘은 하나이므로, 시도 횟수와 함께 읽어야 한다. 돌린 칸은 전부 아래 표에 있다.",
         "집계: `python scripts/analyze_search.py --write` (이 파일은 그 출력이다. 손으로 고치지 않는다).", "",
         "## 요약", "",
         "| 교란 유형 | 5.1 채택 칸 | frozen → all_id | 차이 (p) | 5.1 시도 | 5.2 채택 설정 | frozen → guided | 차이 (p) | 5.2 시도 |",
         "|---|---|---|---|---:|---|---|---|---:|"]
    for t in types:
        tried1 = [r for r in s1 if r["type"] == t]
        tried2 = [r for r in s2 if r["type"] == t and r["cond"].startswith("guided")]
        a1, a2 = adopted.get("s1", {}).get(t), adopted.get("s2", {}).get(t)
        c1 = c2 = "미달성" if (a1 or {}).get("failed") else "진행 중"
        f1 = d1 = f2 = d2 = ""
        if a1 and a1.get("cell"):
            r = next(x for x in s1 if x["cell"] == a1["cell"])
            c1, f1 = f"{r['strength']} · {r['round']} · seed {band_of(r['cell'])}", f"{r['frozen']:.1f} → {r['target']:.1f}"
            d1 = f"{r['diff']:+.1f} ({r['p']:.3f})"
        if a2 and a2.get("cell"):
            r = next(x for x in s2 if x["cell"] == a2["cell"] and x["cond"] == a2["cond"])
            c2, f2 = f"{r['cond']} @ {r['strength']} · {r['round']}", f"{r['frozen']:.1f} → {r['target']:.1f}"
            d2 = f"{r['diff']:+.1f} ({r['p']:.3f})"
        elif (a2 or {}).get("failed"):
            c2 = f"미달성 ({a2['why']})" if a2.get("why") else "미달성"
        elif not (a1 and a1.get("cell")):
            c2 = "–"
        n1 = a1.get("attempt", len(tried1)) if a1 else len(tried1)
        n2 = a2.get("attempt", len(tried2)) if a2 else len(tried2)
        if (a1 or {}).get("why"):
            c1 = f"미달성 ({a1['why']})"
        L.append(f"| {t} | {c1} | {f1} | {d1} | {n1} | {c2} | {f2} | {d2} | {n2} |")
    L += ["", "시도 = 그 유형에서 240 쌍을 다 채워 판정한 칸(5.1) 또는 guided 설정(5.2)의 수. 채택한 경우 채택한 칸이 몇 번째였는지.", "",
          "## 돌린 모든 칸", "",
          "| 단계 | 라운드 | 교란 유형 | 강도 | seed 대역 | 조건/설정 | n | frozen% | 대상% | 차이 | 한쪽만 성공 (frozen / 대상) | p | 채택 |",
          "|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---|"]
    L += [fmt(r, adopted) for r in all_rows]
    pre = pre_tables()
    if pre:
        L += ["", "## frozen 강도 스윕 (light · background, 칸당 48 에피소드)", "",
              "| 스윕 | 교란 유형 | 강도 | seed 대역 | n | frozen% |", "|---|---|---|---|---:|---:|"] + pre
    L += ["", "강도 표기: camera 는 각도(°) · 화각(°), geo_tx/ty 는 cm, geo_lens 는 k, noise 는 심각도(1–10),",
          "light_intensity 는 밝기 배율, light_direction/shadow 는 기울기°-헤드라이트 배율, light_color 는 혼합 비율,",
          "background 는 학습 텍스처와의 거리 분위(0.8 = 기존 L5)."]
    (REPO / "docs" / "search_ledger.md").write_text("\n".join(L) + "\n")
    d = REPO / "docs" / "search_adopted"
    for t, a1 in adopted.get("s1", {}).items():
        if not a1.get("cell"):
            continue
        d.mkdir(exist_ok=True)
        cell = a1["cell"]
        conds = ["frozen", "all_id"] + sorted(Path(p).name for p in glob.glob(str(ROOT / "s2" / cell / "*")))
        txt = [f"# {t}: 채택한 칸 `{cell}`", "",
               f"seed 대역 {band_of(cell)}, 태스크별 성공 수 (태스크당 변형 10 개). 전체 시도는 [search_ledger.md](../search_ledger.md).",
               "", per_task("s2", cell, conds)]
        (d / f"{t}.md").write_text("\n".join(txt) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--adopt", nargs="+", metavar=("STAGE", "CELL"), help="s1 <칸> | s2 <칸> <조건>")
    ap.add_argument("--fail", nargs=2, metavar=("STAGE", "TYPE"), help="그 유형을 미달성으로 기록")
    ap.add_argument("--chosen", help="<stage>/<칸>/<조건>: guided 가 고른 묶음 빈도")
    args = ap.parse_args()

    if args.chosen:
        cnt = collections.Counter()
        for f in glob.glob(str(ROOT / args.chosen / "*" / "server_slot*.jsonl")):
            for line in open(f):
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "chosen" in r:
                    cnt[str(r["chosen"])] += 1
        tot = sum(cnt.values())
        for k, v in cnt.most_common():
            print(f"{k:>6} {v:6d} {100 * v / tot:5.1f}%")
        return

    adopted = json.loads(ADOPT.read_text()) if ADOPT.exists() else {}
    all_rows = rows()
    if args.adopt or args.fail:
        if args.fail:
            adopted.setdefault(args.fail[0], {})[args.fail[1]] = {"failed": True}
        else:
            stage, cell = args.adopt[0], args.adopt[1]
            typ = cell.split("__")[0]
            done = [r for r in all_rows if r["stage"] == stage and r["type"] == typ and r["complete"]
                    and (stage == "s1" or r["cond"].startswith("guided"))]
            cond = args.adopt[2] if stage == "s2" else "all_id"
            idx = next(i for i, r in enumerate(done) if r["cell"] == cell and r["cond"] == cond)
            adopted.setdefault(stage, {})[typ] = {"cell": cell, "cond": cond, "attempt": idx + 1}
        ADOPT.write_text(json.dumps(adopted, indent=1, ensure_ascii=False) + "\n")
    print("stage round type strength cond n frozen target diff only_f/only_t p")
    for r in all_rows:
        print(f"{r['stage']} {r['round']:>4} {r['type']:<20} {r['strength']:<8} {r['cond']:<22} {r['n']:4d} "
              f"{r['frozen']:6.1f} {r['target']:6.1f} {r['diff']:+6.1f} {r['only_f']:3d}/{r['only_t']:<3d} {r['p']:.3f}"
              + ("" if r["complete"] else "  (미완)"))
    for line in pre_tables():
        print(line)
    if args.write:
        write(all_rows, adopted)
        print("-> docs/search_ledger.md")


if __name__ == "__main__":
    main()
