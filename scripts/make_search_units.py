"""탐색 작업 단위 목록을 만든다. 단위 1 개 = 조건 1 개 x 교란 칸 1 개 x 태스크 묶음 (GPU 1 장, scripts/search_unit.sbatch).

    python scripts/make_search_units.py --stage s1 --spec scripts/search_specs/r1.json --conds frozen all_id \
        --out results/search/units/s1_r1.txt
    --cells cam_azimuth:1 geo_tx:2   그 칸만 (기본: spec 의 모든 칸).   --whole   유형 전체를 한 칸으로 (frozen 강도 스윕)
조건 이름 -> 서버 옵션 (docs/guided_ttt_5_2.md §2, 갱신 loss 는 전부 id):
    frozen / all_id / guided / fixed<g> / random / uniform / distractor
    대조군 묶음 수 변경: <대조군>_n<묶음 수>  (예: fixed0_n6, random_n6)
    guided 설정 변경: guided_n<묶음 수>_e<eval-frac>_lr<lr>  (예: guided_n6_e0.3_lr1e-4)
한 줄 (탭 구분): stage, 칸 이름, 조건, selector, 변형 루트, 에피소드 구간, 묶음 번호, 묶음 수, 서버 옵션
결과 폴더: results/search/<stage>/<칸 이름>/<조건>/<칸 이름>__<조건>__t<묶음>/
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def cond_args(cond: str) -> str:
    m = re.fullmatch(r"(random|uniform|distractor|fixed\d+)_n(\d+)(?:_e([\d.]+))?", cond)   # 대조군을 guided 와 같은 설정으로
    if m:
        return cond_args(m[1]) + f" --n-groups {m[2]}" + (f" --eval-frac {m[3]}" if m[3] else "")
    if cond == "frozen":
        return "--select none"
    if cond == "all_id":
        return "--select all --tokens none --target id"
    if cond == "random":
        return "--select random --tokens none --target id"
    if cond == "uniform":
        return "--select guided --tokens uniform --target id"
    if cond == "distractor":
        return "--select guided --tokens distractor --target id"
    m = re.fullmatch(r"fixed(\d+)", cond)
    if m:
        return f"--select fixed:{m[1]} --tokens none --target id"
    m = re.fullmatch(r"guided(?:_n(\d+)_e([\d.]+)_lr([\d.e-]+))?", cond)
    if m:
        extra = f" --n-groups {m[1]} --eval-frac {m[2]} --lr {m[3]}" if m[1] else ""
        return "--select guided --tokens instruction --target id" + extra
    raise ValueError(f"모르는 조건: {cond}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, help="pre | s1 | s2")
    ap.add_argument("--spec", required=True)
    ap.add_argument("--conds", nargs="+", required=True)
    ap.add_argument("--cells", nargs="*", help="<유형>:<수준> ...")
    ap.add_argument("--whole", action="store_true")
    ap.add_argument("--nbundle", type=int, default=4, help="24 태스크를 나누는 묶음 수")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    spec = json.loads(Path(args.spec).read_text())
    name, per = spec["name"], int(spec["per"])
    root = REPO / "datasets" / "seungjoo" / f"robocasa_gr1_plus_search_{name}"
    cells = json.loads((root / "cells.json").read_text())["cells"]
    want = set(args.cells) if args.cells else None
    rows = []
    if args.whole:
        for typ in dict.fromkeys(c["type"] for c in cells):
            n = sum(c["type"] == typ for c in cells)
            rows.append((f"{typ}__sweep__{name}", typ, f"0:{n * per}"))
    else:
        for c in cells:
            if want is None or f"{c['type']}:{c['level']}" in want:
                rows.append((f"{c['type']}__{c['strength']}__{name}", f"{c['type']}_L{c['level']}", f"0:{per}"))
    lines = []
    for cell, selector, eps in rows:
        for cond in args.conds:
            for b in range(args.nbundle):
                lines.append("\t".join([args.stage, cell, cond, selector, str(root), eps, str(b), str(args.nbundle),
                                        cond_args(cond)]))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print(f"{out}: {len(lines)} units ({len(rows)} cells x {len(args.conds)} conds x {args.nbundle} bundles)")


if __name__ == "__main__":
    main()
