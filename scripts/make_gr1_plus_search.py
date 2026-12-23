"""시각 교란별 탐색(docs/search_ledger.md)용 GR1-Plus 변형 생성.

교란 유형 19 개를 유형 x 강도 = 칸(cell) 으로 만든다. category = 유형, level = 그 라운드에서 강도의 순번.
selector 는 <유형>_L<n> (칸 하나) 또는 <유형> (유형 전체).

    python scripts/make_gr1_plus_search.py --spec scripts/search_specs/r1.json
spec (json):
    {"name": "r1",            # 출력 폴더 datasets/seungjoo/robocasa_gr1_plus_search_<name>
     "band": 7500000,         # 장면 seed 대역. scene_seed = band + 태스크 x 1000 + j
     "per": 10,               # 칸마다 태스크당 변형 수 (본 탐색 10, frozen 스윕 2)
     "j0": 0,                 # 대역 안에서 시작 번호 (같은 대역을 쓰는 frozen 스윕은 600)
     "cells": {"cam_azimuth": [5, 7], "light_direction": [[75, 0.4], [85, 0.1]], ...}}
강도 표기: 숫자 하나, 또는 [기울기°, 헤드라이트 배율] (light_direction, light_shadow).
"""
from __future__ import annotations

import argparse
import colorsys
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
R = REPO / "datasets" / "seungjoo"
ROBOT = "GR1ArmsAndWaistFourierHands"
SEED = 20261215
BG_POOL = {"table": "counter", "wall": "wall", "floor": "floor"}
SLOT = 30   # 유형마다 j 30 칸 (강도 3 x 변형 10)


def _orbit(az=0.0, el=0.0):
    return {"subtype": "orbit", "azimuth_deg": float(az), "elevation_deg": float(el)}


def _rotate(yaw=0.0, pitch=0.0):
    return {"subtype": "rotate", "yaw_deg": float(yaw), "pitch_deg": float(pitch)}


def _sgn(rng):
    return 1 if rng.random() < 0.5 else -1


_BG = None


def _bg_params(q: float, rng) -> dict:
    """background 강도 q = 거리 분위. 면마다 '학습 분포 텍스처와의 거리' 가 q 분위 이상인 텍스처에서 뽑는다 (L5 = 0.8)."""
    global _BG
    if _BG is None:
        _BG = json.loads((R / "robocasa_gr1_plus" / "background_textures.json").read_text())
    out = {"surfaces": ["table", "wall", "floor"], "textures": {}, "distance": {}}
    for surf in out["surfaces"]:
        pool = sorted(_BG[surf]["pool"], key=lambda e: e["distance"])
        cand = pool[min(int(len(pool) * q), len(pool) - 1):]
        e = cand[int(rng.integers(0, len(cand)))]
        out["textures"][surf] = e["file"]
        out["distance"][surf] = e["distance"]
    return out


def _light_color(alpha: float, rng) -> dict:
    hue = float(rng.uniform(0, 1))
    pure = np.array(colorsys.hsv_to_rgb(hue, 1.0, 1.0))
    return {"subtype": "color", "hue": round(hue, 4), "alpha": float(alpha),
            "tint_rgb": ((1 - alpha) + alpha * pure).round(4).tolist()}


def _light_dir(st: str, x, rng) -> dict:
    tilt, hs = x
    return {"subtype": st, "tilt_deg": float(tilt), "azimuth_deg": round(float(rng.uniform(0, 360)), 1),
            "headlight_scale": float(hs)}


# 유형 -> (axis, 강도 파라미터 이름, (강도, rng) -> params).  순서가 장면 seed 번호를 정하므로 뒤에만 추가한다.
TYPES = {
    "cam_azimuth": ("camera", "azimuth_deg", lambda x, r: _orbit(az=x * _sgn(r))),
    "cam_elevation": ("camera", "elevation_deg", lambda x, r: _orbit(el=x)),
    "cam_yaw": ("camera", "yaw_deg", lambda x, r: _rotate(yaw=x * _sgn(r))),
    "cam_pitch": ("camera", "pitch_deg", lambda x, r: _rotate(pitch=x * _sgn(r))),
    "cam_fov": ("camera", "fovy_deg", lambda x, r: {"subtype": "fov", "fovy_deg": float(x)}),
    "geo_tx": ("camera", "dx_cm", lambda x, r: {"subtype": "translate", "dx_m": x * _sgn(r) / 100.0, "dy_m": 0.0}),
    "geo_ty": ("camera", "dy_cm", lambda x, r: {"subtype": "translate", "dx_m": 0.0, "dy_m": x * _sgn(r) / 100.0}),
    "geo_roll": ("camera", "roll_deg", lambda x, r: {"subtype": "roll", "roll_deg": float(x * _sgn(r))}),
    "geo_lens": ("lens", "k", lambda x, r: {"k": float(x)}),
    "noise_motion_blur": ("noise", "severity", lambda x, r: {"type": "motion_blur", "severity": int(x)}),
    "noise_gaussian_blur": ("noise", "severity", lambda x, r: {"type": "gaussian_blur", "severity": int(x)}),
    "noise_zoom_blur": ("noise", "severity", lambda x, r: {"type": "zoom_blur", "severity": int(x)}),
    "noise_fog": ("noise", "severity", lambda x, r: {"type": "fog", "severity": int(x)}),
    "noise_glass_blur": ("noise", "severity", lambda x, r: {"type": "glass_blur", "severity": int(x)}),
    "light_intensity": ("light", "factor", lambda x, r: {"subtype": "intensity", "factor": float(x)}),
    "light_direction": ("light", "tilt_deg/headlight", lambda x, r: _light_dir("direction", x, r)),
    "light_color": ("light", "alpha", lambda x, r: _light_color(x, r)),
    "light_shadow": ("light", "tilt_deg/headlight", lambda x, r: _light_dir("shadow", x, r)),
    "background": ("background", "distance_quantile", lambda x, r: _bg_params(x, r)),
}


def tag(x) -> str:
    """강도 -> 폴더 이름에 쓰는 문자열 (7 -> '7', 0.2 -> '0.2', [75, 0.4] -> '75-0.4')."""
    if isinstance(x, (list, tuple)):
        return "-".join(tag(v) for v in x)
    return f"{x:g}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    args = ap.parse_args()
    spec = json.loads(Path(args.spec).read_text())
    band, per, j0 = int(spec["band"]), int(spec["per"]), int(spec.get("j0", 0))
    tasks = [t.strip() for t in open(REPO / "scripts" / "tasks.txt") if t.strip()]
    order = list(TYPES)
    out, cells = [], []
    for ti, task in enumerate(tasks):
        env_name = task.split("/")[-1].replace(f"_{ROBOT}_Env", "")
        for typ, values in spec["cells"].items():
            axis, pname, mk = TYPES[typ]
            si = order.index(typ)
            rng = np.random.default_rng([SEED, band, ti, si])
            for li, x in enumerate(values, start=1):
                if ti == 0:
                    cells.append({"type": typ, "level": li, "strength": tag(x), "value": x})
                for k in range(per):
                    j = j0 + si * (SLOT if per == 10 else 20) + (li - 1) * per + k
                    assert 0 <= j < 1000, (typ, li, k, j)
                    out.append(dict(id=f"{env_name}__{typ}__L{li}__{k}", task=task, env_name=env_name, robot=ROBOT,
                                    category=typ, axis=axis, level=li, sweep_param=pname, sweep_value=tag(x),
                                    scene_seed=band + ti * 1000 + j, params=mk(x, rng)))
    seeds = [v["scene_seed"] for v in out]
    assert len(set(seeds)) == len(seeds), "장면 seed 가 겹친다"
    d = R / f"robocasa_gr1_plus_search_{spec['name']}"
    d.mkdir(exist_ok=True)
    with open(d / "variants.jsonl", "w") as f:
        for v in out:
            f.write(json.dumps(v) + "\n")
    (d / "cells.json").write_text(json.dumps(
        {"name": spec["name"], "band": band, "per": per, "j0": j0, "cells": cells}, indent=1))
    print(f"{d}: {len(out)} variants, {len(cells)} cells, {len(tasks)} tasks, seeds {min(seeds)}..{max(seeds)}")


if __name__ == "__main__":
    main()
