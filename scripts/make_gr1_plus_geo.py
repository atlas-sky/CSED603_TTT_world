"""2026-12-14 시점·기하 교란 세분화 (mild 실험 후속). 한 폴더에 두 묶음을 만든다.

  gc_<sub>  : 기존 카메라 5종(azimuth/elevation/yaw/pitch/fov) × 강도 3단계(약/중/강) × 태스크당 4 변형.
              강도는 세분화 스윕 frozen 성공률(logs/fine_summary_frozen_lda.json, clean 47.5%) 기준
              약 ≈45%, 중 ≈30%, 강 ≈15%. 장면 시드는 mild/fine 과 겹치지 않는 새 시드 -> 독립 재현.
  nx_<sub>  : 새 축 4종 frozen 강도 스윕, 6 단계 × 태스크당 2 변형.
              roll(광축 회전), tx(좌우 평행이동), ty(상하 평행이동), lens(방사 렌즈 왜곡).
한 category = 태스크당 12 변형 (gc: L1..L3 × 4, nx: L1..L6 × 2).

    python scripts/make_gr1_plus_geo.py  -> datasets/seungjoo/robocasa_gr1_plus_geo/variants.jsonl
"""
import json
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1] / "datasets" / "seungjoo"
ROBOT = "GR1ArmsAndWaistFourierHands"
SEED = 20261214


def orbit(az=0.0, el=0.0):
    return {"subtype": "orbit", "azimuth_deg": float(az), "elevation_deg": float(el)}


def rotate(yaw=0.0, pitch=0.0):
    return {"subtype": "rotate", "yaw_deg": float(yaw), "pitch_deg": float(pitch)}


# (category, axis, 파라미터 이름, 값들, 부호를 섞는가, 값·부호 -> params, 태스크당 칸별 변형 수)
SWEEPS = [
    ("gc_azimuth", "camera", "azimuth_deg", [3, 6, 10], True, lambda x, s: orbit(az=x * s), 4),
    ("gc_elevation", "camera", "elevation_deg", [5, 10, 15], False, lambda x, s: orbit(el=x), 4),
    ("gc_yaw", "camera", "yaw_deg", [3, 7, 12], True, lambda x, s: rotate(yaw=x * s), 4),
    ("gc_pitch", "camera", "pitch_deg", [2, 4, 7], True, lambda x, s: rotate(pitch=x * s), 4),
    ("gc_fov", "camera", "fovy_deg", [81, 88, 100], False, lambda x, s: {"subtype": "fov", "fovy_deg": float(x)}, 4),
    ("nx_roll", "camera", "roll_deg", [2, 4, 7, 10, 15, 25], True,
     lambda x, s: {"subtype": "roll", "roll_deg": float(x * s)}, 2),
    ("nx_tx", "camera", "dx_cm", [1, 2, 4, 6, 10, 15], True,
     lambda x, s: {"subtype": "translate", "dx_m": x * s / 100.0, "dy_m": 0.0}, 2),
    ("nx_ty", "camera", "dy_cm", [1, 2, 4, 6, 10, 15], True,
     lambda x, s: {"subtype": "translate", "dx_m": 0.0, "dy_m": x * s / 100.0}, 2),
    ("nx_lens", "lens", "k", [0.05, 0.1, 0.2, 0.3, 0.5, 0.8], False,
     lambda x, s: {"k": float(x)}, 2),   # 음수 k 는 큰 값에서 사상이 접혀서(1+3k<0) 양수만
]

tasks = [t.strip() for t in open(Path(__file__).resolve().parent / "tasks.txt") if t.strip()]
out = []
for ti, task in enumerate(tasks):
    env_name = task.split("/")[-1].replace(f"_{ROBOT}_Env", "")
    j = 0
    for si, (cat, axis, pname, values, signed, mk, per) in enumerate(SWEEPS):
        rng = np.random.default_rng([SEED, ti, si])
        for li, x in enumerate(values, start=1):
            for k in range(per):
                s = (1 if rng.random() < 0.5 else -1) if signed else 1
                out.append(dict(id=f"{env_name}__{cat}__L{li}__{k}", task=task, env_name=env_name, robot=ROBOT,
                                category=cat, axis=axis, level=li, sweep_param=pname, sweep_value=x,
                                scene_seed=7300000 + ti * 1000 + j, params=mk(x, s)))
                j += 1
d = R / "robocasa_gr1_plus_geo"
d.mkdir(exist_ok=True)
with open(d / "variants.jsonl", "w") as f:
    for v in out:
        f.write(json.dumps(v) + "\n")
print(len(out), "variants,", len(tasks), "tasks,", len(SWEEPS), "categories")
