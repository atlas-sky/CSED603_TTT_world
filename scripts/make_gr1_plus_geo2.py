"""2026-12-14 시점·기하 2단계: 새 축 4종을 frozen ≈25–40% 강도 두 단계에서 frozen vs TTT 로 비교.
강도는 make_gr1_plus_geo.py 의 nx_* frozen 스윕 결과(scripts/analyze_geo.py)로 골랐다:
  roll 4°(33%) 7°(27%) / tx 3cm·4cm(4cm 29%) / ty 4cm(29%) 6cm(25%) / lens k .2(40%) .3(23%)
category nm_<sub>, 태스크당 2 단계 × 6 변형 = 12. 장면 시드는 7400000+ (앞 실험과 겹치지 않음).
    python scripts/make_gr1_plus_geo2.py  -> datasets/seungjoo/robocasa_gr1_plus_geo2/variants.jsonl
"""
import json
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1] / "datasets" / "seungjoo"
ROBOT = "GR1ArmsAndWaistFourierHands"
SEED = 20261215
SWEEPS = [
    ("nm_roll", "camera", "roll_deg", [4, 7], True, lambda x, s: {"subtype": "roll", "roll_deg": float(x * s)}),
    ("nm_tx", "camera", "dx_cm", [3, 4], True,
     lambda x, s: {"subtype": "translate", "dx_m": x * s / 100.0, "dy_m": 0.0}),
    ("nm_ty", "camera", "dy_cm", [4, 6], True,
     lambda x, s: {"subtype": "translate", "dx_m": 0.0, "dy_m": x * s / 100.0}),
    ("nm_lens", "lens", "k", [0.2, 0.3], False, lambda x, s: {"k": float(x)}),
]
PER = 6
tasks = [t.strip() for t in open(Path(__file__).resolve().parent / "tasks.txt") if t.strip()]
out = []
for ti, task in enumerate(tasks):
    env_name = task.split("/")[-1].replace(f"_{ROBOT}_Env", "")
    j = 0
    for si, (cat, axis, pname, values, signed, mk) in enumerate(SWEEPS):
        rng = np.random.default_rng([SEED, ti, si])
        for li, x in enumerate(values, start=1):
            for k in range(PER):
                s = (1 if rng.random() < 0.5 else -1) if signed else 1
                out.append(dict(id=f"{env_name}__{cat}__L{li}__{k}", task=task, env_name=env_name, robot=ROBOT,
                                category=cat, axis=axis, level=li, sweep_param=pname, sweep_value=x,
                                scene_seed=7400000 + ti * 1000 + j, params=mk(x, s)))
                j += 1
d = R / "robocasa_gr1_plus_geo2"
d.mkdir(exist_ok=True)
with open(d / "variants.jsonl", "w") as f:
    for v in out:
        f.write(json.dumps(v) + "\n")
print(len(out), "variants,", len(tasks), "tasks")
