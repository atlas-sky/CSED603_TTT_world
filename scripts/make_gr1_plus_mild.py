"""GR1-Plus 세분화 스윕에서 '중간 강도'(frozen LDA 성공률 ≈ 20–40%, clean 47.5%) 칸만 골라 두 묶음으로 만든다.
  mcam   : camera_{azimuth,elevation,yaw,pitch,fov} 각 2 수준  (3D 시점 변화, 약~중)
  mnoise : noise_{motion,gaussian,zoom,fog,glass} 각 2 수준   (이미지 손상, 약~중)
수준은 logs/fine_summary_frozen_lda.json (2026-10-18 세분화 스윕 frozen 평가) 기준. 태스크당 10 칸 × 변형 2 = 20 에피소드.
category 만 묶음 이름으로 바꾸고, 원래 세부 이름은 sub, 섭동 경로는 axis 로 그대로 둔다.
  python scripts/make_gr1_plus_mild.py   → datasets/seungjoo/robocasa_gr1_plus_mild/variants.jsonl
"""
import json
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "datasets" / "seungjoo"
PICK = {
    "mcam": {"camera_azimuth": (4, 5), "camera_elevation": (3, 4), "camera_yaw": (5, 6),
             "camera_pitch": (3, 4), "camera_fov": (4, 6)},
    "mnoise": {"noise_motion_blur": (3, 6), "noise_gaussian_blur": (4, 6), "noise_zoom_blur": (3, 4),
               "noise_fog": (6, 8), "noise_glass_blur": (5, 8)},
}
src = [json.loads(l) for l in open(R / "robocasa_gr1_plus_fine" / "variants.jsonl") if l.strip()]
out, cnt = [], {}
for v in src:
    for fam, cells in PICK.items():
        if v["category"] in cells and v["level"] in cells[v["category"]]:
            w = dict(v, sub=v["category"], axis=v.get("axis", v["category"].split("_")[0]), category=fam)
            out.append(w)
            cnt[(fam, v["env_name"])] = cnt.get((fam, v["env_name"]), 0) + 1
d = R / "robocasa_gr1_plus_mild"
d.mkdir(exist_ok=True)
with open(d / "variants.jsonl", "w") as f:
    for w in out:
        f.write(json.dumps(w) + "\n")
print(len(out), "variants;", sorted(set(cnt.values())), "per (family, task);", len({k[1] for k in cnt}), "tasks")
