"""GR1-Plus 벤치마크 생성: RoboCasa-GR1 24 태스크 x LIBERO-Plus 7축 섭동 x 5 수준.

시뮬레이터를 돌리지 않는다. 변형마다 섭동 파라미터를 마스터 시드에서 결정적으로 뽑아
<out>/variants.jsonl 등으로 쓴다. 실제 적용은 ttt/envs/gr1_plus.py, 검증·미리보기는
scripts/validate_gr1_plus.py.

    python scripts/make_gr1_plus.py [--out DIR] [--per-level 2] [--seed 20261017]

섭동 크기의 근거는 출력 디렉터리의 README.md 에 축별로 정리된다(이 파일의 상수와 같은 값).
"""

from __future__ import annotations

import argparse
import colorsys
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from ttt.paths import GR1_PLUS_ROOT  # noqa: E402

ROBOT = "GR1ArmsAndWaistFourierHands"
TASKS_TXT = REPO / "scripts" / "tasks.txt"
GEN_TEX = REPO / "benchmarks" / "robocasa-gr1-tabletop-tasks" / "robocasa" / "models" / "assets" / "generative_textures"
LIBERO_PLUS_COMMIT = "4976dc3"

AXES = ("camera", "robot_init", "language", "light", "background", "noise", "layout")

# ------------------------------------------------------------------ 축별 수준표 (L = 1..5)
# camera: LIBERO-Plus 의 세 연산을 수준별 구간으로 나눴다.
CAM_SUBTYPES = ("orbit", "fov_scale", "rotate")
CAM_ORBIT_AZ = [(1, 15), (16, 30), (31, 45), (46, 60), (61, 75)]       # |방위각| 도
CAM_ORBIT_ELEV = 15                                                     # 고도 15도 (확률 0.5)
CAM_SCALE = [(1.15, 1.32), (1.32, 1.49), (1.49, 1.66), (1.66, 1.83), (1.83, 2.00)]
CAM_ROT = [2, 4, 6, 8, 10]                                              # yaw, pitch 각 ±도
# robot_init: 팔마다 7차원 단위 방향 x 크기 (rad, L2) — LIBERO-Plus new_init.py 와 같은 0.1..0.5
ROBOT_MAG = [0.1, 0.2, 0.3, 0.4, 0.5]
# light
LIGHT_SUBTYPES = ("intensity", "direction", "color", "shadow")
LIGHT_DIM = [0.6, 0.45, 0.3, 0.2, 0.1]
LIGHT_BRIGHT = [1.6, 2.0, 2.5, 3.0, 3.5]
LIGHT_TILT = [15, 30, 45, 60, 75]                 # direction: 수직에서 기울인 각
LIGHT_TINT_ALPHA = [0.15, 0.30, 0.45, 0.60, 0.75]  # color: 흰색과 순색의 혼합 비율
SHADOW_TILT = [20, 30, 40, 50, 60]
SHADOW_HEADLIGHT = [0.88, 0.76, 0.64, 0.52, 0.40]  # direction/shadow: 헤드라이트 배율 (줄인 만큼 장면 조명 +)
# background: 정책 크롭에는 거의 테이블만 보여서 '바꾸는 면의 수' 로는 수준이 서지 않는다(벽/바닥만
# 바꾸면 화면이 그대로다 — 스모크 테스트 실측). 그래서 모든 수준에서 테이블+벽+바닥을 바꾸고,
# 수준은 새 텍스처가 학습 분포(RoboCasa 고정 스타일의 텍스처)에서 얼마나 먼지의 5분위로 정한다.
BG_SURFACES = ["table", "wall", "floor"]
BG_POOL = {"table": "counter", "wall": "wall", "floor": "floor"}          # generative_textures/<dir>
FIXTURE_REG = REPO / "benchmarks" / "robocasa-gr1-tabletop-tasks" / "robocasa" / "models" / "assets"
# noise: LIBERO-Plus 의 10단계 심각도를 2단계씩 묶는다
NOISE_TYPES = ("motion_blur", "gaussian_blur", "zoom_blur", "fog", "glass_blur")
NOISE_SEV = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10)]
# layout
LAYOUT_SIGMA_CM = [0.7, 1.4, 2.1, 2.8, 3.5]       # LIBERO-Plus level1..5 실측(축당 σ ≈ 0.69 L cm)
LAYOUT_ADD_N = [1, 2, 3, 4, 5]
LAYOUT_ADD_REGION = dict(region_pos=[0.0, -0.55], region_size=[0.9, 0.5],
                         max_size=[0.15, 0.15, 0.20], obj_groups="all")


def env_name_of(task_line: str) -> str:
    return task_line.split("/")[1].replace(f"_{ROBOT}_Env", "")


def make_params(axis: str, L: int, k: int, slot: int, rng: np.random.Generator, tex: dict) -> dict:
    """slot = 태스크 안에서 (수준, k) 를 펼친 번호. 하위유형을 고르게 돌리는 데 쓴다."""
    i = L - 1
    if axis == "camera":
        st = CAM_SUBTYPES[slot % len(CAM_SUBTYPES)]
        if st == "orbit":
            lo, hi = CAM_ORBIT_AZ[i]
            az = float(rng.integers(lo, hi + 1)) * (1 if rng.random() < 0.5 else -1)
            elev = CAM_ORBIT_ELEV if rng.random() < 0.5 else 0
            return {"subtype": st, "azimuth_deg": az, "elevation_deg": elev}
        if st == "fov_scale":
            lo, hi = CAM_SCALE[i]
            return {"subtype": st, "scale": round(float(rng.uniform(lo, hi)), 3)}
        s = lambda: 1 if rng.random() < 0.5 else -1  # noqa: E731
        return {"subtype": st, "yaw_deg": CAM_ROT[i] * s(), "pitch_deg": CAM_ROT[i] * s()}
    if axis == "robot_init":
        out = {"magnitude_rad": ROBOT_MAG[i]}
        for side in ("right", "left"):
            u = rng.normal(size=7)
            out[f"delta_{side}"] = (ROBOT_MAG[i] * u / np.linalg.norm(u)).round(6).tolist()
        return out
    if axis == "language":
        return {"k": int(rng.integers(0, 10))}
    if axis == "light":
        st = LIGHT_SUBTYPES[slot % len(LIGHT_SUBTYPES)]
        if st == "intensity":
            dim = rng.random() < 0.5
            return {"subtype": st, "factor": (LIGHT_DIM if dim else LIGHT_BRIGHT)[i]}
        if st == "direction":
            return {"subtype": st, "tilt_deg": LIGHT_TILT[i], "azimuth_deg": round(float(rng.uniform(0, 360)), 1),
                    "headlight_scale": SHADOW_HEADLIGHT[i]}
        if st == "color":
            hue = float(rng.uniform(0, 1))
            pure = np.array(colorsys.hsv_to_rgb(hue, 1.0, 1.0))
            a = LIGHT_TINT_ALPHA[i]
            return {"subtype": st, "hue": round(hue, 4), "alpha": a,
                    "tint_rgb": ((1 - a) + a * pure).round(4).tolist()}
        return {"subtype": st, "tilt_deg": SHADOW_TILT[i], "azimuth_deg": round(float(rng.uniform(0, 360)), 1),
                "headlight_scale": SHADOW_HEADLIGHT[i]}
    if axis == "background":
        out = {"surfaces": BG_SURFACES, "textures": {}, "distance": {}}
        for surf in BG_SURFACES:
            name, dist = tex[surf][L][int(rng.integers(0, len(tex[surf][L])))]
            out["textures"][surf] = f"{BG_POOL[surf]}/{name}"
            out["distance"][surf] = round(dist, 2)
        return out
    if axis == "noise":
        sev = NOISE_SEV[i][k % 2]
        return {"type": NOISE_TYPES[slot % len(NOISE_TYPES)], "severity": int(sev)}
    if axis == "layout":
        if k % 2 == 0:
            return {"subtype": "displace", "sigma_cm": LAYOUT_SIGMA_CM[i], "offset_seed": int(rng.integers(0, 2**31))}
        return {"subtype": "add", "n_objects": LAYOUT_ADD_N[i], **LAYOUT_ADD_REGION}
    raise ValueError(axis)


def _tex_feature(path: Path) -> np.ndarray:
    """텍스처의 평균 색(CIELAB L*, a*, b*)과 밝기 대비(L* 표준편차)."""
    import cv2

    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    img = cv2.resize(img, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).reshape(-1, 3)
    return np.array([lab[:, 0].mean(), lab[:, 1].mean(), lab[:, 2].mean(), lab[:, 0].std()])


def texture_levels():
    """generative 텍스처마다 학습 분포 텍스처와의 최소 거리 -> 5분위 수준.

    학습 분포 = RoboCasa 고정 스타일이 쓰는 텍스처 (fixture_registry 의 counter.yaml top_texture,
    wall.yaml, floor.yaml). 거리 = (L*, a*, b*, σ_L*) 공간의 유클리드 거리 (ΔE76 + 대비 차).
    """
    import re as _re

    reg = FIXTURE_REG / "fixtures" / "fixture_registry"
    keys = {"table": ("counter.yaml", r"top_texture:\s*(\S+\.png)"),
            "wall": ("wall.yaml", r"texture:\s*(\S+\.png)"),
            "floor": ("floor.yaml", r"texture:\s*(\S+\.png)")}
    levels, table = {}, {}
    for surf, (fname, pat) in keys.items():
        refs = sorted(set(_re.findall(pat, (reg / fname).read_text())))
        ids = [r for r in refs if (FIXTURE_REG / r).exists()]          # 레지스트리에만 있고 파일이 없는 항목 제외
        id_feat = np.stack([_tex_feature(FIXTURE_REG / p) for p in ids])
        pool = sorted(f for f in os.listdir(GEN_TEX / BG_POOL[surf]) if f.endswith(".png"))
        dist = np.array([np.linalg.norm(id_feat - _tex_feature(GEN_TEX / BG_POOL[surf] / f), axis=1).min()
                         for f in pool])
        edges = np.quantile(dist, [0.2, 0.4, 0.6, 0.8])
        lvl = 1 + np.searchsorted(edges, dist, side="right")
        levels[surf] = {L: [(f, float(d)) for f, d, l in zip(pool, dist, lvl) if l == L] for L in range(1, 6)}
        table[surf] = {"in_distribution": ids, "missing_in_registry": sorted(set(refs) - set(ids)),
                       "quintile_edges": edges.round(2).tolist(),
                       "pool": [{"file": f"{BG_POOL[surf]}/{f}", "distance": round(float(d), 2), "level": int(l)}
                                for f, d, l in zip(pool, dist, lvl)]}
    return levels, table


def git_head() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(GR1_PLUS_ROOT))
    ap.add_argument("--per-level", type=int, default=2, help="(태스크, 축, 수준) 당 변형 수")
    ap.add_argument("--seed", type=int, default=20261017)
    args = ap.parse_args()

    out = Path(args.out)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    log = open(out / "logs" / "generate.log", "a")

    def say(*a):
        msg = " ".join(str(x) for x in a)
        print(msg, flush=True)
        log.write(msg + "\n")

    say(f"=== make_gr1_plus  {dt.datetime.now().isoformat(timespec='seconds')}  "
        f"repo@{git_head()}  seed={args.seed}  per_level={args.per_level}  out={out}")

    tasks = [t.strip() for t in TASKS_TXT.read_text().splitlines() if t.strip()]
    tex, tex_table = texture_levels()
    (out / "background_textures.json").write_text(json.dumps(tex_table, indent=1))
    say("tasks:", len(tasks), " generative textures per level:",
        {s: [len(tex[s][L]) for L in range(1, 6)] for s in tex})

    P = args.per_level
    variants = []
    for ti, task in enumerate(tasks):
        env_name = env_name_of(task)
        seeds = [args.seed % 100000 * 100 + ti * 1000 + j for j in range(5 * P)]   # 장면 시드 (태스크당 5P개)
        for j, s in enumerate(seeds):
            variants.append(dict(id=f"{env_name}__clean__L0__{j}", task=task, env_name=env_name, robot=ROBOT,
                                 category="clean", level=0, scene_seed=s, params={}))
        for ai, axis in enumerate(AXES):
            rng = np.random.default_rng([args.seed, ti, ai])
            for L in range(1, 6):
                for k in range(P):
                    slot = ti + (L - 1) * P + k          # 태스크마다 한 칸씩 밀어 (수준, 하위유형) 이 고르게
                    variants.append(dict(
                        id=f"{env_name}__{axis}__L{L}__{k}", task=task, env_name=env_name, robot=ROBOT,
                        category=axis, level=L,
                        scene_seed=seeds[(L - 1) * P + k],     # clean__L0__j 와 같은 장면 -> 짝 비교
                        params=make_params(axis, L, k, slot, rng, tex)))

    with open(out / "variants.jsonl", "w") as f:
        for v in variants:
            f.write(json.dumps(v) + "\n")

    # LIBERO-Plus 의 task_classification.json 과 같은 모양
    cls = {}
    for v in variants:
        cls.setdefault(v["env_name"], []).append(
            {"id": v["id"], "category": v["category"], "difficulty_level": v["level"]})
    (out / "task_classification.json").write_text(json.dumps(cls, indent=1))

    cnt = Counter(v["category"] for v in variants)
    sub = Counter((v["category"], v["params"].get("subtype") or v["params"].get("type") or "-")
                  for v in variants if v["category"] != "clean")
    meta = dict(
        name="robocasa_gr1_plus", version="1.0", created=dt.datetime.now().isoformat(timespec="seconds"),
        generator=f"scripts/make_gr1_plus.py @ repo {git_head()}", seed=args.seed, per_level=P,
        base_benchmark="robocasa-gr1-tabletop-tasks (24 tasks, scripts/tasks.txt), robot " + ROBOT,
        perturbation_source=f"LIBERO-Plus github.com/sylvestf/LIBERO-plus @ {LIBERO_PLUS_COMMIT}",
        n_variants=len(variants), per_category=dict(cnt),
        per_subtype={f"{a}/{b}": n for (a, b), n in sorted(sub.items())},
        protocol="1 episode per variant (as LIBERO-Plus num_trials_per_task=1); clean__L0__j shares the scene seed of every <axis>__L{l}__{k} with j=(l-1)*per_level+k",
        env_id_format="ttt.envs.gr1_plus:gr1_plus/<EnvName>_" + ROBOT + "_Env__<all|clean|axis|axis_L<n>>",
        groups={sel: sum(1 for v in variants if v["env_name"] == env_name_of(tasks[0])
                         and (sel == "all" or v["category"] == sel)) for sel in ("all", "clean") + AXES},
    )
    (out / "benchmark.json").write_text(json.dumps(meta, indent=1))

    digest = hashlib.sha256((out / "variants.jsonl").read_bytes()).hexdigest()[:16]
    say("variants:", len(variants), dict(cnt))
    say("subtypes:", meta["per_subtype"])
    say("variants.jsonl sha256[:16] =", digest)
    log.close()


if __name__ == "__main__":
    main()
