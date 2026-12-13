"""GR1-Plus 세분화 스윕: 효과가 컸던 두 축(카메라, 노이즈)을 파라미터 하나씩, 더 촘촘한 값으로.

원래 벤치마크(make_gr1_plus.py)에서 카메라는 가장 약한 L1 에서 이미 무너졌고(공전 1–15° 1/16,
화각 85–93° 3/16), 노이즈는 두 단계씩 묶여 칸당 4–5 에피소드뿐이었다. 그래서
  카메라: 0 과 원래 L1 사이를 촘촘히, yaw/pitch·방위각/고도를 분리해 한 번에 하나만 바꾼다.
  노이즈: LIBERO-Plus 의 10단계 심각도를 묶지 않고 모두.
장면 시드는 원래 벤치마크의 clean__L0__0..9 시드를 그대로 쓴다 -> 지난 평가의 clean 결과와 짝 비교.
칸(스윕, 값)마다 태스크당 2 에피소드(시드 2개, 칸마다 돌려 가며).

    python scripts/make_gr1_plus_fine.py [--out DIR] [--per-task 2]
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from ttt.paths import SEUNGJOO_DATASETS  # noqa: E402

BASE = SEUNGJOO_DATASETS / "robocasa_gr1_plus"          # 장면 시드를 가져올 원래 벤치마크
NOISE_TYPES = ("motion_blur", "gaussian_blur", "zoom_blur", "fog", "glass_blur")

# (category, axis, 스윕 파라미터 이름, 값들, 값 -> params)
SWEEPS = [
    ("camera_azimuth", "camera", "azimuth_deg", [1, 2, 3, 5, 7, 10, 15],
     lambda x, sgn: {"subtype": "orbit", "azimuth_deg": float(x * sgn), "elevation_deg": 0}),
    ("camera_elevation", "camera", "elevation_deg", [2, 4, 6, 10, 15],
     lambda x, sgn: {"subtype": "orbit", "azimuth_deg": 0.0, "elevation_deg": float(x)}),
    ("camera_yaw", "camera", "yaw_deg", [1, 2, 3, 5, 7, 10],
     lambda x, sgn: {"subtype": "rotate", "yaw_deg": float(x * sgn), "pitch_deg": 0.0}),
    ("camera_pitch", "camera", "pitch_deg", [1, 2, 3, 5, 7, 10],
     lambda x, sgn: {"subtype": "rotate", "yaw_deg": 0.0, "pitch_deg": float(x * sgn)}),
    ("camera_fov", "camera", "fovy_deg", [78, 79, 80, 82, 85, 90, 100],
     lambda x, sgn: {"subtype": "fov", "fovy_deg": float(x)}),
] + [
    (f"noise_{t}", "noise", "severity", list(range(1, 11)),
     (lambda t: lambda x, sgn: {"type": t, "severity": int(x)})(t))
    for t in NOISE_TYPES
]


def git_head() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(SEUNGJOO_DATASETS / "robocasa_gr1_plus_fine"))
    ap.add_argument("--per-task", type=int, default=2, help="칸(스윕, 값)마다 태스크당 에피소드 수")
    ap.add_argument("--seed", type=int, default=20261018)
    args = ap.parse_args()

    out = Path(args.out)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    log = open(out / "logs" / "generate.log", "a")

    def say(*a):
        msg = " ".join(str(x) for x in a)
        print(msg, flush=True)
        log.write(msg + "\n")

    say(f"=== make_gr1_plus_fine  {dt.datetime.now().isoformat(timespec='seconds')}  repo@{git_head()}  "
        f"seed={args.seed}  per_task={args.per_task}  out={out}")
    base = [json.loads(l) for l in open(BASE / "variants.jsonl") if l.strip()]
    clean = {}
    for v in base:
        if v["category"] == "clean":
            clean.setdefault(v["env_name"], []).append(v)
    tasks = list(dict.fromkeys(v["env_name"] for v in base))

    variants = []
    for ti, env_name in enumerate(tasks):
        seeds = [c["scene_seed"] for c in sorted(clean[env_name], key=lambda c: int(c["id"].rsplit("__", 1)[1]))]
        cell = 0
        for si, (cat, axis, pname, values, mk) in enumerate(SWEEPS):
            rng = np.random.default_rng([args.seed, ti, si])
            for li, x in enumerate(values, start=1):
                for k in range(args.per_task):
                    seed = seeds[(cell * args.per_task + k + ti) % len(seeds)]   # 칸마다 시드를 돌려 쓴다
                    sgn = 1 if rng.random() < 0.5 else -1
                    p = mk(x, sgn)
                    variants.append(dict(
                        id=f"{env_name}__{cat}__L{li}__{k}", task=base[0]["task"].split("/")[0] + "/"
                        + f"{env_name}_{base[0]['robot']}_Env", env_name=env_name, robot=base[0]["robot"],
                        category=cat, axis=axis, level=li, sweep_param=pname, sweep_value=x,
                        scene_seed=seed, params=p))
                cell += 1

    with open(out / "variants.jsonl", "w") as f:
        for v in variants:
            f.write(json.dumps(v) + "\n")
    cnt = Counter(v["category"] for v in variants)
    meta = dict(
        name="robocasa_gr1_plus_fine", version="1.0", created=dt.datetime.now().isoformat(timespec="seconds"),
        generator=f"scripts/make_gr1_plus_fine.py @ repo {git_head()}", seed=args.seed, per_task=args.per_task,
        base_benchmark=str(BASE), paired_clean="scene seeds = base benchmark clean__L0__0..9 seeds",
        sweeps={cat: {"axis": axis, "param": pname, "values": values} for cat, axis, pname, values, _ in SWEEPS},
        n_variants=len(variants), per_category=dict(cnt),
        env_id_format="ttt.envs.gr1_plus:gr1_plus/<EnvName>_GR1ArmsAndWaistFourierHands_Env__<category>  "
                      "(set GR1_PLUS_ROOT to this folder)")
    (out / "benchmark.json").write_text(json.dumps(meta, indent=1))
    digest = hashlib.sha256((out / "variants.jsonl").read_bytes()).hexdigest()[:16]
    say("variants:", len(variants), dict(cnt))
    say("variants.jsonl sha256[:16] =", digest)
    log.close()


if __name__ == "__main__":
    main()
