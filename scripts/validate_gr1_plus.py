"""GR1-Plus 변형을 실제 시뮬레이터에서 reset 해 보고, 적용 결과를 기록하고, 미리보기를 렌더한다.

    # 전 변형 reset 검사 (렌더 없음, CPU 병렬)
    python scripts/validate_gr1_plus.py --workers 16
    # 미리보기: 태스크 몇 개만 렌더 (EGL, GPU 필요)
    CUDA_VISIBLE_DEVICES=7 MUJOCO_GL=egl python scripts/validate_gr1_plus.py --render --tasks 0,6,13

변형마다 gr1_plus 단일 변형 env 를 만들고 reset 1 회, step 0 회. 적용값은
<root>/logs/episodes_*.jsonl, 요약은 <root>/logs/validate_*.log, 렌더는 <root>/previews/.
렌더 이미지는 정책이 실제로 받는 'video.ego_view_bg_crop_pad_res256_freq20' (256x256) 이다.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

POLICY_KEY = "video.ego_view_bg_crop_pad_res256_freq20"


def preview_variants(variants: list[dict]) -> list[dict]:
    """태스크마다 장면 하나(clean__L0__0 의 시드)에 축 x 수준 섭동을 모두 건 미리보기용 변형.

    벤치마크 변형은 수준마다 장면 시드가 달라 수준 간 비교 그림이 안 된다. 미리보기는
    각 (축, 수준) 의 k=0 변형 파라미터를 그대로 쓰고 장면만 하나로 고정한다.
    """
    out = []
    by_id = {v["id"]: v for v in variants}
    for env_name in dict.fromkeys(v["env_name"] for v in variants):
        clean = by_id[f"{env_name}__clean__L0__0"]
        out.append({**clean, "id": f"{env_name}__clean__L0__preview"})
        for v in variants:
            if v["env_name"] != env_name or v["category"] == "clean":
                continue
            if v["id"].endswith("__0"):
                out.append({**v, "id": v["id"][:-3] + "__preview", "scene_seed": clean["scene_seed"]})
            elif v["category"] == "layout" and v["params"].get("subtype") == "add" and v["id"].endswith("__1"):
                # layout 은 k=0 이 displace, k=1 이 add — 둘 다 보여 준다
                out.append({**v, "id": v["id"][:-3] + "__preview_add", "scene_seed": clean["scene_seed"]})
    return out


def _worker(args):
    ids, root, render, worker_id, extra = args
    os.environ["GR1_PLUS_ROOT"] = root
    tag = "preview" if extra else ("render" if render else "check")
    os.environ["GR1_PLUS_EPISODE_LOG"] = str(Path(root) / "logs" / f"episodes_{tag}_{worker_id:02d}.jsonl")
    import gymnasium as gym
    import numpy as np
    import robocasa  # noqa: F401
    import ttt.envs.gr1_plus as gr1_plus

    gr1_plus.register_variants(root)
    if extra:
        gr1_plus.register_variant_list(extra)

    results = []
    for vid in ids:
        t0 = time.time()
        rec = {"id": vid}
        try:
            env = gym.make(f"gr1_plus/{vid}", enable_render=render)
            obs, info = env.reset()
            rec["lang"] = obs.get("annotation.human.coarse_action")
            img = obs[POLICY_KEY]
            rec["img_mean"] = float(np.asarray(img).mean())
            if render:
                import cv2
                out = Path(root) / "previews" / "frames" / f"{vid}.png"
                out.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(out), cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR))
            env.close()
            rec["ok"] = True
        except Exception as e:  # noqa: BLE001
            rec["ok"] = False
            rec["error"] = f"{type(e).__name__}: {e}"
            rec["trace"] = traceback.format_exc()[-1500:]
        rec["sec"] = round(time.time() - t0, 1)
        results.append(rec)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--tasks", default=None, help="tasks.txt 순서의 태스크 번호, 예: 0,6,13")
    ap.add_argument("--ids", default=None, help="쉼표로 구분한 변형 id (디버깅용)")
    ap.add_argument("--preview", action="store_true", help="태스크마다 한 장면에 축 x 수준을 모두 렌더")
    args = ap.parse_args()

    from ttt.paths import GR1_PLUS_ROOT
    root = Path(args.root or GR1_PLUS_ROOT)
    variants = [json.loads(l) for l in open(root / "variants.jsonl") if l.strip()]
    if args.ids:
        want = set(args.ids.split(","))
        variants = [v for v in variants if v["id"] in want]
    if args.tasks:
        order = list(dict.fromkeys(v["env_name"] for v in variants))
        keep = {order[int(i)] for i in args.tasks.split(",")}
        variants = [v for v in variants if v["env_name"] in keep]
    extra = preview_variants(variants) if args.preview else []
    ids = [v["id"] for v in (extra or variants)]

    tag = "preview" if args.preview else ("render" if args.render else "check")
    log_path = root / "logs" / f"validate_{tag}.log"
    log = open(log_path, "a")

    def say(msg):
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    say(f"=== validate_gr1_plus {tag}  {dt.datetime.now().isoformat(timespec='seconds')}  "
        f"variants={len(ids)} workers={args.workers} CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}")
    chunks = [ids[i::args.workers] for i in range(args.workers)]
    t0 = time.time()
    all_res = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_worker, (c, str(root), args.render or args.preview, i, extra)) for i, c in enumerate(chunks) if c]
        for f in as_completed(futs):
            for r in f.result():
                all_res.append(r)
                if not r["ok"]:
                    say(f"FAIL {r['id']}: {r['error']}\n{r['trace']}")
    n_ok = sum(r["ok"] for r in all_res)
    say(f"done: {n_ok}/{len(all_res)} ok, {time.time() - t0:.0f}s total, "
        f"mean {sum(r['sec'] for r in all_res) / max(1, len(all_res)):.1f}s/variant")
    with open(root / "logs" / f"validate_{tag}_results.jsonl", "a") as f:
        for r in sorted(all_res, key=lambda r: r["id"]):
            r.pop("trace", None)
            f.write(json.dumps(r) + "\n")
    log.close()
    sys.exit(0 if n_ok == len(all_res) else 1)


if __name__ == "__main__":
    main()
