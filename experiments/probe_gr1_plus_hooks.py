"""RoboCasa-GR1 24 태스크에서 LIBERO-Plus 섭동을 걸 지점을 실측한다 (렌더 없이, CPU).

태스크마다 몇 개 시드로 reset 해서 지시문, 로봇 init_qpos, 조명, egoview 카메라,
물체 목록을 JSON 으로 남긴다. gr1_plus 벤치마크 설계의 근거 자료.

    python experiments/probe_gr1_plus_hooks.py --out <json> [--seeds 3]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

import robocasa  # noqa: F401  (gym 등록)
from robocasa.utils.gym_utils import GrootRoboCasaEnv  # noqa: F401

TASKS = Path(__file__).resolve().parents[1] / "scripts" / "tasks.txt"


def _name(m, kind, i) -> str:
    return mujoco.mj_id2name(m._model, kind, i) or ""


def probe(env_id: str, seeds: list[int]) -> dict:
    env = gym.make(env_id, enable_render=False)
    inner = env.unwrapped.env
    out = {"env_id": env_id, "episodes": []}
    for s in seeds:
        obs, _ = env.reset(seed=s)
        m = inner.sim.model
        lights = []
        for i in range(m.nlight):
            lights.append(dict(
                pos=m.light_pos[i].round(3).tolist(), dir=m.light_dir[i].round(3).tolist(),
                diffuse=m.light_diffuse[i].round(3).tolist(), ambient=m.light_ambient[i].round(3).tolist(),
                specular=m.light_specular[i].round(3).tolist(),
                directional=bool(m.light_directional[i]), castshadow=bool(m.light_castshadow[i]),
            ))
        cam = m.camera_name2id("egoview")
        meta = inner.get_ep_meta()
        out["episodes"].append(dict(
            seed=s,
            lang=obs.get("annotation.human.coarse_action"),
            init_qpos=np.asarray(inner.robots[0].init_qpos).round(4).tolist(),
            joint_names=list(inner.robots[0].robot_joints),
            lights=lights,
            egoview=dict(pos=m.cam_pos[cam].round(4).tolist(), quat=m.cam_quat[cam].round(4).tolist(),
                         fovy=float(m.cam_fovy[cam]), body=m.body_id2name(m.cam_bodyid[cam])),
            objects=[dict(name=c["name"], cat=c.get("info", {}).get("cat")) for c in meta["object_cfgs"]],
            layout_id=meta.get("layout_id"), style_id=meta.get("style_id"),
            textures=sorted({_name(m, mujoco.mjtObj.mjOBJ_TEXTURE, i) for i in range(m.ntex)}),
            materials=sorted({_name(m, mujoco.mjtObj.mjOBJ_MATERIAL, i) for i in range(m.nmat)}),
        ))
    env.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--tasks", type=int, default=24)
    args = ap.parse_args()
    tasks = [t.strip() for t in TASKS.read_text().splitlines() if t.strip()][: args.tasks]
    res = []
    for t in tasks:
        r = probe(t, list(range(args.seeds)))
        print(t, "|", [e["lang"] for e in r["episodes"]], flush=True)
        res.append(r)
    Path(args.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
