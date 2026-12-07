"""학습에 쓰이지 않은 RoboCasa-GR1 전문가 데모를 태스크마다 몇 개씩 받는다.

LDA-robocasa 는 gr1_unified.*_1000 (태스크당 1000 개)으로 학습했다. 같은 HF 데이터셋의 gr1_arms_waist.* 는
같은 로봇 · 같은 태스크 · 같은 형식으로 태스크당 ~10,000 개이고, 그중 1000 개만 gr1_unified 와 trajectory_id 가
겹친다. 겹치지 않는 것에서 고른다. 두 묶음은 폴더 이름이 달라서(CanToDrawer vs PnPCanToDrawerClose)
태스크 문장으로 짝을 짓는다.

결과: <out>/gr1_arms_waist.<Name>/... (HF 레이아웃 그대로) + <out>/heldout_selection.json
      {gr1_unified 태스크 이름: {"dir": "gr1_arms_waist.<Name>", "episodes": [episode_index, ...]}}

    python scripts/download_heldout_gr1.py --out datasets/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim --n 4
"""

import argparse
import json
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from huggingface_hub import HfApi, hf_hub_download

REPO_ID = "nvidia/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim"
SUFFIX = "_GR1ArmsAndWaistFourierHands_1000"
VIDEO_KEY = "observation.images.ego_view"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=4, help="태스크당 에피소드 수")
    args = ap.parse_args()
    get = lambda p: Path(hf_hub_download(REPO_ID, p, repo_type="dataset", local_dir=args.out))  # noqa: E731

    names = [f.path for f in HfApi().list_repo_tree(REPO_ID, repo_type="dataset")]
    aw_dirs = sorted(n for n in names if n.startswith("gr1_arms_waist."))
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda d: [get(f"{d}/meta/{m}") for m in ("info.json", "tasks.jsonl", "episodes.jsonl", "modality.json")], aw_dirs))

    def task_text(d: Path) -> str:
        return next(json.loads(l)["task"] for l in open(d / "meta/tasks.jsonl") if json.loads(l)["task"])

    aw_by_text = {task_text(args.out / d): d for d in aw_dirs}
    selection, todo = {}, []
    for u in sorted(args.out.glob(f"gr1_unified.*{SUFFIX}")):
        task = u.name[len("gr1_unified."):-len(SUFFIX)]
        d = aw_by_text[task_text(u)]
        train_ids = {json.loads(l)["trajectory_id"] for l in open(u / "meta/episodes.jsonl")}
        eps = [json.loads(l) for l in open(args.out / d / "meta/episodes.jsonl")]
        held = [e["episode_index"] for e in eps if e["trajectory_id"] not in train_ids]
        pick = np.random.default_rng(zlib.crc32(task.encode())).permutation(held)[:args.n].tolist()
        chunk = json.load(open(args.out / d / "meta/info.json"))["chunks_size"]
        selection[task] = {"dir": d, "episodes": pick, "n_heldout": len(held), "n_total": len(eps)}
        for e in pick:
            c = e // chunk
            todo += [f"{d}/data/chunk-{c:03d}/episode_{e:06d}.parquet",
                     f"{d}/videos/chunk-{c:03d}/{VIDEO_KEY}/episode_{e:06d}.mp4"]
        print(f"{task:55s} <- {d:40s} held-out {len(held)}/{len(eps)}", flush=True)

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(get, todo))
    (args.out / "heldout_selection.json").write_text(json.dumps(selection, indent=1))
    print(f"{len(todo)} files, {len(selection)} tasks")


if __name__ == "__main__":
    main()
