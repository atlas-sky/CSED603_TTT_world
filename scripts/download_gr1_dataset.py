"""RoboCasa-GR1 데모(nvidia/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim 의 gr1_unified.*_1000) 다운로드.

LDA 의 download_gr00t_ft_data.py 는 레포 전체를 재귀 조회해서, 토큰 없이 돌리면 목록 페이지가
수백 개라 HF 가 429 로 끊는다. 여기서는 폴더 단위로만 조회하고, 429/5xx 는 백오프로 재시도한다.
이미 받은 파일은 hf_hub_download 가 건너뛰므로 몇 번이고 다시 돌려도 된다.

    python scripts/download_gr1_dataset.py --out datasets/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim [--tasks N]
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

REPO_ID = "nvidia/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim"
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "third_party" / "LDA-1B" / "examples" / "Robocasa_tabletop" / "train_files"))
from download_gr00t_ft_data import FOLDERS  # noqa: E402  (24 태스크 목록은 LDA 의 것을 그대로 쓴다)


def retry(fn, *a, **kw):
    for i in range(8):
        try:
            return fn(*a, **kw)
        except Exception as e:  # noqa: BLE001
            code = getattr(getattr(e, "response", None), "status_code", None)
            if code not in (429, 500, 502, 503, 504) and "timed out" not in str(e).lower():
                raise
            wait = min(300, 15 * 2**i)
            print(f"    {code or 'timeout'} -> {wait}s 대기", flush=True)
            time.sleep(wait)
    raise RuntimeError("재시도 초과")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", type=int, default=len(FOLDERS), help="앞에서부터 N 개 태스크만")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    api = HfApi()

    for folder in FOLDERS[: args.tasks]:
        files = retry(
            lambda: [
                f.path
                for f in api.list_repo_tree(REPO_ID, path_in_repo=folder, repo_type="dataset", recursive=True)
                if hasattr(f, "size")
            ]
        )
        print(f"[*] {folder}: {len(files)} files", flush=True)
        dl = lambda p: retry(hf_hub_download, REPO_ID, p, repo_type="dataset", local_dir=args.out)  # noqa: E731
        with ThreadPoolExecutor(args.workers) as ex:
            list(ex.map(dl, files))
    print("완료")


if __name__ == "__main__":
    main()
