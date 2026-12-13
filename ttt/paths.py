"""공유 스토리지 경로를 한 곳에서 정한다.

seungjoo 컨테이너는 jihwan 과 datasets/ results/ pretrained/ 를 공유하므로, 새로 만드는
산출물은 전부 seungjoo/ 네임스페이스 아래에 둔다. 나중에 별도
스토리지로 옮길 때 환경변수 하나만 바꾸면 되도록 경로를 코드 깊숙이 박지 않는다.

    SEUNGJOO_DATASETS   기본값 <repo>/datasets/seungjoo
"""

from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

SEUNGJOO_DATASETS = Path(os.environ.get("SEUNGJOO_DATASETS", REPO / "datasets" / "seungjoo"))

# RoboCasa-GR1 에 LIBERO-Plus 섭동을 건 벤치마크 (scripts/make_gr1_plus.py 가 만든다)
GR1_PLUS_ROOT = Path(os.environ.get("GR1_PLUS_ROOT", SEUNGJOO_DATASETS / "robocasa_gr1_plus"))
