#!/usr/bin/env bash
# RoboCasa-GR1-Tabletop 평가용 env.
#
# 기존 robocasa env 를 재사용할 수 없는 이유:
#   1) robocasa-gr1-tabletop-tasks 의 setup.py 는 name="robocasa" 라, 기존 env 에
#      editable 로 깔린 kitchen RoboCasa(IC4R/benchmarks/robocasa)를 덮어쓴다.
#   2) mujoco==3.2.6 로 고정되어 기존 env 의 3.3.1 을 다운그레이드한다.
#   (그 외 numpy==1.26.4 / numba==0.61.2 고정, 기존 env 는 python 3.12)
#
# README 의 Isaac-GR00T 설치는 건너뛴다 — LDA 의 eval 코드는 gr00t 를 import 하지 않는다.
# 대신 model2robocasa_interface_with_history.py 가 lda.share_tools 를 거쳐
# torch/torchvision 을 요구하므로 torch 를 넣는다(GPU 빌드, ttt-world 와 동일 버전).
set -euo pipefail

ENV_NAME="${1:-robocasa-gr1}"
BENCH=/home/khj20343/TTT_world/benchmarks
GR1_REPO="$BENCH/robocasa-gr1-tabletop-tasks"

source /home1/khj20343/anaconda3/etc/profile.d/conda.sh
conda create -y -c conda-forge -n "$ENV_NAME" python=3.10
conda activate "$ENV_NAME"

pip install --upgrade -q setuptools wheel

# robosuite 는 v1.5.1 로 고정한다. README 는 git master 를 지시하지만 그건 틀렸다:
#   robocasa/__init__.py:124  assert robosuite.__version__ in ["1.5.0", "1.5.1"]
# 게다가 master(v1.5.2)는 mujoco>=3.3.0 을 요구해 robocasa-gr1 의 mujoco==3.2.6 과 충돌한다.
# v1.5.1 은 mujoco>=3.2.3 이라 둘 다 만족한다.
ROBOSUITE_TAG=v1.5.1
if [ ! -d "$BENCH/robosuite" ]; then
  git clone -q https://github.com/ARISE-Initiative/robosuite.git "$BENCH/robosuite"
fi
git -C "$BENCH/robosuite" checkout -q "$ROBOSUITE_TAG"
pip install -e "$BENCH/robosuite"
pip install -e "$GR1_REPO"

# torch 는 lda.share_tools import 경로 때문에 필요하다. GPU 빌드로 넣고
# ttt-world env 와 같은 버전(2.6.0 / 0.21.0, cu124)으로 맞춘다 —
# 두 env 가 같은 체크포인트와 전처리 코드를 공유하므로 버전이 갈리면 원인 분리가 어려워진다.
pip install torch==2.6.0 torchvision==0.21.0
pip install tyro gymnasium omegaconf websockets msgpack opencv-python matplotlib imageio imageio-ffmpeg

# LDA 의 eval 인터페이스가 lda.model.framework.share_tools 를 import 하는데,
# 그 패키지 __init__ 이 모든 framework 서브모듈을 auto-import 한다.
# 결과적으로 시뮬레이터 쪽 env 에도 모델 스택 전체가 필요하다.
#   주의: transformers 는 4.57.0 으로 고정해야 한다. 5.x 에서는
#   "non-default argument 'training_task_weights' follows default argument" 로 죽는다.
#   또한 framework/__init__.py:33 의 except 블록이 PureOverwatch 에 없는 .log 를 부르기 때문에
#   어떤 import 실패든 'PureOverwatch object has no attribute log' 로 둔갑해 원인이 가려진다.
pip install pydantic av rich einops diffusers timm qwen_vl_utils x_transformers hyper_connections
pip install "transformers==4.57.0" "accelerate==1.5.2"

# robosuite v1.5.1 은 mujoco 상한이 없어서 설치 중 최신(3.11.x)으로 올라간다.
# robocasa/__init__.py:110 이 정확히 3.2.6 을 요구하므로 마지막에 되돌린다.
pip install "mujoco==3.2.6"

echo "== 설치 확인 =="
python - <<'PY'
import robocasa, robosuite, mujoco, numpy, torch, tyro, gymnasium
import os
print("robocasa   :", os.path.dirname(robocasa.__file__))
print("robosuite  :", robosuite.__version__)
print("mujoco     :", mujoco.__version__, "| numpy:", numpy.__version__)
print("torch      :", torch.__version__, "| cuda build:", torch.version.cuda,
      "| is_available:", torch.cuda.is_available(), "(로그인 노드에선 False 가 정상)")
from robocasa.utils.gym_utils import GrootRoboCasaEnv
print("GrootRoboCasaEnv import OK")
PY
echo "완료: conda activate $ENV_NAME"
echo "다음: python $GR1_REPO/robocasa/scripts/download_tabletop_assets.py -y"
