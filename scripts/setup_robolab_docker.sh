#!/usr/bin/env bash
# robolab 도커 컨테이너 안에서 제안서 Wk1–2 실험 env 를 만든다.
#
#   호스트 /home/hjkim/RoboLab  ->  컨테이너 /workspace/robolab  (bind mount)
#   레포는 /workspace/robolab/TTT_world, conda 는 $REPO/envs/miniforge (마운트 위라 컨테이너를 지워도 남는다).
#
# 컨테이너 기본 python 은 IsaacSim 3.11 / torch 2.7 이라 쓰지 않는다. env 는 셋으로 나뉜다:
#   ttt-world    py3.10  torch 2.6   LDA-1B 정책 서버 + ttt 본체
#   robocasa-gr1 py3.10  torch 2.6   RoboCasa-GR1 시뮬레이터 (mujoco 3.2.6)
#   inplace-ttt  py3.11  torch 2.8   In-Place TTT 공식 코드(VeOmni), R3 용
#
# 사용 (호스트에서):
#   docker exec robolab bash /workspace/robolab/TTT_world/scripts/setup_robolab_docker.sh [env ...]
set -eo pipefail   # -u 는 쓰지 않는다: conda 훅(gxx_linux-64 의 deactivate 등)이 미정의 변수를 참조한다

REPO="${REPO:-/workspace/robolab/TTT_world}"
CONDA_DIR="$REPO/envs/miniforge"
BENCH="$REPO/benchmarks"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$REPO/envs/pip-cache}"
[ $# -gt 0 ] || set -- ttt-world robocasa-gr1 inplace-ttt

if [ ! -x "$CONDA_DIR/bin/conda" ]; then
  mkdir -p "$REPO/envs"
  wget -q -O "$REPO/envs/miniforge.sh" \
    https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
  bash "$REPO/envs/miniforge.sh" -b -p "$CONDA_DIR"
  rm -f "$REPO/envs/miniforge.sh"
fi
source "$CONDA_DIR/etc/profile.d/conda.sh"

mkenv () {  # $1=name $2=python
  conda env list | awk '{print $1}' | grep -qx "$1" || conda create -y -q -n "$1" "python=$2"
  conda activate "$1"
  pip install -q --upgrade pip setuptools wheel
}

setup_ttt_world () {
  mkenv ttt-world 3.10
  pip install -r "$REPO/third_party/LDA-1B/requirements.txt"
  # QWen3.py:59 가 flash_attention_2 를 하드코딩한다. torch 2.6 / cu12 / py310 프리빌트 휠.
  pip install "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl"
  pip install -e "$REPO[dev]"
  # deepspeed 는 import 시점에 $CUDA_HOME/bin/nvcc 를 찾는다. 컨테이너에는 CUDA 툴킷이 없으므로 env 안에 넣는다.
  conda install -y -q -c conda-forge "cuda-nvcc=12.4" "cuda-version=12.4"
  mkdir -p "$CONDA_PREFIX/etc/conda/activate.d"
  echo 'export CUDA_HOME=$CONDA_PREFIX' > "$CONDA_PREFIX/etc/conda/activate.d/cuda_home.sh"
}

setup_robocasa_gr1 () {
  # 핀의 근거는 scripts/setup_robocasa_gr1_env.sh 주석 참고 (robosuite v1.5.1, mujoco 3.2.6, transformers 4.57.0).
  [ -d "$BENCH/robocasa-gr1-tabletop-tasks" ] || \
    git clone -q https://github.com/robocasa/robocasa-gr1-tabletop-tasks.git "$BENCH/robocasa-gr1-tabletop-tasks"
  [ -d "$BENCH/robosuite" ] || git clone -q https://github.com/ARISE-Initiative/robosuite.git "$BENCH/robosuite"
  git -C "$BENCH/robosuite" checkout -q v1.5.1

  mkenv robocasa-gr1 3.10
  # torch 를 먼저 깐다. robocasa 가 먼저면 최신 torch(cu13)가 깔리고, 2.6 으로 내려도 cu13 nvidia 휠이 남아 충돌한다.
  pip install torch==2.6.0 torchvision==0.21.0
  pip install -e "$BENCH/robosuite"
  pip install -e "$BENCH/robocasa-gr1-tabletop-tasks"
  pip install tyro gymnasium omegaconf websockets msgpack opencv-python matplotlib imageio imageio-ffmpeg
  # x-transformers 는 LDA requirements 와 같은 핀. 풀어두면 최신판이 accelerated-scan(torch>=2.9)을 끌고 와 torch 를 올린다.
  pip install pydantic av rich diffusers timm qwen_vl_utils \
    "einops==0.8.1" "x-transformers==2.14.2" "hyper-connections==0.3.12" "torch==2.6.0" "torchvision==0.21.0"
  # diffusers/hf-hub/timm 을 풀어두면 최신 diffusers 가 hf-hub 0.36 과 어긋나 lda import 가 죽는다. LDA requirements 와 같은 핀.
  pip install "transformers==4.57.0" "accelerate==1.5.2" "diffusers==0.35.1" "huggingface-hub==0.36.0" "timm==1.0.22"
  pip install "mujoco==3.2.6"
  # 호스트에 glvnd 로더(libEGL.so.1)가 없고 드라이버의 libEGL_nvidia.so.0 만 있는 머신용 (MUJOCO_GL=egl)
  conda install -y -q -c conda-forge libegl libgl
  # 에셋(8.8GB)이 이미 있으면 다시 받지 않는다 (도커 빌드는 빌드 컨텍스트에서 복사해 온다)
  [ -n "$(ls -A "$BENCH/robocasa-gr1-tabletop-tasks/robocasa/models/assets/objects" 2>/dev/null)" ] || \
    python "$BENCH/robocasa-gr1-tabletop-tasks/robocasa/scripts/download_tabletop_assets.py" -y
}

setup_inplace_ttt () {
  # benchmarks/In-Place-TTT/README.md 의 Environment Setup 그대로. byted-wandb 는 사내 패키지라 뺀다.
  [ -d "$BENCH/In-Place-TTT" ] || git clone -q https://github.com/ByteDance-Seed/In-Place-TTT.git "$BENCH/In-Place-TTT"
  mkenv inplace-ttt 3.11
  pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
  pip install "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp311-cp311-linux_x86_64.whl"
  pip install "veomni @ git+https://github.com/ByteDance-Seed/VeOmni.git@9b91e164bea9e17f17ed490aab5e076c2335ca25"
  pip install liger-kernel torchdata blobfile datasets diffusers tiktoken timm opt_einsum einops wandb
  pip install transformers==4.57.3
}

for t in "$@"; do
  echo "================ $t ================"
  "setup_${t//-/_}"
  conda deactivate
done
echo "완료: source $CONDA_DIR/etc/profile.d/conda.sh && conda activate <env>"
