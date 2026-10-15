# syntax=docker/dockerfile:1.4
# TTT-World 실험 이미지: LDA-1B 정책 서버 + RoboCasa-GR1 시뮬레이터 + In-Place TTT (제안서 Wk1–2).
#
# env 는 scripts/setup_robolab_docker.sh 로 만든다 (robolab 컨테이너와 같은 절차·같은 핀).
# 가중치/데이터셋/결과는 이미지에 넣지 않고 볼륨으로 붙인다 — docs/robolab_docker_setup.md 참고.
#
# 빌드 (레포 루트에서): bash scripts/build_docker.sh
#   pipseed  = envs/pip-cache  (있으면 pip 재다운로드를 줄인다)
#   benchseed = benchmarks/    (있으면 robocasa 에셋 8.8GB 를 다시 받지 않는다)
ARG ISAACLAB_TAG=2.2.0

# env 를 만드는 단계. 최종 이미지에는 결과(/workspace/TTT_world)만 옮기므로 가벼운 CUDA 베이스로 둔다.
FROM nvidia/cuda:12.4.1-base-ubuntu22.04 AS sys

ENV DEBIAN_FRONTEND=noninteractive \
    REPO=/workspace/TTT_world \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics \
    MUJOCO_GL=egl \
    PYOPENGL_PLATFORM=egl

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates git wget build-essential ffmpeg tmux \
        libegl1 libgl1 libgles2 libglvnd0 libglib2.0-0 libsm6 libxext6 libxrender1 \
    && rm -rf /var/lib/apt/lists/*
# MuJoCo EGL 이 NVIDIA 드라이버를 고르도록 (드라이버 라이브러리는 nvidia runtime 이 graphics capability 로 주입한다)
RUN mkdir -p /usr/share/glvnd/egl_vendor.d && \
    echo '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}' \
      > /usr/share/glvnd/egl_vendor.d/10_nvidia.json

# ---------------------------------------------------------------- builder
FROM sys AS builder
WORKDIR $REPO
COPY . $REPO
RUN --mount=type=bind,from=benchseed,target=/benchseed \
    mkdir -p benchmarks && cp -a /benchseed/. benchmarks/
# pipseed 는 rw 바인드라 pip 가 쓴 것은 버려지고 이미지에 남지 않는다.
RUN --mount=type=bind,from=pipseed,target=/pipcache,rw \
    PIP_CACHE_DIR=/pipcache bash scripts/setup_robolab_docker.sh ttt-world robocasa-gr1 inplace-ttt \
 && envs/miniforge/bin/conda clean -afy \
 && find envs/miniforge benchmarks -name __pycache__ -type d -prune -exec rm -rf {} +
# 레이어 하나가 수십 GB 면 push 가 끊긴다. 1.5GB 이하 묶음으로 나눠 아래에서 COPY 32번으로 붙인다.
RUN envs/miniforge/bin/python scripts/docker_split_layers.py $REPO /split --slots 32 --chunk-gb 1.5

# ---------------------------------------------------------------- runtime
# robolab 이미지와 같은 베이스. curl·git·unzip 과 NVIDIA EGL 설정은 베이스에 있고, 개발 도구는
# robolab Dockerfile 과 같이 더한다. builder 와 같은 Ubuntu 22.04 라 만든 env 를 그대로 옮겨 쓴다.
FROM nvcr.io/nvidia/isaac-lab:${ISAACLAB_TAG} AS runtime
ENV REPO=/workspace/TTT_world \
    MUJOCO_GL=egl \
    PYOPENGL_PLATFORM=egl
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ffmpeg htop iputils-ping git-lfs nvtop tmux vim zip less \
        libegl1 libgl1 libgles2 libglvnd0 libglib2.0-0 libsm6 libxext6 libxrender1 \
    && rm -rf /var/lib/apt/lists/*

# ---------------------------------------------------------------- final
FROM runtime
COPY --from=builder /split/00/ /
COPY --from=builder /split/01/ /
COPY --from=builder /split/02/ /
COPY --from=builder /split/03/ /
COPY --from=builder /split/04/ /
COPY --from=builder /split/05/ /
COPY --from=builder /split/06/ /
COPY --from=builder /split/07/ /
COPY --from=builder /split/08/ /
COPY --from=builder /split/09/ /
COPY --from=builder /split/10/ /
COPY --from=builder /split/11/ /
COPY --from=builder /split/12/ /
COPY --from=builder /split/13/ /
COPY --from=builder /split/14/ /
COPY --from=builder /split/15/ /
COPY --from=builder /split/16/ /
COPY --from=builder /split/17/ /
COPY --from=builder /split/18/ /
COPY --from=builder /split/19/ /
COPY --from=builder /split/20/ /
COPY --from=builder /split/21/ /
COPY --from=builder /split/22/ /
COPY --from=builder /split/23/ /
COPY --from=builder /split/24/ /
COPY --from=builder /split/25/ /
COPY --from=builder /split/26/ /
COPY --from=builder /split/27/ /
COPY --from=builder /split/28/ /
COPY --from=builder /split/29/ /
COPY --from=builder /split/30/ /
COPY --from=builder /split/31/ /

WORKDIR $REPO
# CUDA_HOME: deepspeed 가 import 시점에 nvcc 를 찾는다. 이미지에는 CUDA 툴킷 대신 ttt-world env 의 nvcc 12.4 가 있다.
ENV PATH=/root/.local/bin:$REPO/envs/miniforge/bin:$PATH \
    CUDA_HOME=$REPO/envs/miniforge/envs/ttt-world
RUN conda init bash >/dev/null && echo 'conda activate ttt-world' >> /root/.bashrc

VOLUME ["/workspace/TTT_world/pretrained", "/workspace/TTT_world/datasets", "/workspace/TTT_world/results"]
# 베이스의 ENTRYPOINT 는 Isaac Sim 을 띄운다 (/isaac-sim/runheadless.sh).
ENTRYPOINT []
CMD ["bash"]
