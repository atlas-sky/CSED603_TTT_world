#!/usr/bin/env bash
# TTT-World 배포 이미지 빌드. 레포 루트가 빌드 컨텍스트, envs/pip-cache(pipseed)·benchmarks(benchseed)는 별도 컨텍스트.
#   bash scripts/build_docker.sh [tag]        # 기본 ttt-world:latest
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TAG="${1:-ttt-world:latest}"
SEED="$REPO_ROOT/envs/pip-cache"
BENCH="$REPO_ROOT/benchmarks"
# 없으면 빈 디렉터리로 — 빌드 중에 전부 새로 받는다
mkdir -p "$SEED" "$BENCH" 2>/dev/null || true

DOCKER_BUILDKIT=1 docker buildx build --load --network=host \
  -f "$REPO_ROOT/docker/Dockerfile" \
  --build-context pipseed="$SEED" \
  --build-context benchseed="$BENCH" \
  -t "$TAG" "$REPO_ROOT"
echo "빌드 완료: $TAG"
