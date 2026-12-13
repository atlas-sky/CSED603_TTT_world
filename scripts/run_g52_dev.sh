#!/usr/bin/env bash
# §5.2 dev: fixed-layer baseline 의 묶음 g 고르기 + grounding 점검. 테스트 seed(0–9)와 겹치지 않는 dev seed 100–102.
#   bash scripts/run_g52_dev.sh
set -uo pipefail
REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
cd "$REPO"
ROOT=results/g52_dev
EP=${EP:-100:103}
SHIFT=${SHIFT:-camera}
G="${GPUS:-0 1 2 3}"
declare -A CONDS=(
  [frozen]="--select none"
  [fixed0_id]="--select fixed:0 --tokens none --target id"
  [fixed1_id]="--select fixed:1 --tokens none --target id"
  [fixed2_id]="--select fixed:2 --tokens none --target id"
  [fixed3_id]="--select fixed:3 --tokens none --target id"
  [guided_id]="--select guided --tokens instruction --target id --debug-dir $ROOT/guided_id/debug --debug-every 10"
)
for name in frozen guided_id fixed0_id fixed1_id fixed2_id fixed3_id; do
  echo "== $(date +%T) $name"
  REPO=$REPO OUT=$ROOT/$name SERVER=guided SHIFT=$SHIFT GPUS="$G" SLOTS_PER_GPU=2 BASE_PORT=6500 EPISODES=$EP \
    GUIDED_ARGS="${CONDS[$name]}" bash scripts/collect_rollouts.sh 2>&1 | tail -1
done
echo "== $(date +%T) dev done"
