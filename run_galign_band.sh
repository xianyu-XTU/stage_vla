#!/usr/bin/env bash
# 容差带版对齐：只修小角度偏差，大角度保持策略原有边缘抓取
set -u
cd ~/stage_vla
export ISAACSIM_ASSET_ROOT="${ISAACSIM_ASSET_ROOT:-/home/xtu/isaac_local}"
export TMPDIR="${TMPDIR:-$HOME/.cache/isaac_assets}"
export OMNI_KIT_ACCEPT_EULA=YES
export STAGE_GRIP_INITIAL_FORCE=1.0
export STAGE_GRIP_MIN_FORCE=0.5
export STAGE_GRIP_MAX_COMP=0.0015
export STAGE_GRIP_COUPLE=1
export STAGE_YAW_LIMIT=0.01
export GRASP_BUDGET=260
export LIFT_BUDGET=700

run_one () {
  local tag="$1"; shift
  local out="output/gab3_${tag}_ep128.json"
  local log="output/gab3_${tag}_ep128.log"
  echo "=== $tag ==="
  env "$@" OUT="$out" ~/env_isaaclab/bin/python eval_stage_budget.py > "$log" 2>&1
  echo "exit=$? tag=$tag"
  grep -E "Full Successes|GRASP  |LIFT  |TRANSPORT  " "$log" | tail -n 6
}

run_one band015 STAGE_GRASP_ALIGN=1 STAGE_GRASP_ALIGN_STAGES=REACH,GRASP \
  STAGE_GRASP_ALIGN_MAX_RAD=0.15 \
  STAGE_GRASP_ALIGN_LOG="$HOME/stage_vla/output/gab3_band015_detail.log"
run_one band026 STAGE_GRASP_ALIGN=1 STAGE_GRASP_ALIGN_STAGES=REACH,GRASP \
  STAGE_GRASP_ALIGN_MAX_RAD=0.26 \
  STAGE_GRASP_ALIGN_LOG="$HOME/stage_vla/output/gab3_band026_detail.log"
echo ALLDONE
