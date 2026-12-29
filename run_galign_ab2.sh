#!/usr/bin/env bash
# 修正版 A/B：按标准基线环境变量（含 STAGE_GRIP_*）跑 128 局 seed 69171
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
  local out="output/gab2_${tag}_ep128.json"
  local log="output/gab2_${tag}_ep128.log"
  echo "=== $tag ==="
  env "$@" OUT="$out" ~/env_isaaclab/bin/python eval_stage_budget.py > "$log" 2>&1
  echo "exit=$? tag=$tag"
  grep -E "Full Successes|GRASP  |LIFT  |TRANSPORT  |TO-DIAG" "$log" | tail -n 8
}

run_one ctrl   STAGE_GRASP_ALIGN=0
run_one reach  STAGE_GRASP_ALIGN=1 STAGE_GRASP_ALIGN_STAGES=REACH \
  STAGE_GRASP_ALIGN_LOG="$HOME/stage_vla/output/gab2_reach_detail.log"
run_one rg     STAGE_GRASP_ALIGN=1 STAGE_GRASP_ALIGN_STAGES=REACH,GRASP \
  STAGE_GRASP_ALIGN_LOG="$HOME/stage_vla/output/gab2_rg_detail.log"
echo ALLDONE
