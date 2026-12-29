#!/usr/bin/env bash
# 无人值守队列：等当前 500 局跑完后，继续跑 band015 的两个种子，最后汇总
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
export EPS=500
export NENV=32

echo "[QUEUE] start $(date -Is)"

# 1. 等正在跑的 500 局结束
while pgrep -f eval_stage_budget.py > /dev/null 2>&1; do
  sleep 20
done
echo "[QUEUE] gpu free $(date -Is)"

run_one () {
  local tag="$1"; local seed="$2"; shift 2
  local out="output/gab500_${tag}_ep500.json"
  local log="output/gab500_${tag}_ep500.log"
  if [ -f "$out" ]; then echo "=== skip $tag (exists) ==="; return 0; fi
  echo "=== $tag seed=$seed ==="
  SEED="$seed" OUT="$out" "$@" ~/env_isaaclab/bin/python eval_stage_budget.py > "$log" 2>&1
  echo "exit=$? tag=$tag $(date -Is)"
  grep -E "Full Successes|GRASP  |LIFT  |TRANSPORT  " "$log" | tail -n 6
}

# 2. band015 的另两个种子（band015 = 只在 +-0.15 rad 内做边缘对齐）
run_one s65136_band015 65136 env STAGE_GRASP_ALIGN=1 STAGE_GRASP_ALIGN_STAGES=REACH,GRASP STAGE_GRASP_ALIGN_MAX_RAD=0.15
run_one s66760_band015 66760 env STAGE_GRASP_ALIGN=1 STAGE_GRASP_ALIGN_STAGES=REACH,GRASP STAGE_GRASP_ALIGN_MAX_RAD=0.15

# 3. 汇总
~/env_isaaclab/bin/python summarize_galign.py > output/galign_summary.md 2>&1
echo "[QUEUE] summary -> output/galign_summary.md"
echo ALLDONE
