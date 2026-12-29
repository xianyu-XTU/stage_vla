#!/usr/bin/env bash
# 32 局探针：确认 GRASP 边缘对齐的方向符号与收敛性
set -u
cd ~/stage_vla
export ISAACSIM_ASSET_ROOT="${ISAACSIM_ASSET_ROOT:-/home/xtu/isaac_local}"
export TMPDIR="${TMPDIR:-$HOME/.cache/isaac_assets}"
export OMNI_KIT_ACCEPT_EULA=YES
export STAGE_YAW_LIMIT=0.01
export STAGE_GRASP_ALIGN=1
export STAGE_GRASP_ALIGN_LOG="$HOME/stage_vla/output/galign_s69171.log"
rm -f "$STAGE_GRASP_ALIGN_LOG"
EPS=32 NENV=32 SEED=69171 \
  OUT=output/galign_probe_s69171_ep32.json \
  ~/env_isaaclab/bin/python eval_stage_budget.py \
  > output/galign_probe_s69171.log 2>&1
echo "exit=$?"
tail -n 30 output/galign_probe_s69171.log
