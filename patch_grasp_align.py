"""Gripper edge alignment during GRASP (env-gated, controller-side).

During GRASP the yaw channel is driven analytically instead of by the policy:
the finger closing axis (right_tip - left_tip) is rotated onto the nearest pair
of cube faces, i.e. the yaw error is wrapped to +-45 deg. Position and gripper
channels are untouched, and only rows currently in GRASP are copied into the
environment action, so no other stage is affected.

Enable with:
    STAGE_GRASP_ALIGN=1
    STAGE_GRASP_ALIGN_KP=2.5          # proportional gain (rad/step per rad error)
    STAGE_GRASP_ALIGN_RATE=0.02       # cap, rad/step
    STAGE_GRASP_ALIGN_SIGN=1          # +1 if positive yaw command raises finger yaw
    STAGE_GRASP_ALIGN_LOG=output/galign.log

Usage:
    python patch_grasp_align.py            # apply + py_compile
    python patch_grasp_align.py --revert   # restore backup
"""

from __future__ import annotations

import argparse
import py_compile
import shutil
from pathlib import Path

TARGET = Path("action/franka/controller/franka_controller.py")
BACKUP = Path("action/franka/controller/franka_controller.py.bak_pregraspalign")
MARK = "# [GRASP-ALIGN]"

MATH_ANCHOR = "import os\n"
MATH_BLOCK = "import math\nimport os\n"

HELPER_ANCHOR = "from action.franka.controller.upright import object_upright_axis_angle_xyzw\n"
HELPER_BLOCK = '''from action.franka.controller.upright import object_upright_axis_angle_xyzw


''' + MARK + ''' edge-alignment settings (see patch_grasp_align.py)
_GALIGN_ON = os.environ.get("STAGE_GRASP_ALIGN", "0") == "1"
_GALIGN_KP = float(os.environ.get("STAGE_GRASP_ALIGN_KP", "2.5"))
_GALIGN_RATE = float(os.environ.get("STAGE_GRASP_ALIGN_RATE", "0.02"))
_GALIGN_SIGN = float(os.environ.get("STAGE_GRASP_ALIGN_SIGN", "1"))
_GALIGN_LOG = os.environ.get("STAGE_GRASP_ALIGN_LOG", "").strip()
_GALIGN_DEBUG_EVERY = int(os.environ.get("STAGE_GRASP_ALIGN_DEBUG_EVERY", "10"))
_GALIGN_STAGES = frozenset(
    part.strip().upper()
    for part in os.environ.get("STAGE_GRASP_ALIGN_STAGES", "REACH,GRASP").split(",")
    if part.strip()
)
_GALIGN_GATE_RAD = float(os.environ.get("STAGE_GRASP_ALIGN_GATE_RAD", "0"))
_GALIGN_MAX_RAD = float(os.environ.get("STAGE_GRASP_ALIGN_MAX_RAD", "0"))
_GALIGN_STEPS = [0]


def _galign_wrap_pi(value):
    return (value + math.pi) % (2.0 * math.pi) - math.pi


def _galign_yaw_from_quat(quat):
    x = quat[:, 0]
    y = quat[:, 1]
    z = quat[:, 2]
    w = quat[:, 3]
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _galign_edge_error(state):
    """Yaw error (rad) between the finger closing axis and the nearest face pair."""
    quat = torch.as_tensor(state["object_quaternion"], dtype=torch.float32)
    left = torch.as_tensor(state["left_tip"], dtype=torch.float32)
    right = torch.as_tensor(state["right_tip"], dtype=torch.float32)
    axis = right - left
    object_yaw = _galign_yaw_from_quat(quat)
    finger_yaw = torch.atan2(axis[:, 1], axis[:, 0])
    error = _galign_wrap_pi(object_yaw - finger_yaw)
    return error - torch.round(error / (math.pi / 2.0)) * (math.pi / 2.0)
'''

YAW_ANCHOR = "        isaac_action[:, 5] = action[:, 3] * self.yaw_limit_rad\n"

YAW_BLOCK = '''        isaac_action[:, 5] = action[:, 3] * self.yaw_limit_rad

        if action_name in _GALIGN_STAGES and state is not None and _GALIGN_ON:  ''' + MARK + '''
            edge_error = _galign_edge_error(state)
            align_command = torch.clamp(_GALIGN_KP * edge_error, -1.0, 1.0) * _GALIGN_RATE
            if _GALIGN_MAX_RAD > 0.0:
                too_far = edge_error.abs() > _GALIGN_MAX_RAD
                align_command = torch.where(
                    too_far, torch.zeros_like(align_command), align_command
                )
            isaac_action[:, 5] = align_command * _GALIGN_SIGN
            if _GALIGN_GATE_RAD > 0.0 and action_name == "GRASP":
                misaligned = edge_error.abs() > _GALIGN_GATE_RAD
                keep_open = action[:, 4].abs()
                isaac_action[:, 6] = torch.where(
                    misaligned, keep_open, isaac_action[:, 6]
                )
            if _GALIGN_LOG:
                _GALIGN_STEPS[0] += 1
                if _GALIGN_STEPS[0] % max(1, _GALIGN_DEBUG_EVERY) == 1:
                    with open(_GALIGN_LOG, "a", encoding="utf-8") as handle:
                        handle.write(
                            "%d %s mean_abs_err=%.5f mean_cmd=%.5f mean_err=%.5f\\n"
                            % (
                                _GALIGN_STEPS[0],
                                action_name,
                                float(edge_error.abs().mean().item()),
                                float(align_command.abs().mean().item()),
                                float(edge_error.mean().item()),
                            )
                        )
'''

EDITS = [
    ("math", MATH_ANCHOR, MATH_BLOCK),
    ("helpers", HELPER_ANCHOR, HELPER_BLOCK),
    ("yaw", YAW_ANCHOR, YAW_BLOCK),
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--revert", action="store_true")
    args = parser.parse_args()

    if args.revert:
        if not BACKUP.exists():
            print("no backup at %s" % BACKUP)
            return 1
        shutil.copy2(BACKUP, TARGET)
        print("reverted %s <- %s (%d bytes)" % (TARGET, BACKUP, TARGET.stat().st_size))
        return 0

    if BACKUP.exists():
        print("backup already exists, refusing to re-apply: %s" % BACKUP)
        return 1

    text = TARGET.read_text(encoding="utf-8")
    if MARK in text:
        print("file already patched")
        return 1

    for name, anchor, block in EDITS:
        count = text.count(anchor)
        if count != 1:
            raise SystemExit("anchor %r found %d times, expected 1" % (name, count))
        text = text.replace(anchor, block, 1)

    shutil.copy2(TARGET, BACKUP)
    TARGET.write_text(text, encoding="utf-8")
    py_compile.compile(str(TARGET), doraise=True)
    print("patched %s (%d bytes), backup %s (%d bytes)"
          % (TARGET, TARGET.stat().st_size, BACKUP, BACKUP.stat().st_size))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
