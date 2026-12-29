"""Run eval_policy_500 with per-stage step budgets overridden from the env.

GRASP_BUDGET (default 260), LIFT_BUDGET (700), TRANSPORT_BUDGET (500).
Everything else comes from the same flags eval_policy_500 already takes, so the
locked Y001 baseline stays untouched in the source tree.
"""

import dataclasses
import os
import sys

sys.path.insert(0, "/home/xtu/stage_vla")

import task.two_cube_stack as tcs  # noqa: E402

_Base = tcs.TwoCubeStackConfig
_GRASP = int(os.environ.get("GRASP_BUDGET", "260"))
_LIFT = int(os.environ.get("LIFT_BUDGET", "700"))
_TRANSPORT = int(os.environ.get("TRANSPORT_BUDGET", "500"))


def _patched_config(*args, **kwargs):
    cfg = _Base(*args, **kwargs)
    return dataclasses.replace(
        cfg,
        grasp_max_steps=_GRASP,
        lift_max_steps=_LIFT,
        transport_max_steps=_TRANSPORT,
    )


tcs.TwoCubeStackConfig = _patched_config

import eval_policy_500 as ev  # noqa: E402

sys.argv = [
    "eval_policy_500.py",
    "--episodes",
    os.environ.get("EPS", "128"),
    "--num-envs",
    os.environ.get("NENV", "32"),
    "--headless",
    "--seed",
    os.environ.get("SEED", "69171"),
    "--pd-radius",
    "0",
    "--output-json",
    os.environ.get("OUT", "output/eval_stage_budget.json"),
]

print(
    "[PROBE] grasp=%d lift=%d transport=%d align=%s"
    % (_GRASP, _LIFT, _TRANSPORT, os.environ.get("STAGE_GRASP_ALIGN", "0")),
    flush=True,
)
ev.main()
