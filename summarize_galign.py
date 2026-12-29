"""Collect every grasp-alignment eval JSON into one Markdown table."""

import glob
import json
import os

ARMS = [
    ("gab2_ctrl_ep128.json", "基线（对齐关）", 128),
    ("gab2_reach_ep128.json", "对齐仅 REACH", 128),
    ("gab2_rg_ep128.json", "对齐 REACH+GRASP", 128),
    ("gab3_band015_ep128.json", "对齐 ±0.15 rad 带", 128),
    ("gab3_band026_ep128.json", "对齐 ±0.26 rad 带", 128),
    ("galign_ctrl_ep32.json", "基线·无夹爪力控", 128),
    ("galign_reach_ep32.json", "对齐 REACH·无夹爪力控", 128),
    ("galign_rg_ep32.json", "对齐 REACH+GRASP·无夹爪力控", 128),
    ("gab500_ctrl_ep500.json", "基线（对齐关）", 500),
    ("gab500_band015_ep500.json", "对齐 ±0.15 rad 带", 500),
    ("gab500_s65136_band015_ep500.json", "对齐 ±0.15 rad 带 s65136", 500),
    ("gab500_s66760_band015_ep500.json", "对齐 ±0.15 rad 带 s66760", 500),
]

HEADER = (
    "| 组别 | 局数 | 成功 | 成功率 | GRASP 步 | LIFT 掉块 | LIFT 超时 "
    "| TRANSPORT 超时 | TRANSPORT 步 |\n"
    "| --- | --- | --- | --- | --- | --- | --- | --- | --- |\n"
)


def load(name):
    path = os.path.join("output", name)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def main():
    print("# 抓取边缘对齐 A/B 汇总\n")
    print(HEADER, end="")
    for name, label, _ in ARMS:
        data = load(name)
        if data is None:
            print("| %s | - | - | 未跑 | - | - | - | - | - |" % label)
            continue
        stages = data.get("stages", {})
        grasp = stages.get("GRASP", {})
        lift = stages.get("LIFT", {})
        transport = stages.get("TRANSPORT", {})
        print(
            "| %s | %d | %d | %.2f%% | %.1f | %d | %d | %d | %.1f |"
            % (
                label,
                data.get("episodes", 0),
                data.get("full_successes", 0),
                data.get("overall_success_rate_pct", 0.0),
                grasp.get("avg_pass_steps", 0.0),
                lift.get("failed", 0),
                lift.get("timed_out", 0),
                transport.get("timed_out", 0),
                transport.get("avg_pass_steps", 0.0),
            )
        )
    print("\n缺失的 JSON：")
    for name, label, _ in ARMS:
        if load(name) is None:
            print("- %s (%s)" % (name, label))


if __name__ == "__main__":
    main()
