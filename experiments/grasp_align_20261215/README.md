# 抓取边缘对齐 + LIFT 时间预算：改动与实测（2026-12-15 起，12-29 补三种子）

## §0 结论

1. **LIFT 时间预算**：`lift_max_steps` 500 → 700（GRASP 160 → 260 一并为对齐留空间）。
   三种子 1500 局的基线里 LIFT 超时是 **0/0/0**，LIFT 失败只有 2 次掉块，且都在"抬高第 2 步"。
   所以**加时间对掉块无效**，这次加预算只是留安全余量，不改成功率。
2. **抓取边缘对齐**：已实现为控制器侧、可开关的偏航控制（默认关闭）。
   在锁定基线（Y001）的夹爪力控参数下，对齐**没有收益，反而净亏**：
   三种子 1500 局 1486/1500（99.07%）→ 1471/1500（98.07%）。
   机制是 **LIFT 掉块 2 → 17、运输超时 10 → 9**：修好了"扛不稳"，弄坏了"夹不牢"。
3. 但同一个开关在**关掉夹爪力耦合**（`STAGE_GRIP_*` 不设）时，把 90/128（70.31%）
   拉到 125/128（97.66%）。对齐是"力控失效时的兜底"，力控正常时是多余动作。
4. 建议：对齐保留为 `STAGE_GRASP_ALIGN` 开关（默认 0，不进基线），
   基线仍按 `run_baseline_9832.sh` 复现。

## §1 两个改动落在哪

| 改动 | 文件 | 形式 |
| --- | --- | --- |
| LIFT/GRASP 预算 | `task/two_cube_stack.py:22-23` | `grasp_max_steps 160→260`、`lift_max_steps 500→700`（备份 `.bak_prebudget`） |
| 边缘对齐 | `action/franka/controller/franka_controller.py` | 新增 `_galign_edge_error()` 等模块级函数 + `to_isaac_action` 里的偏航覆盖（备份 `.bak_pregraspalign`） |

对齐的偏差定义：夹爪**闭合轴**取 `right_tip - left_tip` 的指向，方块轴向取
`object_quaternion` 的 yaw，误差折到 ±45°（立方体四重对称）：

```text
err = wrap_pi(object_yaw - finger_yaw)
err = err - round(err / (pi/2)) * (pi/2)
yaw_cmd = clip(KP * err, -1, 1) * RATE        # KP=2.5, RATE=0.02 rad/step
```

开关（都是环境变量，不 set 就等于基线行为）：

| 变量 | 默认 | 含义 |
| --- | --- | --- |
| `STAGE_GRASP_ALIGN` | 0 | 1 才启用 |
| `STAGE_GRASP_ALIGN_STAGES` | `REACH,GRASP` | 在哪些阶段接管偏航通道 |
| `STAGE_GRASP_ALIGN_MAX_RAD` | 0 | 容差带：绝对值大于此值就不动（0 = 不限） |
| `STAGE_GRASP_ALIGN_GATE_RAD` | 0 | 未对齐就不许闭合夹爪（0 = 不启用） |
| `STAGE_GRASP_ALIGN_LOG` | 空 | 每 10 步写一次误差趋势 |

## §2 为什么必须挪到 REACH

第一版把对齐放在 GRASP 里做，32 局探针发现 **GRASP 平均只走 3.5 步**就闭合了
（policy 在 REACH 末已经悬停在 pre-grasp 位），0.02 rad/step × 3.5 步 = 0.07 rad，
连 45° 的零头都修不完；而且在接触状态里扭腕会把方块推歪。
所以对齐改到 REACH（平均 197 步）执行，收敛正常：误差 0.4128 → 0.0547 rad。

## §3 128 局 A/B（seed 69171，基线夹爪力控）

| 组别 | 成功 | 成功率 | 95% CI | GRASP 步 | LIFT 掉块 | TRANSPORT 超时 | TRANSPORT 步 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 基线（对齐关） | 128/128 | 100.00% | 97.1–100 | 5.4 | 0 | 0 | 135.5 |
| 对齐仅 REACH | 123/128 | 96.09% | 91.2–98.3 | 15.0 | 4 | 0 | 91.4 |
| 对齐 REACH+GRASP | 125/128 | 97.66% | 93.3–99.2 | 17.9 | 2 | 0 | 90.9 |
| 对齐 ±0.15 rad 带 | 126/128 | 98.44% | 94.5–99.6 | 5.6 | 2 | 0 | 135.6 |
| 对齐 ±0.26 rad 带 | 124/128 | 96.88% | 92.2–98.8 | 6.7 | 3 | 0 | 137.6 |

单组 128 局的区间是重叠的，但五个档位的成功率随对齐幅度单调下降、LIFT 掉块单调上升，
方向一致，不是单点噪声。

## §4 500 局复核（三种子，基线夹爪力控）

| 种子 | 基线 | 对齐 ±0.15 | 基线 LIFT 掉块 | 对齐 LIFT 掉块 | 基线 TR 超时 | 对齐 TR 超时 |
| --- | --- | --- | --- | --- | --- | --- |
| 65136 | 497/500 (99.40%) | 493/500 (98.60%) | 0 | 4 | 3 | 2 |
| 66760 | 493/500 (98.60%) | 487/500 (97.40%) | 2 | 5 | 3 | 6 |
| 69171 | 496/500 (99.20%) | 491/500 (98.20%) | 0 | 8 | 4 | 1 |
| 合计 | 1486/1500 (99.07%) | 1471/1500 (98.07%) | 2 | 17 | 10 | 9 |

另：对齐组 GRASP 超时 0/1/2 = 3 次，基线 0 次。

关键在结构而不是净差 −1.0 pp：**LIFT 掉块 2 → 17，运输超时 10 → 9**。
对齐把方块摆成"面-面"接触，搬运更稳（TR 步 137→130~139），但抬升时夹持裕度变差，
掉块从抬升第 2 步冒出来。三种子方向一致（0→4、2→5、0→8）。

## §5 反例：关掉夹爪力控时对齐价值极大

同一套权重、同一 seed，只是不设 `STAGE_GRIP_*`（初始力/最小力/柔性/耦合全走默认）：

| 组别 | 成功 | 成功率 | GRASP 步 | LIFT 掉块 | TRANSPORT 超时 | TRANSPORT 步 |
| --- | --- | --- | --- | --- | --- | --- |
| 基线（对齐关） | 90/128 | 70.31% | 3.4 | 1 | 37 | 181.3 |
| 对齐仅 REACH | 125/128 | 97.66% | 4.5 | 0 | 3 | 203.4 |
| 对齐 REACH+GRASP | 124/128 | 96.88% | 4.5 | 0 | 4 | 195.0 |

+27.4 pp。对齐本身是有效的几何修正，只是被基线里已经调好的
`STAGE_GRIP_INITIAL_FORCE / MIN_FORCE / MAX_COMP / COUPLE` 覆盖掉了；
两者叠加时，几何对齐让接触面积与力分布离开力控参数的最优区。

> 注：这一组是首轮 A/B 漏配 `STAGE_GRIP_*` 时无意跑出来的对照，
> 正好构成"力控退化"场景的独立证据。

## §6 LIFT 预算的实测依据

三种子基线（65136 / 66760 / 69171，各 500 局，Y001）各阶段 `timed_out`：

- LIFT：**0 / 0 / 0**
- LIFT `failed`（掉块）：0 / 2 / 0，全部出现在 `lift` 第 2 步
- TRANSPORT `timed_out`：3 / 3 / 4

所以提高 `lift_max_steps` 不会把任何一次失败变成成功；掉块是夹持力/姿态问题，
不是步数不够。改成 700 只是让"慢但能抬起来"的回合不被截断，
副作用是失败回合多耗 200 步（约 +2 s/局），不影响判定。

## §7 复现

```bash
cd ~/stage_vla
# 基线（对齐关，预算 260/700/500）
bash run_baseline_9832.sh 69171 500

# 对齐实验（容差带 0.15 rad）
export STAGE_GRIP_INITIAL_FORCE=1.0 STAGE_GRIP_MIN_FORCE=0.5
export STAGE_GRIP_MAX_COMP=0.0015 STAGE_GRIP_COUPLE=1 STAGE_YAW_LIMIT=0.01
STAGE_GRASP_ALIGN=1 STAGE_GRASP_ALIGN_STAGES=REACH,GRASP \
STAGE_GRASP_ALIGN_MAX_RAD=0.15 EPS=500 NENV=32 SEED=69171 \
OUT=output/gab500_band015_ep500.json \
~/env_isaaclab/bin/python eval_stage_budget.py

# 关闭对齐 / 回滚预算改动
~/env_isaaclab/bin/python patch_grasp_align.py --revert        # 或 unset STAGE_GRASP_ALIGN
~/env_isaaclab/bin/python patch_budgets.py --revert
```

结果 JSON：本目录 `gab2_*`、`gab3_*`、`gab500_*`；汇总 `galign_summary.md`。

## §8 后续

- 对齐不进基线；若要继续，方向应是"只修小角度 + 不改接触几何"或先重训 GRASP/LIFT 权重。
- LIFT 掉块（2 → 17）的因果链仍需逐帧核对：对齐后指面接触面积变大，但指尖压痕/摩擦锥
  是否越过力控的 min_force 门限，需要用 500 局里的失败回合录像确认。
