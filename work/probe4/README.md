# 04　主动补测与记忆更新

先读 [研究报告](docs/report.md)。报告第三节和第四节对应 [主约定](docs/plan.md)，其余诊断及扩展见 [补测可靠性](docs/extra.md)、[历史数据重放](docs/replay.md)、[只见选中结果的在线实验](docs/stream.md)。都没有做公开预注册。

## 离线核验

解压后在本目录运行。只依赖 Python 3.10 以上的标准库，无需网络或 GPU。核对 SHA256SUMS、按批次汇总的损失、动作比例、第二步分支概率、机器人三折结果和在线序列。首次核验后如要重跑，请另建工作副本，保留原始包以便比较。重算可能改变浮点末位及换行，核对新生成结果表时把原始 SHA256SUMS 留在原副本。

```sh
python -B src/check_tables.py
```

## 仿真

远端使用 Python 3.10.20、NumPy 1.26.4、MuJoCo 3.3.2。只需 CPU。以下适用于普通工作站，工作目录为本包根目录。已附带 results/bank.csv，跳过第一行就不需要 MuJoCo。建议使用单线程 BLAS。

```sh
python -B src/collect.py
python -B src/active.py
python -B src/verify.py
python -B src/stream.py
```

在本次使用的集群上，先检查 resources，确保 logs 和 results 存在，在自己的复跑目录中按下列顺序提交，每一步成功后再提交下一步。脚本已指定 预先激活的 Python 环境。登录节点不执行计算。原运行对应作业 81659、81663、81665、81671，均在 H100 节点分配 2 CPU、4 GB 内存，未申请 GPU。

```sh
sbatch run.sbatch collect
sbatch run.sbatch main
sbatch run.sbatch verify
sbatch stream.sbatch
```

- src/probe.py 延用第 03 轮环境，src/collect.py 增加独立加载的两种补测动作。bank.csv 的 split 值 0、1、2 分别表示训练、校准和测试。物理参数仅用于仿真和核查。
- src/active.py 用训练集估计观察分布和任务代价。固定参数以后，execute 仅看到两个初始码和读取所购传感器的函数。训练计数为零的组合在读出时退回初始记忆均值。比较任务目标、成本与预算时重新规划。动作等值优先停止，其余按左滑、左压、右滑、右压的顺序打破并列。真值仅在评价阶段计算后悔值。
- summary.csv 是总表，by_rep.csv 是同批配对结果，contrasts.csv 是主比较。fmt 表示两位中分给摩擦的位数，w 表示防滑权重。one、pre、two 依次表示自选一步、提前定好最多两步、根据读数决定最多两步。slide_only 和 press_only 仍可停止。matched 固定原本要测的对象和时机。swap 换类型，swap_side 换对象。shuffle 跨比较打乱购买动作。validation_table 是校准集直接拟合的动作表。
- states.csv 按记忆组合列出单步预测和测试回算的毛收益。branches.csv 为自适应两步的第一读数与后续动作，read_bin 从 0 起。paths.csv 是首批不同路径例子。switch.csv 控制任务和物体只改记忆分配。动作记录中的 L、R 是左右。
- src/verify.py 对未读信息作替换，逐项核查单步收益公式、简单启发式、任务权重和故障校准。heuristics.csv、weights.csv、reliability.csv 对应上述诊断。reliability 的 size 为 0 表示未校准，−1 表示不测，−2 是已知故障的参照。故障在记忆分层内随机置换滑动读数，模拟关联丢失。
- src/stream.py 每 64 次更新一次。估计修正系数使用最近四批记录，分子额外加 2 倍旧系数，分母加 2，以限制稀疏观察的剧烈波动。没有新数据时保持原值。stream_blocks.csv 逐批记录，stream.csv 为汇总。phase 为 0、1、2，分别对应前、中、后三分之一。shift 中只有中段失效，stable 全程正常。slide 是为眼前决定使用滑动的比例，audit 是决策后实际付费抽查的比例。informed 参照知道故障状态。

## 真实机器人离线重放

本地使用 Python 3.12.16、NumPy 2.3.5，沿用前两轮公开数据缓存。cache 传入包含 data 目录的路径。为空时从 [Tatiya 等仓库的固定版本](https://github.com/gtatiya/Implicit-Knowledge-Transfer/tree/612cbf9dad6e67627e5596c6242993fdd9ef8fde)获取四个文件，先核对摘要，再以限定类型的读取器解析。不打包原始机器人数据。可将 BLAS 线程数设为 1 以匹配本次计算。

```sh
python -B src/replay.py cache
python -B src/paired.py cache
```

robot_folds.csv 和 robot_summary.csv 按折及任务报告。bins 是补测聚类中心数量，offset 是补测试次相对写入试次的位置，循环取模 5。none、pick、push、repeat、active、active_no_repeat 分别为不测、仅拿起、仅推动、仅重摇、三种都可用、只允许拿起或推动。robot_paired.csv 冻结评分为 j+3 和 j+4 两次，fit 与 observed 分别为训练和购买的试次偏移，检查只更换补测记录的影响。
