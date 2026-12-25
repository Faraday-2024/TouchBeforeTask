# 先接触，后给任务　｜　第 03 轮复算

先读 [研究笔记](docs/report.md)。[主比较约定](docs/plan.md)写于主作业之前，阈值反例和真实记录分析是探索性补充。仿真作业 81645、验证作业 81646、追加核验作业 81649 均在 H100 节点只用 CPU 完成。登录节点只管理文件和提交作业。

## 最快核对

解压后在本目录用安装了 NumPy 的 Python 执行以下命令，不依赖网络、MuJoCo 或训练数据。

```sh
python -B src/check_tables.py
```

输出包括三档占比、四种合并的得分、两位理想得分、4 位主比较以及 600 条跨试次结果和 114 条未见物体汇总的核对。SHA256SUMS 列出复算文件的哈希。完整复跑会覆盖相应结果，请在解压副本中运行。复跑后由于数值库、随机实现、浮点和换行差异，优先比较数值与程序断言。

## 完整复跑

仿真环境为 Python 3.10.20、NumPy 1.26.4、MuJoCo 3.3.2，无需渲染器。为减少差异，使用单线程 BLAS。以下是普通工作站执行顺序。

```sh
python -B src/probe.py results --n 20
python -B src/study.py results
python -B src/verify.py
python -B src/threshold.py
```

在本项目使用的 Slurm 集群，进入目录，检查 resources，确保 logs 目录存在，依次提交下列作业。第一项完成后再提交第二项和第三项。第三项也需要包中已有的真实记录结果表。提交脚本使用 预先激活的 Python 环境，按集群约定通过 srun 在分配的节点执行。其他计算环境请按实际安装位置调整路径和调度参数。

```sh
mkdir -p logs
sbatch run.sbatch main
sbatch run.sbatch check
sbatch audit.sbatch
```

真实记录在本地 Python 3.12.16、NumPy 2.3.5 下计算，使用前一轮缓存。下列两条命令的参数 cache 应指向包含 data 子目录的目录。如果缓存为空，读取器从[固定版本的公开仓库](https://github.com/gtatiya/Implicit-Knowledge-Transfer/tree/612cbf9dad6e67627e5596c6242993fdd9ef8fde)获取四个文件，先核对 SHA-256，再用限定类型的读取器解析。复算包不含原机器人数据。两项均为离线分析，详见 [追加约定](docs/extension.md)。

```sh
python -B src/real.py cache
python -B src/unseen.py cache
python -B src/check_tables.py
```

## 文件与指标

| 文件 | 内容 |
|---|---|
| results/physics.csv | 每行一个配置。test 为 1 表示测试，mu 和 k_N_m 仅用于生成和检查。末三列为三种独立操作代价。 |
| results/probe_history.npy | 同一行序的 800 × 300 × 4 试探历史，依次为横向力、竖直力、横向位移、竖直位移。写入器只读前两路。 |
| results/summary.csv、scores.csv | 各方案均值与逐任务、逐噪声得分。regret 包括选对和并列的配对。tie_pct 表示预测并列，wrong_pct 不含并列。continuous 不受位数限制。 |
| results/allocations.csv、contrasts.csv | 训练网格上选择位数的结果和测试的配对差值。差值单位为百分点。 |
| results/binary.csv | 真实结果完全已知时的一位最优值。mix 为对角线质量比例，slip_prior 为防滑任务概率。 |
| results/threshold.csv | 单比特理想分数和带噪分数。same_cut 是共同分界，two_cuts 的 quantile 是训练滑移量下分位，上分位为其补数。 |
| checks/physics_audit.csv、refinement.csv、robustness.csv | 主效应、步长减半与噪声敏感性。重新生成的更细网格历史不重复打包。 |
| results/real_summary.csv、real_splits.csv | 固定六件已知候选，用三次结果选码，另两次评分。 |
| results/unseen.csv、unseen_splits.csv | 一次摇晃，三折留出，默认 reg = 0.1。bits = 0 和 mode = float 表示未压缩参照。 |

在仿真中每个候选的具体任务后给，任务集合、训练分布和动作条件可以已知。传感器读数分位界限仅来自训练网格的 16 次噪声抽样，另用同网格 8 次噪声作位数选择。向量量化使用三次 k-means++ 初始化，最多 35 次迭代，保留训练平方误差最小者。分位联合量化与原始力片段量化均查训练结果均值。family_vq 代表共享组只记摩擦、独立组联合量化的组合规则，不代表额外训练的模型。

真实记录中，持握力和掉落声音分别按训练物体标准化。每次测试都排除写入时的同轮目标。组合留出的写入器仅见测试容器的一次摇晃，训练时见过两项下游任务。它与上一轮预测其他行为的编码器具有不同的训练权限。所有测试都禁止把目标操作的实测值作为陌生容器的输入，理想上界与固定候选复测另列。
