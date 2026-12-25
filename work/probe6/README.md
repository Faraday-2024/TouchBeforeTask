# 第 06 轮　记忆失效、付费复查与恢复信任

先看 [研究报告](docs/report.md)。此包只需要 Python 3.10 以上和 NumPy，不需要浏览器、网络、GPU 或 MuJoCo 运行时。物理库来自第 04 轮，同一份库用于第 05 与 06 轮。只对模拟序列复算，未收集实机数据。

## 复核

在解压后的 06_attribution 根目录执行以下命令。第一条检查文件校验值、阶段间配对、所有损失分解、改判计数和证据缺失时的观测分布。第二条只展示单个控制器接口。第三条在独立临时目录从物理库出发重做全部实验，并逐文件与封存结果比较。推荐在主运行环境 Python 3.10.20、NumPy 1.26.4、Linux x86_64 下逐字节复算。不同平台的浮点舍入和文本格式可能造成字节差异。

~~~sh
python -B src/check.py --hashes
python -B src/suspicion.py
python -B src/reproduce.py
~~~

计算节点用单线程 BLAS。需要集群复算时可按环境调整 run.sbatch 中的节点和 Python 路径。根目录已有 logs/，运行 `sbatch run.sbatch reproduce`。复算脚本只在临时目录写入结果。各单阶段脚本直接执行时会写到当前目录下的 results/。src/active.py 来自前一轮，在这一轮仅作为物理库和感知模拟的公共函数库导入，不应直接运行其旧主程序。

## 控制器

src/example.py 给出一条消息交互的例子。src/online.py 的 AgentBatch 只有四步数据流。实际执行时每列读数先用训练数据的边界离散化。

1. request 接收两个 0 到 3 的初始记忆码。0 代表这一步不买任务测量，1 至 4 分别代表左滑、左按、右滑、右按。
2. select 只收请求的那一个读数。读数 0 到 7，未测用 8。提交物体选择以后才允许复查。
3. review 不接收结果。−1 表示不查，0 表示在已选物体滑动，1 表示按压。
4. observe 只接收实际复查动作、可见的额外读数、被选物体的结果反馈。信念按似然和切换概率更新。没有物体真值、故障标签、未选结果或时钟输入。

最终规则使用 src/suspicion.py 中的 SuspicionAgent(m)。src/example.py 的 step 可以直接接受这个控制器。原始信息增益规则为 AgentBatch(Exact(m))。AgentBatch(Rare(m)) 可启用低先验的复合故障。src/gate.py 在多个策略之间比较复查申请，规则见 docs/gate.md。操作请求中的 0 与复查请求中的 0 含义不同。

## 数据索引

| 批次 | 设计与执行 | 主要文件 |
|---|---|---|
| 事前约定的主实验 | docs/plan.md、src/belief.py、src/experiment.py、src/analyze.py | calibration.csv、locked.csv、episodes.csv、diagnosis.csv、summary.csv、states.csv、pairs.csv |
| 可见历史重放 | src/replay.py、src/exact.py | trace.npy、schedules.npy、timeline.npy、replay.csv |
| 恢复阶段和复合故障 | docs/challenge.md、src/extra.py | challenge*.csv、phase_summary.csv |
| 恢复干预、付费时机与模型失配 | docs/ablation.md、src/intervene.py | intervention*.csv |
| 事件对齐与改判 | src/curves.py、src/strict.py | windows.csv、curves.csv、strict.csv、strict_curve.csv |
| 由干预结果提出的在线怀疑规则 | docs/gate.md、src/gate.py | gate_cal.csv、gate.csv、gate_summary.csv、gate_pairs.csv |
| 单独实例化控制器逐轮重放 | src/suspicion.py、src/verify_gate.py | policy_curve.csv、policy_events.csv |

所有数据位于 results/。主实验中 value、info 分别为近似未来成本、信息增益。后续检验中的 four 和最终 gate 表中的 info 均以原始权重 2 直接积分，challenge 表中的 four 则经过另一次校准，权重为 1。名称局限于所在批次。trust 始终相信两路传感器，passive 继续按日常探测和结果更新信念，但不进行额外复查。总损失越低越好。配对结果 saving 是对照减研究方法，正值代表研究方法节约成本。low、high 是按整条序列有放回配对重抽样 20,000 次的分位数。没有对多重检验调整。

trace.npy 为时间 × 序列 × 13 列，依次为左右码、任务测量动作、可见读数、所选物体、额外复查动作、额外读数、带噪结果、四项决策前概率和预算比较前的预估收益。timeline.npy 是主混合环境的隐藏事件，编码 0 正常、1 滑动故障、2 按压故障、4 反馈噪声。schedules.npy 为六种环境 × 原付费和同额定期 × 时间 × 序列。trace.npy 只含原主方法在混合环境的记录，不存未选物体的结果。

主代码复算使用 run.sbatch 的 reproduce 分支，依次运行产生 30 份结果的全部阶段。另行运行 python -B src/verify_gate.py 可独立检查最终四条策略的逐轮费用、付费次数和改判计数，会在当前目录的 results/ 内重写两张 policy 表。窗口文件的 delay_capped 为 151 时，表示 150 步内未达严格要求。正式干预和最后追加试验的种子独立。追加试验初版有三项压力条件复用了前批次的部分伪随机流，查阅分数前已切换到由本批种子派生的随机流并完整重跑。只保留修正后的分数。
