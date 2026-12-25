# 第 05 轮复算与逐轮控制接口

请先看 [研究报告](docs/report.md)。这是对第 04 轮 MuJoCo 记录库的时序实验，结果只针对合成环境。发布包不含登录凭证、浏览器资料、机器人原始文件或服务端路径配置以外的机器信息。

## 最快核对

在解压根目录，使用 Python 3.10 以上和 NumPy。主运行使用 Python 3.10.20、NumPy 1.26.4，接口还在 Python 3.12.16、NumPy 2.3.5 下复核。两条命令不联网，不需要 GPU。

```sh
python -B src/check.py --hashes
python -B src/example.py
```

第一条核对文件摘要、所有主实验费用、同额购买、配对差、补充表、反事实及独立重放。第二条重现两条相同步数但结果不同的历史。

## 逐轮接入

导入 src/controller.py 的 Recheck。初始化时默认读取 results/controller.npz。调用顺序如下。

1. 每条新序列建立一个 Recheck 实例或调用 restart。每轮 start(left, right) 输入两件物体的两位记忆码。可用 code(切向平均力 / 法向平均力, −静压法向力) 将上一阶段的特征转成码。记忆位置按摩擦、柔顺从高位到低位。左右索引是 0 和 1。
2. 若返回 none，调用 choose()。否则根据 slide_L、slide_R、press_L、press_R 获取对应候选的一次指定补测，由 sense_bin('slide', 牵引力牛顿值) 或 sense_bin('press', 压入力牛顿值) 将正向力读数转成 0 到 7 档，再调用 choose(档位)。
3. choose 返回选择的索引和是否另购一次校准滑动。后者发生于选择已定、执行结果尚不可知时。额外读数不得改变本次已作出的选择。net 记录预计净收益；若已有免费证据则为 None。
4. 仅把选中对象的代价提供给 update(代价, 额外滑动档位)。未额外购买时第二项省略。可用 normalized_cost(滑移毫米, 峰值压入力牛顿) 按本实验的固定权重和训练尺度计算代价。输出是下一次选择前的可信概率 good。接口不会自动控制硬件。本轮模型只适用于实际读数定义、费用和校准相匹配的环境。

## 完整复算

```sh
python -B src/reproduce.py
```

这条命令在 runs 下创建带 UTC 时间的独立子目录，从 results/bank.csv 开始，按顺序执行 experiment、audit、extra、timing、mechanism、check。不会覆盖原结果。verification.csv 比较生成结果和随包结果的字节及数值差异。若 NumPy 版本、系统或线程数变化，可能出现浮点差异。不同机器上某些阈值附近的选择也可能被改变，脚本会将差异报告出来。

集群上仅在登录节点检查 resources 和提交任务。先在复算副本中创建 logs 目录，运行 sbatch reproduce.sbatch。脚本在 预先激活的 Python 环境中用 srun 启动整个工作流，使用 2 个 CPU、5 GB 内存，不申请 GPU。run.sbatch 供分步调试，main、audit 和 extra 依次运行，后两项有数据依赖。timing.sbatch 和 mechanism.sbatch 分别做时机对照和接口核对。原始作业编号依次为 81683、81687、81688、81697、81699，完整复跑 81702。一次早期核验缺少导入，补齐后才运行成功。

## 结果索引

- 事前约定在 docs/plan.md，补充决定在 docs/extra.md、timing.md 和 mechanism.md。
- results/bank.csv 是固定的 2,176 个仿真配置。src/active.py 提供上一阶段的噪声、初始编码、训练计数及抽样方法。模型拟合只读训练层，调频只读校准层。测试输入的独立失效替代读数由测试层另抽的同记忆类别样本生成。
- src/belief.py 估计条件似然、当前任务规则与未来费用；src/experiment.py 实现主实验。policy.csv 列出各可信概率与 36 种观察情境下的净抽查价值。前 4 个情境为只有初始码，其后为 4 + 8 × 初始码 + 按压读数档位。已有滑动读数时无需另购。
- summary.csv、scores.csv、differences.csv 分别为汇总、逐序列结果和配对重抽。total 是每轮选错额外代价加 task × 0.08 和 audits × 抽查费用。task、audits 为比例，audit_count 为整条抽查次数。delay_fail 对失效期没触发警报者按持续时长截断，delay_back 只在检测到失效的序列上计算，未恢复者按剩余时长截断。paths.csv 仅保存代表序列，timeline.csv 为主环境切换时刻。
- tuning.csv、simple_tune.csv 为独立校准。simple.csv、simple_summary.csv 为间隔与可信区间简化对照。sensitivity.csv 改变先验、折扣、付费及网格。free 这一行表示低价 0.02，非零。slow.npy、fast.npy、rapid.npy 是额外变化率模型的决策表。
- extra.csv、extra_summary.csv 为噪声与速度假设的修正。timing.csv、timing_summary.csv、audit_times.csv 为平移对照。history_tests.csv 为反事实分支；预设的单次检验为零，没有对应非空样例表。replay_check.csv 为接口审计。
