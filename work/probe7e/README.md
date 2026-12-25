# 07E 复算说明

在 Windows 本机单线程执行，Python 3.12.16、NumPy 2.3.5。解压后保留 07e/work 下的相邻目录结构，工作目录为 work/probe7e。无需联网、GPU、浏览器或仿真引擎。保留先前的物理样本及冻结门槛，所有本轮结果写在新目录。

## 从头复核

在指定工作目录运行。第一行用于本机定位带 NumPy 的解释器，其他机器可换成对应的 Python 解释器路径。

~~~powershell
$py=Join-Path (Get-Item (Split-Path (Get-Command pdfinfo.exe).Source)).Parent.Parent.Parent.Parent.FullName 'python\python.exe'
& $py -B src/repeat.py
& $py -B src/support.py --verify
& $py -B src/constants.py --verify
~~~

程序只把 results/bank.csv 和 results/frozen.csv 两份输入拷贝进新临时目录，按顺序重跑主实验、统计、时间外推、固定物体反证、审计和事后决策表枚举。结束时对照 results 中的 19 张计算表做逐字节比较。另两条命令重跑后续诊断，与 diagnostics 的 3 张表逐字节核对。浮点输出在不同平台或库版本下可能有细微不同。若需另存结果，在空目录建立 results，放入这两份输入，依次用脚本绝对路径执行 experiment7e.py、scoring7e.py、time7e.py、freeze7e.py、audit7e.py、equivalence.py、support.py 和 constants.py，后两项首次生成时不加 --verify。直接运行这些生成脚本会写入当前目录的 results。

## 输入与程序

- bank.csv 为原第 04 轮 MuJoCo 物理记录，训练 576、验证 576、测试 1024 件。使用旧脚本校验 SHA-256。frozen.csv 为 07D 的验证门槛表副本，只取 gate 列。没有根据本轮测试调门槛。
- docs/plan.md 为主计划，docs/contrast.md 为采纳 Gemini 部分建议后的追加计划，均在查看主评分前写下。src/weighted.py 实现估计和决策，experiment7e.py 负责插入事件、逐步揭示读数和评分，scoring7e.py 负责配对比较，time7e.py 运行短事件和反转逐渐衰减的外推，freeze7e.py 冻结不同强度下的经历，audit7e.py 检查输入隔离与算法一致性。
- 只读依赖位于相邻 probe6/src、probe7/src、probe7b/src、probe7c/src 与 probe7d/src。复算包包含实际需要的源文件。所有额外信息只供评分使用。
- 主测试、时间外推、冻结学习、固定应用依次用 781403、783219、784511、785807 作为种子。外部随机性在各方法及各强度间成对共享。按序号成组重抽 20,000 次，主实验和时间外推种子 782519，固定检验种子 785908。统计区间未校正多重比较，表格中只有平均数和零星事件时不可当作无风险证明。

## 文件与字段

- series.csv 逐序列损失和动作，summary.csv 汇总，compare.csv 的 mean、lo、hi 为 ref 减 policy 的均值和 95% 配对区间，正数表示 policy 少付钱。lost 只含选中物体相对更优候选的代价，fee 是任务接触和各次复查的费用，loss 为两者之和。task、review、buy 是每条序列的任务接触、原有复查和额外增购次数。onset 和 first 从零计，无单一事件记为 −1，未进入反向应对记为 3072。stable、mix 没有单一事件，event_loss 与 after_loss 置零，不能解释为完全没损失。
- trigger 表示至少一次进入指定反向应对，use 还要求实际在任务阶段购买该路读数。false_use 包含恢复后仍反向使用的情况。response 是事件期内进入正确通道应对的步数，act_target 是期间对该通道反向购买的次数。reversal_after 和 use_after 分别计事件结束后 384 步持续处在反向应对和真正按反向模型购买的次数。changes 表示与 value 任务购买或物体选择不同的步数，different 只看选中的物体。汇总后缀 _count 是各条件、各序列的总个数，同一序号下的条件相互相关。
- forecasts.csv、fit.csv、fitdiff.csv 是对 value 的同一套可见历史并行估计，未通过后验筛掉困难序列。estimate 是事件后半段在线估计的均值，mse 先对每一步的平方误差取均值，rmse 再开方。fitdiff 为其他估计器的均方误差减去 grid。time_ 开头的六个文件使用独立批次，字段与主实验相同。
- r35_s 表示滑动在变化阶段有 35% 的读数来自当前物体并反转，其余来自同码独立供体。p 表示按压，r0 和 r100 是两端。primary 等权合并 35%、65%、85% 和两路，weak 为 50%，full 为 100%，known 合并正常、已知混合和两种独立失效，bias 为反馈单独加减 0.6。brief、fade 分别指 128 步短时反转和从完全反转逐渐减弱至趋近无关、最后突然恢复。
- old、naive、reuse、value、sparse 是旧四解释、怀疑失效后直接反用、允许反用但不增购、按价值增购后全反用、稀疏增购后全反用。flat 固定反向权重 0.70，ridge 用简单带收缩回归，grid 用五档混合似然的后验均值，early 放宽 grid 的启用条件。ends 是六状态模型在两端之间的条件概率，仅用于估计和固定物体对照。
- frozen_series.csv、frozen_summary.csv、frozen_compare.csv 是固定新物体的离线诊断，ranking.csv 统计对强弱的排序及估计改变但任务购买动作不变的配对。对同一通道、同一序号，在 35% 和 85% 下使用相同的应用物体。paid 和 target 在明细中为次数，汇总中为每步比例。signs 的系数 −0.01 是转回正常方向的编码，original 列另行标明，不能把编码解释成负的强度概率。swap 用同序号另一种强度下的估计，random_match 是原配与交换各半的期望。对照的 mean 为对手损失减去 grid，正值表示 grid 更省。pair_rule 预先知道测试只取两档，informed 直接知道该条的真实强度，均为有特权的参考。

## 事后诊断

- docs/equivalence.md 在读完主结果后制定，检查固定 70% 与全幅反用是否对应同一决策表。src/equivalence.py 会生成 results/tables.csv、ranges.csv、opportunities.csv。channel 0 代表滑动，1 代表按压。all 包含训练时概率为零的合法分箱，support 只比较训练分布有正概率的分箱。各自从 1 开始给不重复的任务决策表编号。group 相同表示任务购买和所有对应分箱下的选物结果完全一致。target_pairs 是 16 种初始记忆组合中会购买目标通道的组合数，并非实际购买概率。
- docs/support.md 和 src/support.py 进一步用原轨迹当时已买的读数重审。diagnostics/support.csv 的 active 为真变化期内原控制器按正确通道进入反向应对的步数。all、positive、actual 分别看当前物体在所有分箱、训练正概率分箱、实际看到的分箱下是否允许发生不同任务动作。new_action 只数购买决定的不同。off_support 仅在两种策略打算购买同一种任务读数时统计实际买到训练零概率读数的数量。
- docs/constants.md 为发现 70% 对照与全反用相同后追加的修正。src/constants.py 另生成 diagnostics/constant_series.csv 和 constant_summary.csv。种子 789301，每个条件 64 条，重抽种子 789511。s60_p40 指滑动应对时固定 60%，按压应对时固定 40%。mean 为该固定规则平均每步总损失减去 grid 的损失，正值表示使用五档估计更省。value 和 s100_p100 必须逐步相同。三项事后诊断的结果不混入原主检验。
