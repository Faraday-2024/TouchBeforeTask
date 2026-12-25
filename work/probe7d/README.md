# 07D 复算说明

从解压目录的 work/probe7d 运行。已在 Windows 本机、Python 3.12.16 和 NumPy 2.3.5 核验。无 GPU 和网络依赖。程序将常用数值库的线程数设为一。物理记录为 04 轮的 results/bank.csv 副本，SHA-256 为 a0ecf4a7efa37eb4da656fe2b11e540c3f55ac3a0a531a2c35401ae0d8402401。保留压缩包内 work/probe6、probe7、probe7b、probe7c 相邻目录结构。所有引用旧目录的脚本仅读取代码，运行时使用本轮目录的 bank.csv。

## 不覆盖已有输出的复算

在有上述 NumPy 依赖的 Python 环境中，当前目录为 work/probe7d。若使用系统 Python，第一行可换成该解释器路径。第二条复算依赖主实验封存的 thresholds.csv，第一条会独立重建并校验该表。

~~~powershell
$py=Join-Path (Get-Item (Split-Path (Get-Command pdfinfo.exe).Source)).Parent.Parent.Parent.Parent.FullName 'python\python.exe'
& $py -B src/repeat.py
& $py -B src/stop.py --verify
~~~

repeat 在临时目录中只放一份物理记录，串行重跑校准、主实验、配对统计、追加反证、强度交点和独立审计，并对照 results 里的 12 张计算表逐字节校验。stop 仅在内存重算 extra 下两张独立追加表并核对文件内容。数值库和平台差异可能改变浮点字符串。封存使用的原始运行日志均在 logs。若要从空目录重新生成，可把 bank.csv 放进新目录的 results，使用脚本绝对路径依次执行 trial.py、stats7d.py、placebo.py、strength.py、audit7d.py、stop.py，最后一步不加 --verify。直接运行这些生成脚本会写当前目录的结果文件，建议保留原始证据。

## 文件

- docs/plan.md 为主设计，docs/challenge.md 是读到 Gemini 方法建议后追加、在查阅主测试结果之前拟定的反证。docs/strength.md 和 docs/stop.md 均在观察结果后写定。
- src/control.py 决定任务测量、选垫片、原复查与是否增购，实际读数进入 observe。src/trial.py 只把允许的信息交给控制器，最后计算损失。src/stats7d.py 校验和汇总。src/placebo.py 做外部环境相同、内部反馈独立的对照。src/strength.py 不估计后验，单独检查已知通道时用满反转映射的代价。src/stop.py 只在第一笔增购时屏蔽一次信息，账单不变。src/audit7d.py 用两种应对的完整代价矩阵重新积分，复核简写的价值公式，并执行可见性和时序检查。
- results/stakes.csv 的两列应对代价为未减去最优垫片代价的平均训练成本，差值不受共同底数影响。calibration.csv 每条为决策前的最大反转后验。thresholds.csv 的 cut 为分组门槛，gate 为共同门槛。
- series.csv、summary.csv、paired.csv 依次为主实验序列、汇总和配对差。check_ 前缀三张表为追加反证。full 和 weak 是将滑动和按压对应情形先在同一个 rep 内等权平均，null 则在四种已知环境中等权平均。相同 rep 的场景共享外部随机序列。配对表 saving 为 ref 减 policy 的每步总损失，正值有利于 policy。hit_increase 除外，正值指及时且正确的比例提高。交互值为允许新解释后的增购节省减不能用新解释时的增购节省。
- 计数从 0 开始。onset 为 −1 表示不指定单一事件，first 为 3072 表示从未进入反转应对。hit 是首次响应恰在事件头 384 步且通道正确。wrong 含修复后仍沿用旧应对的情况，不能直接当作提前误报。post_steps 是修复后 384 步内的错误应对步数。wrong_steps 为整条错误应对步数。mix 和 stable 的 event_loss、post_loss 没有定义，程序填 0，不参与分段分析。task、review、buy 分别是常规任务测量、原复查和增购次数。post_contacts 等于后两者之和。ex_buy_fee 在保持实际决策不变的情况下只扣除增购账单。forced 专指强制换选的次数。
- old 为 06，naive 是旧模型高置信失效就反向使用，task 是新模型只看任务接触，reuse 保留原复查不增购，sparse 每 48 步至多一次，once 每次连续怀疑至多一次，value 为估计减损后再购。read_only 用六状态决定是否增购但禁止反向应对，blind 付费后明确缺测，sham 返回无关读数，opposite 在原本想要增购时改为下一时刻强制换选。
- s 为滑动，p 为按压。stable 全正常，mix 是已知失效和噪声分段出现，iid 是单路无关读数，rev 是完整反转，half 是独立供体占一半，plus 与 minus 只给观察到的反馈加减 0.6。
- strength_series.csv、strength.csv 和 crossover.csv 给出静态强度外推明细、汇总和交点。train 为包含共同底数的训练期望，test 为已减去最优候选代价的测试损失，两者不可直接比较。excess 是相对停用目标通道多付出的代价。extra/first.csv 与 extra/stop.csv 给出仅第一次付钱未收到信息的干预明细和汇总。same 是固定同类同通道且可增购时的再购意愿，count 为接下来 48 个实际步骤的增购次数。fewer 为屏蔽减真实，net 为全序列平均总损失的屏蔽减真实。
