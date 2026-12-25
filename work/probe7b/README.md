# 07B 的复算与阅读顺序

本次自动接续在 Windows 本机执行，Python 3.12.16、NumPy 2.3.5，限制为单线程。运行时以 work/probe7b 为当前目录，使用同级的 probe6/src 和 probe7/src 只读依赖。不要直接覆盖历史结果。

## 独立重放

~~~powershell
$py=Join-Path (Get-Item (Split-Path (Get-Command pdfinfo.exe).Source)).Parent.Parent.Parent.Parent.FullName 'python\python.exe'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
& $py -B src/reproduce.py
~~~

上述命令在临时目录里从冻结样本库出发生成事先设计的主实验及收到 Gemini 反馈后单列的二元实验，重做统计与遮蔽检查，再同 results 内的计算结果逐字节比较。主实验后的探索性诊断依次执行 `& $py -B src/signal.py`、`& $py -B src/exposure.py` 和 `& $py -B src/sign_pairs.py`，输出 diagnostics 下的三张表，不计入主复算。程序不联网，不申请 GPU。

## 触觉仿真

- 事前设计见 docs/plan.md，源文件为 src/test_channels.py 与 src/evaluate.py。results/cal.csv 和 thresholds.csv 是各自独立的经验校准，scores_*.csv 是逐条记录，summary.csv 和 paired.csv 分别为汇总与配对差。
- stable、mix 分别为正常和已知混合。iid 为通道打乱，rev 为通道反转，s 表示滑动，p 表示按压。plus 与 minus 是反馈偏置，原本的分组检测器可能误判为反转。case 列用来评分，检测器不读取。时间为从零开始，first 为 3072 代表没报警。
- base 只保留原选择历史，coin 与 suspect 在同样时刻随机补测或补测最受怀疑的一路。bias 是不分组的同向偏差，surprise 是超额对数损失，group 是按预测方向分组的残差，sign 为同一批数据上的简单符号规则，only_new 只使用新增读数做符号对照。每条序列、每组策略下各检测器看到的原始可用数据一致。
- 主实验有意让补测只影响检测，控制器不能从补测获益。购买总数和付费成本都实计，不能据此声称闭环上线的经济效果。检查程序将未选物体的反馈遮蔽，删除事件标签与真实代价后重放，并与 07A 原检测器比较。

## Gemini 提议的附加对照

- 事前设计见 docs/rival_plan.md，src/rival.py 在不依赖触觉库的二元场景中枚举可识别性反例并比较策略。toy_mechanisms.csv 为枚举，toy_calibration.csv 为调参，toy_results.csv、toy_summary.csv、toy_pairs.csv 为测试。净收益越大越好，与触觉实验的损失量纲不同。
- two 与 three 分别是固定购买的两动作滑动窗口 UCB、允许放弃购买的三动作 UCB。conditional 为根据已测左侧被选时的条件成功率更改正反选偏好，正负标记各用加一平滑。阈值和窗口在验证序列按期望净收益选择。found 指在事件前 256 步内出现连续三次付费机会均反选，允许成为动作变化指标，不能等同模型正确识别了环境。
- 评分者有完整潜在收益，控制器只有自己选择的结果。原始实现以盲选结果前缀减去购买时段对应的盲选结果，正式实现改成只累计实际执行的盲选，独立复算确认所有附加实验表一致。
