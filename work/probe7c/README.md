# 07C　复算与审计

当前目录为 work/probe7c，使用相邻的 probe6/src、probe7/src、probe7b/src 作为只读依赖。输入 results/bank.csv 为与前几轮一致的第 04 轮 MuJoCo 记录。Python 3.12.16、NumPy 2.3.5，Windows 本机 CPU 单线程，无网络、无 GPU 依赖。单独复制该目录时也要保留上述相邻路径。

## 一次复核

从该目录运行下列 PowerShell 命令。第一行是本机已验证的解释器定位方式。

~~~powershell
$py=Join-Path (Get-Item (Split-Path (Get-Command pdfinfo.exe).Source)).Parent.Parent.Parent.Parent.FullName 'python\python.exe'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
& $py -B src/repeat.py
~~~

repeat 在临时目录里从物理库重新生成主结果、三项离线置换和时间因果核验输出，再与 results 下所有计算表逐字节比较。跨平台数值细节可能改变浮点文本。复算不重写封存结果。另用 `& $py -B src/economics.py` 重新生成事后核算，会写入 diagnostics 目录。

## 文件说明

- docs/plan.md 是主设计，docs/challenge.md 是阅读 Gemini 回答后的独立反证，docs/economics.md 是查看结果后的收益核算。都未公开预注册。
- src/contexts.py 实现按正常训练样本学习区分力、逐步等候、候选选择、校准和测试。src/analyze.py 核对计费、时间、通道次数和端点，写出 results/summary.csv、paired.csv 和 exposure.csv。score_*.csv 与 fees_*.csv 保存序列明细。t0、first 是从零开始的步数，无事件为 −1，未报警为 3072。
- base 表示没有新增诊断测量。first、random、value、placebo、half、weak 依次为首个机会、均匀随机位置、按训练价值等待、用无关模拟类别决定等待、候选排名前两类、候选排名后两类。half_s 和 half_p 是弱化反转的压力测试场景，与 half 策略不同。s 代表滑动，p 代表按压，iid 代表同类独立供体，rev 代表完整反转，plus、minus 是单独加在反馈上的正负偏置。
- score 的 method 列分别为 sign 符号和 group 分组概率残差。own 独立校准，共用的 common 是六种付费方案中最大的门槛。paired 令价值等待减去对照，差值为正代表价值等待能定位的比例更高。focus 是在 384 步内新增的目标通道读数均数，m0 至 m3 是这批读数在各记忆码中所占比例。
- src/challenge.py 在额外的验证和测试轨迹上执行三种离线置换，只在完整机会块内操作。challenge_cuts.csv 记录等权混合验证峰值的阈值与并列时报警概率。mixed5 模式只保证在验证集上按独立随机数计算的期望误报为 5%。common 复用第一批的统一阈值。challenge_scores.csv、challenge_summary.csv、challenge_pairs.csv 分别为明细、汇总与配对差。
- src/check.py 由另一段逐次机会逻辑重建价值等待。先删除真实计分和事件标签、将未选反馈改为空值，再屏蔽未买读数，验证轨迹相同。替换第 1118 步之后的输入，核对所有在线策略此前的决定。对 96 个信号、物体、剩余机会组合，检查训练所得阈值与简化规则等价。reduced_rule.csv 仅用于描述本批拟合值。
- src/economics.py 使用原测试序列额外计算带有真实状态特权的响应参考。收益相对不添加新诊断的控制器，正值表示节省。收益核算有意允许知道恢复时刻，只适合检查费用是否可能收回，不作为真实策略报告。
- logs/challenge.txt 记录首次附加实验因导入到同名旧模块而未启动的错误。修正导入路径后的运行在 logs/challenge-fixed.txt，独立复核在 logs/repeat.txt。旧模块和原研究目录未改动。
