# 07L　复算与查表

保留 07l 目录结构，进入 work/probe7l。Windows，Python 3.12.16，NumPy 2.3.5。除最后的网页逻辑自检需要 Node 外均仅用 Python 和 NumPy。本机单线程。数据是既有 MuJoCo 轨迹库的离线读数，运行不需联网或 GPU。请保留 Python 断言。下列命令重新计算，并逐字节对比已有文件。改变浮点环境可能影响字节比较。

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python -B src/sources12.py --verify
python -B src/fixed12.py --verify
python -B src/stats12.py --fixed --verify
python -B src/actions12.py --verify
python -B src/stats12.py --verify
python -B src/check12.py
python -B src/diagnose12.py --verify
python -B src/dynamics12.py --verify
python -B src/order12.py --verify
python -B src/reuse12.py --verify
python -B src/endpoint12.py --verify
python -B src/receipts12.py
python -B src/view12.py --verify
node src/check_view.js
```

要在全新副本中写入结果，保留 results/bank.csv、results/frozen.csv、invalid、源码、docs、相对依赖目录及空的 outputs 目录，去掉 --verify。生成文件采用独占创建。压缩包根层的 SHA256SUMS 使用相对 07l 的路径。

## 阅读顺序

1. docs/plan.md 为主设计，docs/diagnosis.md 在读到固定时机结果后、读取整程结果前写下。其余 docs/dynamics.md、order.md、reuse.md、endpoint.md 分别是依次新增的本地设计。每一步都换了随机序号，仍共享物体库与物理假设。这些是本地时间记录，未做公开预注册。
2. results/calibration.csv 记录两路各两件参照物和置换物的校准库行号，从零开始。ok、bad、rev 分别为正常、无关、反向读数的校准概率。通道 0 滑动，1 按压。按已知校准物体身份积分参照物的初始码。任务接触只对有直接配对的结果更新异常假说，超出校准表支持时保留原信念，照常收费并记 zero。
3. fixed、twins 是不反馈给环境行动的诊断。task、ref、other 为同一时刻买任务读数、首选或另一件参照物。correct 与 brier 衡量旁观者是否能认出中途切换。right 是末段快慢方向，future 是两路未来 32 步概率误差之和。same32 等是可见经历完全相同的指标。_summary 与 _paired 是汇总和配对区间。twin_summary 的 n 是 192 对，共 96 个独立序号。
4. actions 中 14 种场景和 10 种行动。auto 为六动作估价，top 只许估首选参照物，local 只许估任务物体。pair 用成对规则摸任务物体，ref 用相同规则摸首选参照物，first 只买首笔，organic 有日常同路反馈即取消第二笔，random 随机挑参照物，yoked 是离线等额机会重排。d_ 表示潜在分界起置换了参照物。loss 是每步选物后悔值加实付费用，premium 加上每笔参照接触 0.04。report 是曾以超过 90% 的后验认为存在反复切换，只有静态组才是误报。mis 是曾错误反用信号且改变选择。right 为 −1 时不适用。
5. diagnosis 为不同世界先验加权的局部诊断。A 是起始物体，B 是另一件，首笔固定 A。三字母表示付费续查顺序，均可提前停止。tree 是各自先验下的树上计算值，next 每一位依首笔分箱分成停止、A、B 或随机。paths 汇总完整规划实际序列。diag_loss 保存每个编号的策略损失。permuted 是层内重排期望，区间以观察到的顺序比例固定，不用于主判定。
6. dynamic 记录隐性故障来源改变，look64 为从每个时点向前看 64 回合，now 只优化当下。grid 是各信念格点和第一笔分箱对应的购买决定。A 只复查原件，B 换另一件，added 是当前本会停止却为了后续购买 B 的比例，right128 是分界后 128 回合的平均来源判断，delay 是首次后验达到 90% 的回合数。missing 的生成机制不在两类之中，fast 没有单一分界，相关来源与分界指标以汇总表留空为准，原始表中相应位置为记账占位。
7. audit 事前决定是否强制观察一对 A。reuse 另取独立序号，对原有检查与保底抽样一起计分。selected、incidental、uncorrected 是刻意保留的失效对照。reuse 的 net_A 是本来要停止或买 B 而改买 A 的次数。alarm 是整条序列是否报警，early 是未知变化前误报，detected 是出现未知变化后才首次报警，delay 对提前报警和未检出都按余下长度截尾。mixture 将 swap 与 missing 等权。非 missing 场景下相关时点只用于记账，不能当检出。endpoint 为随机中间接触后共同终点，wait 表示无干预效应世界，selected 表示该世界发生选择性缺席。
8. 除 endpoint 为两比例差外，配对区间均按独立编号重抽 20000 次。损失或费用比较为 ref 减 policy，准确率和检出率改为 policy 减 ref，正值表示指定方向改善。不同实验的 loss 不能横比。报告不按表现筛选测试序号。

## 排错和验证

首次启动整程时旧反向选择函数要求三维输入，在写表前退出。补上时间轴后，第一次整程估价分支异常地全为零。检查发现旧 ratio 函数参数顺序为分母、分子，有效持续时间被算成了倒数。保留错误版本、失效的三表和说明在 invalid 中，排除出结论。修复为显式除法，同种子重跑，未重新调参。logs/actions3.txt、stats-final.txt、audit2.txt 和 repeat-* 为有效记录，actions2.txt、stats-actions.txt、audit.txt 属于失效版。另逐步核对旧版单笔估价、独立条件时长、10752 份不受影响的基准和 451584 个隐藏未购信息后的行动。
