# 07M　离线复算说明

保留解压后的 07m 目录结构，进入 work/probe7m。实测 Windows，Python 3.12.16，NumPy 2.3.5，最后的网页逻辑测试另用 Node。全部运行在本机 CPU，各计算进程单线程。不要禁用断言。唯一的旧数据输入是 results/calibration.csv，程序核验其 SHA256。校准表由上一轮的物体接触记录得到。这次模拟的是校准分布和假定的环境规律，没有运行新的物理引擎。

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python -B src/core13.py --verify
python -B src/experiment13.py --verify
python -B src/analysis13.py --verify
python -B src/check13.py
python -B src/economy.py --train --verify
python -B src/economy.py --verify
python -B src/deploy_stats.py --verify
python -B src/joint13.py --verify
python -B src/joint_stats.py --verify
python -B src/decision13.py --verify
python -B src/decision_stats.py --verify
python -B src/live13.py --verify
python -B src/live_stats.py --verify
python -B src/threshold13.py --verify
python -B src/audit13.py --verify
python -B src/view13.py --verify
node src/test_view.js
```

验证模式在内存中重新生成结果并逐字节核对。浮点环境和行尾格式不一致可能影响字节比较。若从头写一套新结果，在另一份空目录结构中仅保留 src、docs、results/calibration.csv 及对应空的 outputs 目录，去掉 --verify。清单 SHA256SUMS 的路径相对 07m。logs 下保留首次启动与重算记录。不要把生成表作为训练输入，唯一例外为 economy.py 读取用独立模拟校准的 continuation.csv 和 fixed_cost.csv。

## 文件和指标

- docs/plan.md 在读新测试序列前写下。后续依次是 economy、combination、decision、live、threshold 六个本地设计文件中的后五个。后者分别针对前面看到的失败另换随机序列。未经公开预注册。每项的配对单位是 rep，与受控条件和策略共用，不能把动作数当独立样本。paired 表 diff 一般为对照减指定方法，准确率改为指定方法减对照。每项 20000 次编号重抽，lo、hi 为未校正多重比较的 95% 百分位区间。跨任务的 loss 量纲、试验价格和信息权限不同。
- alias 给出联合可见率与读数。records 每个编号在 pilot、old、追加 64/128/256 次和自主停止时各一条，stage 为 −1 时读 spent。summary 与 paired 是均值和区间。c 依次为等待早、等待晚、接触早、接触晚。lo/full/side 在 records 中代表最高后验条件下普通、强制、旁路的平均增量。mse 是把 16 种全拆开设置、4 种操作与时刻、3 条读数路径等权后，潜在失准率的预测平方误差。exact 要求条件和三路方向全对，未设必须先报警。alert 为整段混合似然比曾达到 20，final 为最后一次达到门槛。probe 阶段的 qualified 为事后数真正碰到条件的次数。仅六个主条件解释结构恢复指标。
- deployment 为训练外序列的部署代价。economics、economics_paired 为汇总。side 仅据旁路主动选择，scycle 为旁路轮询，sfocus 只查当前最可信条件，active 为三路完整主动选择。stop 中的 learn 为从模拟后续净收益训练的回归，chosen 为独立校准的固定档，confidence 为修正了重合零质量的停止条件，数字为固定次数。h 是部署次数。训练使用平均独立字段，测试使用四对全部相反的新组合。新测 mid 取 0.23。records 里的旧停止阈值无法触发无变化分支，保留不回改。
- joint、joint_summary、joint_paired 为同时拆开几对的组合试验。one 至 four 是相应试验次数，按各自规模计费。info 最大化参数信息量，impact 减少未来失准率的预测方差，cap3 不能测试四对，monotone 强制效应持续，mix3 将成本平均分给三对与四对。exact 仅指正确指出隐藏集合，correct 是动作达到最低损失。未识别集合不一定导致做错。旧基线费用为零。
- decisions、decision_summary、decision_paired 为直接估算决策收益的独立试验。dec48 对假设未来至多 48 份预算重复同一设计求期望，执行 12 份后重算。dec12 只看一批。work48 仅考察 5 个与工作动作对应的设置。fixed0 到 fixed4 分别把四分之零到四分之四预算用来试四对。stop=value 若窗口的期望部署收益不足就停，bound 为完全信息上界规则。vs 是对照的预算或停止方式。首次运行中固定分配返回标量，按序号取值时因维度退出，修正为逐个编号相同的向量，在写表前修正并重跑。见 logs/decision.txt、dec2.txt。
- live、live_summary、live_paired 为 768 回合的自我保护试验。rate 为解除保护后获得反馈的概率。probe 为付费核验次数，natural 为可用业务反馈次数，open128 为改变后 128 回合解除保护的比例，alert 仅在 same 下解释为误报。prior 初始为旧机制确定。live_grid 保存每个信念点的策略，其中 probe 在部署前决定，release 在可能得到旁路结果之后决定。threshold_val、threshold_test、threshold_paired 分别是阈值校准、换序号测试和区间。grid_check 比较 2001 点与 8001 点规划。
- check13.py 另枚举 8000 种模型核对因子分解，验证相同历史和未买读数遮蔽。audit13.py 独立积分 300 个计数试验并验证规划网格。HTML 可离线打开，不调用浏览器账户或外部服务。
