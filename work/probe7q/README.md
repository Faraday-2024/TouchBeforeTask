# 07Q　有限时域内的主动复查和跨设备记忆

[研究笔记](../../outputs/07Q-一位记忆能留下什么反证.md)　·　[事前设计](docs/plan.md)　·　[首批结果](results/means.csv)　·　[复核](logs/joint.txt)

Windows Python 3.12、NumPy 2.3.5，使用标准库和 NumPy，单线程，无外部数据。直接在本目录执行以下命令。

```powershell
python -B audit.py
python -B replicate.py
python -B replay.py
```

前两条按不同于主程序的代价网格复核，并做独立模拟。[replay.py](replay.py) 会另建临时文件夹，顺序跑完所有程序并核对结果文件字节。环境不同可能会影响小数末位。该脚本是供复算的入口，本轮已分别执行各个生成程序及独立核对，未再跑整套字节重放。

## 资源

- [value.py](src/value.py) 将策略分别在坏和好两个状态的期望节省组成直线，逐期合并分支并取上包络。单位为一次保护成本。等待或测完都能根据当时后验改变操作。检查出现好读数的概率为 0.2 + 0.6p。模型从当前仍坏时的剩余恢复时间分布更新下一段风险。当前恢复概率 p 已经包含已购读数。
- [sim.py](src/sim.py) 生成 [原始逐号表](https://github.com/Faraday-2024/TouchBeforeTask/releases/download/snapshot-08g/07q-evidence.zip)、[均值](results/means.csv)、[验证表](results/validation.csv)、[决策范围](results/policy.csv)、[抽检点](results/points.csv) 和 [轨迹](results/trace.csv)。clock 是验证选择周期与起点，起点 32 在 0 起算的周期中相当于全程不查。random 为每步独立概率。gate 在概率区间内查，余下时间太短可停止。log 选起点与近似等比间隔，笔数为 1 时只查起点。几何与洗牌复用原 full 的逐号总次数，借未来信息，仅离线。[stats.py](src/stats.py) 按设备号配对重抽 10000 次，输出[区间](results/paired.csv)。gain 为 other 减 method，损失为正表示 method 更省。未作多重校正。
- [certificate.py](src/certificate.py) 用分数计算[末次核验上界](results/certificate.csv)。日志 certificate_print_issue 是首次打印时错误地假定全部家族在第 25 段都不该再查，未输出数据，已纠正展示范围并完成计算。[追加一](docs/extra.md)列出复查诊断。buyAny 是恢复期间曾付费，strict 要求该次检测将信心从低于 90% 推到至少 90% 且当时真的已好。high 允许单靠时间达到。alarm 为坏时曾达到 90%。未严格确认的 delay 记整个首次恢复窗口，永不恢复者窗口为零，不能解释为瞬间发现。均值分母包含所有编号。first、last 为 1 起算，零表示从未付费。
- [追加二](docs/fleet.md) 与 [fleet.py](src/fleet.py) 给出[分支](results/paths.csv)、[单机解析成本](results/exact.csv)、[先验扫描](results/scan.csv)、[家庭似然](results/leaves.csv) 和[跨设备日程](results/menu.csv)。force=0 表示原策略，−1 为从第 21 至 32 段均匀抽一个时点强制检测，其他为指定段号。各行均允许同样的后续学习。变更一段可能影响下一段是否自发复查。gain16 等列按首台加后续 16 台合计，正数表示相对原策略节省。
- [追加三](docs/onebit.md) 和 [onebit.py](src/onebit.py) 生成[编码对照](results/codes.csv)、[分支价值](results/branches.csv)、[取证规则](results/choice.csv)、[独立批次](results/batches.csv)、[抽样区间](results/code_check.csv)。cut9 是第九处分割。best 为在固定检测树上挑出的最佳二元传递规则。conditional 用完整后验，conditionalBit 只记一位。simple 只在第一次检测为坏时加查。same、unrelated、opposite 为共享家族、家族独立、反向家族，后两种仍使用原假设。零信息时 p0 等是后续设备来自 B 族的概率。
- [复核方案](docs/check.md)、[代价网格](audit.py)、[追加模拟](replicate.py)、[完整差值分布方案](docs/distribution.md)、[联合树](src/joint.py) 和 [账单差分布](results/law.csv)。概率由相同未来设备和相同潜在读数的成对分支给出，计算时账单乘二为整数，再做卷积。对应 [初次检查](logs/audit.txt)、[追加](logs/replicate.txt)、[独立积分及交叉对账](logs/joint.txt)。
