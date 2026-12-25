# 07P　重启取证与辨别信息来源

[研究报告](../../outputs/07P-停下以后凭什么再试一次.md)　·　[交互笔记](../../outputs/07p-interactive.html)　·　[复现日志](logs/replay.txt)　·　[独立审计](logs/audit.txt)

## 复算

在本目录打开命令行，使用带 NumPy 的 Python、支持 C++17 的 g++ 和 Node。原环境为 Windows 11、Python 3.12.16、NumPy 2.3.5、MSYS2 UCRT64 g++ 15.2.0。各项按单线程顺序执行。源码、校准和预存的表都已随包提供，不读其它工作区文件，不需要登录。命令中的 python 应指向上面所述环境。

```powershell
python -B replay.py
python -B audit.py
python -B view.py
node check_view.js
```

[replay.py](replay.py) 在一次性目录重建每张生成表，逐张核对 SHA256。字节相等要求一致的工具链，尤其是标准库洗牌实现和数值库。工作副本中的原始 CSV 不改写。直接编译运行单个 C++ 文件会写同名结果，因此复算优先用 replay.py。[audit.py](audit.py) 从 [校准输入](results/calibration.csv) 重建观测概率，独立计算后验、规划、配对公式和两组追加核对。[view.py](view.py) 用 [模板](docs/template.html) 重建离线页，覆盖解压目录内的同名 HTML。[check_view.js](check_view.js) 在 Node 虚拟机用模拟文档对象执行交互逻辑，不是浏览器像素测试。[package.py](package.py) 创建尚不存在的压缩包并重开验收。

## 数据和源代码

| 问题 | 设计与实现 | 逐号数据与比较 |
|---|---|---|
| 无强制首读的单通道决策 | [主计划](docs/plan.md)、[网格](src/grid.hpp)、[模拟](src/task.hpp)、[执行](src/main.cpp)、[统计](src/analysis.py) | [验证](results/validation.csv)、[逐号](results/main.csv)、[均值](results/main_mean.csv)、[配对](results/main_paired.csv)、[轨迹](results/trace.csv)、[网格](results/grid.csv) |
| 同价、同历史 | [计划](docs/checks.md)、[执行](src/check.cpp)、[统计](src/check_stats.py) | [选择菜单](results/menu.csv)、[逐号](results/check.csv)、[均值](results/check_mean.csv)、[配对](results/check_paired.csv) |
| 四个未知通道 | [计划](docs/partner.md)、[模型](src/partner.hpp)、[执行](src/partner.cpp)、[统计](src/partner_stats.py) | [单批](results/offers.csv)、[验证](results/partner_validation.csv)、[逐号](results/partner.csv)、[均值](results/partner_mean.csv)、[配对](results/partner_paired.csv)、[轨迹](results/partner_trace.csv) |
| 仪表可能失灵 | [计划](docs/recheck.md)、[勘误](docs/correction.md)、[修正模型](src/verified.hpp)、[执行](src/verified.cpp)、[统计](src/verified_stats.py) | [验证](results/meter_validation.csv)、[九状态抽检](results/nine.csv)、[同号重算](results/repaired.csv)、[重算均值](results/repaired_mean.csv)、[重算配对](results/repaired_paired.csv)、[新号](results/verified.csv)、[新号均值](results/verified_mean.csv)、[新号配对](results/verified_paired.csv)、[轨迹](results/verified_trace.csv) |
| 更强门槛 | [计划](docs/strong.md)、[执行](src/strong.cpp)、[统计](src/strong_stats.py) | [验证](results/strong_validation.csv)、[条件选择](results/prices.csv)、[逐号](results/strong.csv)、[均值](results/strong_mean.csv)、[配对](results/strong_paired.csv) |

**以下仅留作勘误证据。** 原版 [recheck.hpp](src/recheck.hpp)、[recheck.cpp](src/recheck.cpp)、[meter_stats.py](src/meter_stats.py) 的假想观测计价存在错误。[旧逐号](results/meter.csv)、[旧均值](results/meter_mean.csv)、[旧配对](results/meter_paired.csv)、[旧轨迹](results/meter_trace.csv) 不用于支持结论。固定周期验证不调用该计价函数，故仍使用原验证选择。共用函数为 [clock.hpp](src/clock.hpp)、[common.py](src/common.py)、[util.py](src/util.py)，沿用上轮副本。校准文件是唯一非生成 CSV。

## 读数约定

- 各项均以 rep 为重采样单位。world 是评分条件，policy 是策略。不同世界同号共享随机量，不能把它们当独立样本。配对表中 gain 为 other 减 method。损失列正值代表 method 更省。费用与行为率列也使用同一减法，正值只代表数量更小。均值四舍五入后各项相加可能相差末位。
- loss 为单次操作含费损失，task 为错误行动损失，fee 为测量费。early、late 是全部机会中的首读和配对比例。每次配对包含一次首读。旧经验仪表实验将 late 拆成 normal 和 anchor，后者为独立标尺。first、last、cut 在导出时从 1 计数，分块实验未首次测量记 33，从未测量的 last 记 0。slot 与 truth 中的通道编号从 0 起算，单次历史的 y 或 z 为 −1 代表没买。九状态实验中 newSlot 或 which 为 0 代表改变后没有可用通道，若未发生改变则该值不参与评分。
- 单通道中 alarm 为真实 U 时是否曾给任一方向至少 90% 概率，prealarm 仅截至指定切点前。seen 为切点起 64 次内至少买过一对，right 为该窗内方向正确且该方向概率至少 75%。wait 无观测时记 64。after 为从切点起的平均含费损失。只在有实际相应切换的组解释这些窗口。expect 以已生成首读和真环境计算条件期望，主报告使用实现的损失。
- 四通道中 deadProb 是终局永久无关后验，possible 是终局是否存在关系，located 是终局概率最高的通道方向是否正确，solved 还要求该方向概率至少 90%。alarm 在块首及末次测量完成后评估。noDead 的永久失效先验为零。虚假恢复组只有读数看似转稳。
- 九状态中 alarm 是实际改变前是否曾给旧关系至多 10% 概率，found 为改变后至少有一次达到此阈值，solved 为终局正确改变后状态概率至少 90%。均按全部编号平均，包括未改变序列。changed 给出实际改变比例。delay 以块计，未发现记剩余 window，未改变时两者为零。tail 为最后四块平均损失。preAnchor、postAnchor 分别为改变前后标尺份数除以全长。旧经验对照在行动上始终沿用旧通道，不依后验改选。
- 探索性检验使用相同的百分位区间算法，不做多重比较校正。具身动机下的标记模拟没有动作影响未来状态、实际运动或自主生成新传感器。
