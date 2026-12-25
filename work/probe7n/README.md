# 07N　复算指南

[研究报告](../../outputs/07N-它学到的是恢复时间还是检查习惯.md)　[离线交互图](../../outputs/07n-interactive.html)

研究对象是二元状态下带选择性反馈的决策过程。无新物理仿真、机器人或服务器任务。唯一旧输入为 07M 的 results/calibration.csv，已复制入包，SHA256 为 cb30e161b71e3cb129817fc73beec93cee02f2d8dbb3098a7a9ca8d70b5c0953。只迁移了异常标记的两个条件概率。检验问题、刺激和成本均为人为构造。

## 快速复算

保持解压后 outputs 与 work 平级。使用与本机一致的 Windows 11、Python 3.12.16、NumPy 2.3.5、GCC 15.2.0 (UCRT64)，把 g++ 加到 PATH。在 work/probe7n 内执行下列命令。若 Python 解释器不在 PATH，使用它的完整路径。

```powershell
python -B replay.py
python -B extra/compile.py
python -B view.py
node check_view.js
python -B audit.py
```

第一条在新临时目录编译、运行、逐文件校验主研究的 37 个生成表。第二条单独检查额外的三个对照表。脚本从 src/reopen.cpp 取出主函数前的定义，换用 extra/compare.cpp 的新主函数，以免复制时更改方法。第三条从保存的均值和配对表重建交互图并核对原文件。第四条不依赖浏览器，用 Node.js 虚拟控件检查切换图表时的文本、曲线和数值。第五条独立检查链接、个体结果及重跑哈希。数值复算无需 Node.js。C++ 单线程，Python 在引入 NumPy 之前限制数学库线程。不同平台浮点、编译器、库版本或换行差异可能导致字节比较失败。不要在已有数据旁直接运行单个 C++ 程序，它会写出同名表。

## 文件索引

| 研究问题 | 设计 | 源码与统计 | 先读的表 |
|---|---|---|---|
| 只规划当前警报 | [主设计](docs/plan.md) | [记忆与规划](src/clock.hpp)、[主程序](src/main.cpp)、[统计](src/analysis.py) | [汇总](results/summary.csv)、[配对](results/paired.csv)、[每段预测](results/profile.csv) |
| 交换记忆、完全相同的记录 | [追加一](docs/cross.md) | [模拟](src/cross.cpp)、[统计](src/cross_stats.py) | [交叉](results/cross_mean.csv)、[孪生](results/twin_mean.csv)、[停查](results/persistence_mean.csv) |
| 一笔等费证据 | [追加二](docs/marginal.md) | [后验矩](src/lattice.hpp)、[选择](src/marginal.cpp)、[统计](src/one_stats.py) | [汇总](results/one_mean.csv)、[配对](results/one_paired.csv) |
| 未来用途换价 | [追加三](docs/price.md) | [模拟](src/price.cpp)、[统计](src/price_stats.py) | [汇总](results/price_mean.csv)、[配对](results/price_paired.csv) |
| 只交换停查次数 | [追加四](docs/stop.md) | [模拟](src/stop.cpp)、[统计](src/stop_stats.py) | [验证](results/stop_val.csv)、[汇总](results/stop_mean.csv)、[配对](results/stop_paired.csv) |
| 操作改变仪表 | [追加五](docs/endpoint.md) | [模拟与对照](src/endpoint.py) | [报警](results/endpoint_observed.csv)、[全成本](results/endpoint_mean.csv) |
| 停过后重开 | [追加六](docs/reopen.md) | [模拟](src/reopen.cpp)、[统计](src/reopen_stats.py) | [选参](results/reopen_val.csv)、[汇总](results/reopen_mean.csv)、[区间](results/reopen_paired.csv) |
| 同样记忆，每次都查 | [追加七](docs/always.md) | [模拟](extra/compare.cpp)、[复查](extra/compile.py) | [个体](extra/control.csv)、[汇总](extra/control_mean.csv)、[配对](extra/control_paired.csv) |
| 独立数值复核 | [独立实现](src/check.py) | [对照值](src/verify.cpp)、[公共统计](src/common.py) | [核对](results/checked.csv)、[复算记录](logs/replay.txt) |

## 怎么读表

- 序号 rep 以零开始。组内潜在结果使用共同随机数，跨序号独立。四主环境同号等权后才做重抽。停止点交换先把成对序号合并再重抽。配对统计给出 20000 次百分位 95% 区间，未作多重比较校正。通常 gain 为对照减研究方法，损失列为正表示节省。各表的比较对象见 other、method 及跨组键。原始表为 trial、cross、twins、one、price、stop、endpoint、reopen、control 等同名 CSV。配对表从序号级数据生成。
- phase 0 为 48 次学习，1 为 16 次冻结后的新警报，−1 为旧习惯的 16 次记录。both 以 48 与 16 加权，full 再计 16 次旧记录。distinct 在合并行仅是分期覆盖量的加权平均。price、stop、reopen 等用 horizon 或另设 8 次部署，不能跨研究直接比较损失。主试验 known 是带特权的分布对照，guard 永远保护，none 不查，pool 使用主组混合真分布，band 为门槛，learn 为按本次剩余时段规划。one 表的 reset 清空以前的历史且学习期不记忆，option 允许不买，option8 加上未来最多八次估价。
- 每次警报 12 段。checks 在主试验为平均每次警报的笔数，在价格与重开试验为前 48 次总笔数。first、open、when 对本次全程无事件编码 13。alarm 为一次警报中曾在实际危险时给安全至少 90% 概率的比例。错误放开与漏放的分母均含所有时段；重开表只统计转折或配对虚拟转折后的八次。access 是这些警报中至少得到一笔读数。reopen 是曾经停下又查过的序列比例。endpoint_observed 的报警专指操作效果的序贯检验，与上述误报定义不同。
- 计费基准为知道当下状态的最优行动，endpoint 单独按知道操作平均效果的策略计。每段保护 32 次，实际安全却保护，每次损失 c。仍有危险却放开，每次损失 0.32−c。每笔 8 个读数 × 0.16，按全部操作摊销。price 表 old、mid、high 为在固定 0.08、0.16、0.28 下的部署损失。integral 为不抽取价格和状态而直接积分的部署期望，stop 表 integrated 则还加上实际学习费。
- 初次运行追加一时，仪表失效的孪生生成器把真实风险误用为虚拟仪表的后段概率，逐条相同断言立即阻止了输出。日志及三个零字节文件留在 logs/aborted。已改为使用相同早恢复仪表分布，重新执行后断言通过。主试验仅在被额外程序引用前补上 C++ 的显式 return 0。追加四复用价格试验实现时对主函数加了编译开关。没有按效果删除样本。
