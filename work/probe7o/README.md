# 07O　复算指南

[研究报告](../../outputs/07O-该在什么时候再看同一个对象.md) · [离线交互实验](../../outputs/07o-interactive.html)

控制器对同一有噪声二元标记的计数做预测。唯一旧输入数据是 07N 的 results/calibration.csv，已随包提供，SHA256 为 cb30e161b71e3cb129817fc73beec93cee02f2d8dbb3098a7a9ca8d70b5c0953。公共内核 clock.hpp 取自前一轮的计算常数、二项观测和读写辅助，lattice.hpp 与 common.py 沿用前一轮。其余均为新生成的模拟和检验，未调用机器人或服务器。

## 复算

在解压目录保持 work 与 outputs 平级，进入 work/probe7o。原机 Windows 11，GCC 15.2.0 UCRT64，Python 3.12.16 与 NumPy 2.3.5。使用 g++ 所在目录已在 PATH 中的终端。如果 python 不在 PATH，用对应解释器的完整路径。

```powershell
python -B replay.py
python -B audit.py
python -B view.py
node check_view.js
```

第一条在新的临时目录从源码单线程编译和重跑 7 个数值实验及统计，再逐一比较 33 个生成表的 SHA256。直接在保存的结果旁跑 C++ 程序会覆盖同名表，应使用 replay.py。不同浮点库、编译器和版本可能产生字节差异。第二条是独立算法核验。后两条从保存的均值表和一条时间轨迹构建离线交互图并比较字节，以虚拟控件验证 635 种组合，无需联网或打开浏览器。数值试验不要求 Node.js。

## 按设计顺序索引

| 问题 | 设计 | 源码 | 汇总 |
|---|---|---|---|
| 预测谁更可靠 | [主设计](docs/plan.md) | [记忆与预测](src/forecast.hpp)、[模拟](src/main.cpp) | [main](results/main_mean.csv) |
| 单次与成对观察 | [追加一](docs/pairs.md) | [条件模型](src/link.hpp)、[取证](src/pairs.cpp) | [pairs](results/pairs_mean.csv) |
| 旧条件族是否不足 | [追加二](docs/expand.md) | [序贯上界](src/expand.hpp)、[设置干预](src/expand.cpp) | [expand](results/expand_mean.csv) |
| 是否该采用新规律 | [追加三](docs/reference.md) | [核验规划](src/ref.hpp)、[运行](src/reference.cpp) | [ref](results/ref_mean.csv) |
| 在线决定抽查频率 | [追加四](docs/live.md) | [推断及规划](src/live.hpp)、[模拟](src/live.cpp) | [live](results/live_mean.csv) |
| 配平后改变时机 | [追加五](docs/strong.md) | [严格对照](src/strong.cpp) | [strong](results/strong_mean.csv) |
| 细化网格与三档门槛 | [追加六](docs/fine.md) | [独立复验](src/fine.cpp) | [fine](results/fine_mean.csv) |

各表同名前缀带 _paired 是配对差异，带 _mean 是均值。逐编号记录去掉后缀，ref 的个体文件为 reference.csv。rep 是独立序号，不要把同序号的世界视为独立样本，各策略共享潜在随机数。gain 等于 other 减 method，对损失是正值表示改进，对准确率则相反。共用统计在 [util.py](src/util.py)，每项聚合规则在 src 下的 stats.py 或相应 _stats.py；双重对照务必看具体指标。用 20000 次独立编号配对百分位重抽，live 表同号相邻两条同时重抽。区间不覆盖验证选参的不确定性。

## 数据字典与读法

- main 中 adapt 动态更新短记忆权重，fixed 是独立验证最优衰减 0.95，blend 是固定混合 20% 短记忆。held 是机器看不到的外生同分布盲测负对数似然，chosen 是实际买到的读数的负对数似然。w8 是隐蔽分界或配对时点后八次的短记忆权重均值。trigger 是曾经超过或等于 80%。fake 的读数与 sooner 相同，真相和外部盲测不同。记录中 stage=0 和 y=−1 对应没有核验。
- pairs 的策略名末尾表示已做多少组。locate 同时要求曾报警和最终条件匹配。prob_mse 是晚期安全概率的误差，rate_mse 是翻转率误差。emp 为另抽 512 个对象的行动后悔估计，对照 task 解析积分。原规律的混合似然报警与 expand 中检验所有简单条件不是一个原假设。
- expand 中 alias 是三字段世界和互补世界按同号合并。even 只查偶数，fixed 和 odd 是固定与随机奇数设置。gate 在证据过门槛后切换预测与选点语法，wait 过门槛前还禁止奇数设置，open 不受门槛约束只用扩展语法，old 一直用旧语法。checks 只数后 16 组中的奇数设置。alarm 是旧条件族被拒绝，不等于确定了物理原因。witness 记录 expLog 和旧族上界，相对于翻转率 5% 的似然，upper 只在第 128 组起每四组有值。
- ref 中策略名末尾为后续对象数。plan 与 guard 分别是无额外门槛和放行要求的规划。wrong 是实际采纳了在留出组合上平均更差的整套操作。loss 含全部费用，postCost 去除最初 144 组支出，old 是不启动研究但仍付部署早期读数费，keep 包含已花掉的研究费。决策器固定了一份提案，没有根据独立标尺再重拟合字段。独立性是建模前提，shared 明确违反这一点。
- live、strong 和 fine 中均每 128 次操作为一个对象。核验只供未来使用。check 或 checks 为晚期抽查比例。stable 的 alarm 表示整条 1024 次轨迹中曾错误地给 B 至少 90% 可信度。对切换情形，统计的是实际为 A 时曾有过这一判断。nll 是评分器在全部潜在晚期标记上的预测评分，包括控制器未买到的标记。仪表失效时它只评价可见报告。error 为关系状态错误率。fine 中 task 是剔除所有读数费的实际行动损失。strata 采用 0.55、0.55、0.65 三档，threshold 为固定 0.55，fine 与 coarse 分别为 1601、401 个概率点。
- 单次核验效率受价格与任务时长影响。交互页的反事实价格只改变账单，未重新训练。不同试验的具体费用见各自设计。

## 核验与运行记录

[独立数值检查](audit.py) · [检查日志](logs/audit.txt) · [重跑记录](logs/replay.txt)。初次编译主试验时函数名与 C++ 标准库冲突，动态实验首次编译缺少 map 头文件，均在生成数据前修正并保留编译日志。调参组、检验组、追加试验使用独立种子。数值结论只针对这些合成分布，未验证实体设备。
