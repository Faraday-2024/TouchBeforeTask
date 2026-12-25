# Touch Before Task · 先接触，后给任务

机器人还不知道下一步要做什么时，应该从一次接触中记住什么？有了目标以后，怎样判断该相信这段记忆，还是值得花代价再测一次？

我们把这两个判断分开检验。网络先读一次探测的传感时序，写下有限长度的记忆。冻结记忆后，才给读出器新的选择任务。评价时同时计算选错动作的损失和追加测量的费用。

**[研究目录](STUDIES.md)　·　[最新完整报告](outputs/08G-固定负载和档位后记忆还剩什么.md)　·　[离线交互图](outputs/08g-interactive.html)　·　[分轮复算包](https://github.com/Faraday-2024/TouchBeforeTask/releases/tag/snapshot-08g)**

## 目前看到了什么

在 480 条真实机械臂记录中，我们同时留出两个训练时未见的表面。将同一探测动作、相同负载和执行档位下两面的记忆互换，检查选择是否变差。下表为十组表面对的平均错选损失，越低越好。任务 A 和 B 分别比较腕部信号前三列、后三列的抽样幅值峰值。

| 测试 | 正确记忆 | 换面后的记忆 | 正确记忆占优 | 简单变化统计 |
|---|---:|---:|---:|---:|
| A | 0.1677 | 0.1697 | 6 / 10 | 0.1857 |
| B | 0.1725 | 0.1910 | 10 / 10 | 0.1654 |

B 的结果说明网络利用了一些与当前表面相关的信息。不过，八项简单统计在 B 的平均损失更低。十对表面来自同五个表面，采集批次和装夹差异仍可能影响结果。研究尚未证明普遍的跨任务复用优势。

[逐对结果](work/probe8g/results/pairs_by_surface.csv) · [判据和未通过的比较](work/probe8g/results/pairs_checks.csv) · [补测的收益与费用](work/probe8g/results/purchase_summary.csv)

## 建议阅读顺序

1. [研究起点与最初假设](outputs/研究评估与预实验.md)　为什么要在任务公布前写下记忆。
2. [08A · 冻结记忆](outputs/08A-一次接触学到的记忆能否跨任务复用.md) 与 [08B · 动作相同的干扰项](outputs/08B-动作相同却认错了物体.md)　什么结果可能被误读成识别了物体。
3. [08C · 补测的价值](outputs/08C-学会判断哪一次补测值得做.md) 与 [08F · 换设备复验](outputs/08F-遮挡自检能跨设备复现吗.md)　为什么犹豫时多看一眼有时反而增加损失。
4. [08G · 同配置换面](outputs/08G-固定负载和档位后记忆还剩什么.md)　如何区分接触信息与共同的运动参数。

**08H 正在准备中。** [检验方案](work/probe8h/docs/external.md)固定了速度和压力，按纹理编号留出并检验两个未见动作。[质检补记](work/probe8h/docs/qc_amendment.md)说明为何必须同时报告两种口径。仓库包含方案、采集及训练代码和合成单测记录，尚无这轮正式结果。

## 在本地核对

克隆后的主分支包含研究报告、16 个离线交互页面、源代码和结果表。体积主要来自逐项结果 CSV。运行下列命令可以用 Python 3.11 标准库从逐对结果重算上表和补测比较，不需要下载模型，也不需要 GPU。

```bash
git clone https://github.com/Faraday-2024/TouchBeforeTask.git
cd TouchBeforeTask
python tools/check_summary.py
```

在本机用浏览器打开 [08G 交互页](outputs/08g-interactive.html) 即可切换任务、对照和价格。GitHub 文件页展示 HTML 源码。

要从冻结记忆和预测数组复算，请只下载所需轮次的 [Release 附件](https://github.com/Faraday-2024/TouchBeforeTask/releases/tag/snapshot-08g)。例如 [08G 复算包](https://github.com/Faraday-2024/TouchBeforeTask/releases/download/snapshot-08g/08g-evidence.zip) 约 28 MB。单独解压后从包根运行 `python -B src/validate.py`，需要 NumPy。完整流程见[复算说明](work/probe8g/docs/reproduce.md)。

## 数据与边界

[数据出处与归档范围](DATA.md)区分仿真轨迹、公开实测记录和离线重放。对同一名义配置的历史记录进行配准，不能证明真实机器人在当场换动作时会得到同一结果。主动补测的代价按各实验定义计量，不能直接换算为实际设备时长。
