# 08F 复算指南

主实验检验另一套真实设备记录上的方法复现，在源表面重新拟合。补充实验从腕部六个通道前半段学习冻结记忆，两项选择任务共用它。增补表面未参与网络、归一化、决策读出或策略拟合。实验使用离线记录，没有控制真实机械臂，也未检验仿真到真机的迁移。

## 直接检查证据包

在新目录解压，从包根执行。轻量检查使用 Python 3.11、NumPy 1.26.4 和 Node.js。保留输入的原始换行。SHA256SUMS 覆盖除本文件清单本身以外的全部打包文件。在 Linux 可用 `sha256sum -c SHA256SUMS`。Windows 请先启用 Python 的 UTF-8 模式。

```text
python -B src/audit.py
python -B src/verify_files.py
python -B src/utility.py
python -B src/view.py results/08f.html
node src/test_view.cjs results/08f.html
```

audit 用独立 SVD 从采样值复核主任务。verify_files 对照作业日志中的 27 个散列再从决策明细重算三张表。初次本机验收曾因导入辅助函数时写错名称而中止，logs/verify_files.txt 留档，修复后见 logs/finalchecks.txt。utility 是事后诊断，复算 docs/utility.csv，逐笔拆开买入后预计和实际的损失减少。margin 比较读取每块第一次测量的全部预测，在同样次数下优先看绝对差最小的样本，平手均分名额。该项需要整批排序。展示页可独立离线打开，Node 检查不同选项的渲染结果。

## 结果入口

- docs/external.md 与 docs/conventions.md 为主检验，results/main.csv、summary.csv、criteria.csv、strata.csv 为对应证据。
- docs/secondary.md 为事前补充。results/rates.csv 给出指定价格下的均值与分种子极值。choices.csv 是明细，choice_gates.csv 是通过判据。decision.npz 按 scenario.csv 行排列，随后依次为任务、24 个配对条件和七列。七列为实测差、一次和两次测量预测差、补测预期节省、错配损失、小间隔与大间隔指示。前三列均除以源平均绝对差。
- docs/calibrate.md 与 results/calibration.csv 为揭盲后四条校准分析。docs/reserve.md 为发现排序线索后另行冻结的额外检验，results/hold_summary.csv、hold_surface.csv、hold_checks.csv 为对应结果。cost 对表面等权，weighted 对条件等权。mismatch 列将同一表面的其他配置记忆全部轮换。
- results/codes.npz、ctrl_codes.npz、hold_codes.npz 存储冻结记忆。权重文件留在原计算目录，未纳入本包。对照复核输出见 logs/82640.out 和 logs/82652.out。

## 数据与重跑

本包附 480 + 112 条传感记录的采样值、行索引和记录清单。原始来源、许可与处理见 [source.md](source.md)。主表面之后另取的 112 条见 reserve.md。使用了公开资料索引 docs/fera_index.csv 和元数据 docs/z17572045.json。若需从归档重建，请另建 Windows 工作目录，仅复制 docs 与 src，创建空的 data/ranges，依次运行 `python -B src/prefetch.py`、`python -B src/extract.py` 和 `python -B src/reserve.py`，需要 curl.exe、网络与服务器的字节范围支持。只解压所选成员并检查其长度、CRC 和字段，仅读取数值字节。不要对下载内容开启 pickle 反序列化。比较主表和增补表中的内容散列与采样索引。不同环境压缩存档时的字节可能不同。

完整训练须在另建的 Slurm 工作目录中操作。复制本包 docs、src、data 及 sbatch 文件，建空 logs、results，先校验 docs/inputs.sha256 和 docs/hold.sha256。原集群使用 预先激活的 Python 环境、PyTorch 2.7.1+cu128，脚本含当地节点与路径。换集群时另存副本并记录修改的脚本及散列。每个作业成功后再提交下一个，以下是可复算的顺序。

```bash
set -e
for job in smoke sanity external train decision verify calibrate control oldcontrol holdout holdcheck
do
  sbatch --wait "$job.sbatch"
done
```

只有 train 和 control 各需一张 H100。记录源划分与梯度步骤保持固定。完成后在新结果目录运行 `python -B src/metrics.py` 生成 rates 和 strata，再作轻量检查。不同硬件上浮点值可能微变，复核数值时应使用容差。核对原存档时按字节比较。
