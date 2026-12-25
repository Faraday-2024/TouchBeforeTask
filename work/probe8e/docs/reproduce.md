# 08E　离线复核与再训练

数据源为 Ahalya Prabhakar、Aude Billard、Dominic Reber (2021)，[Multimodal Sensory Learning for Object Manipulation](https://zenodo.org/records/6372438)，[DOI](https://doi.org/10.5281/zenodo.6372438)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本包复用 08D 从真实 ROS 记录提取的触觉和关节序列，最近时间点采样并转为 float32，时间标记和通道说明见 docs/sensors.md。无音频。仅有数据归属，不意味原作者认可本文的分析。

## 离线核验

在解压根目录，Python 3.11 和 NumPy 1.26.4 已验证。必要时限制 MKL_NUM_THREADS 和 OPENBLAS_NUM_THREADS 为 1。在已存在结果的目录不用运行训练。以下三个 Python 命令不会读取外部数据，view 的输出路径必须不存在。

```
python -B src/audit.py
python -B src/check.py
python -B src/viewer.py results/08e.html
node src/test_view.cjs results/08e.html
```

audit.py 从稀疏数据重新求时序统计、七关节波动和精确测试块。用 SVD 独立复算所有源读出、校准与判据。check.py 核对远端计算节点写入的全部 22 个结果文件散列及输入干预锚点。viewer.py 核对 160 个图表设定，线性和固定种子 37 的网络各展示十块 × 两种源动作。其余表和报告取三个种子的平均误差。Node 检查使用内嵌脚本与简化页面对象核验所有 6,240 个显示状态，未做浏览器截图比较。若重复执行 viewer.py，请给不同目标路径。

补充诊断使用独立双重形式岭回归重算。若要再跑一次，在新解压的临时复制目录，将原有 results/attribution.csv 另存后运行 python -B src/replicate.py。该入口创建新表且不会覆盖已有文件。权重舍入和 BLAS 差异可能导致最后几位有别。可先用 sha256sum -c SHA256SUMS 检查解压原包。

## 文件约定

- docs/protocol.md 是主评分方案，docs/challenge.md 是主结果揭晓前另加的消融。docs/diagnosis.md、linear.md、attribution.md 是看过结果后的探索。附带的 external.md 和 fera_index.csv 是另一份公开数据的下轮计划和公开文件索引，未参与 08E 训练和评分。
- results/codes.npz 以 折号.方法.种子 索引 300×8，heads.npz 只含可直接比较原后果的六种预测头。变化头保存的是预测变化，复原绝对读数时须加前半均值。0 是上下晃动，1 是旋转。折号按材料名从小到大，每类连续三折，余数 0 和 1 表示只训练相应动作，余数 2 表示两动作都可见。新动作与熟悉动作在同一测试行上评估，严禁把两者当独立物体。
- 主表 direct、original、head_summary 依次为原头逐种子、逐块、均值。detail、blocks、aggregate 是冻结新任务的同一层次。gates、deltas、seeds 给出判据、按材料配对差和种子结果。正差代表指定的变化记忆更优。task 为 level、variation、spread、effort。raw 是不给新反馈。bias1、bias4 仅改偏置，trust4 拟合限制在 0 和 1 的斜率并更新截距。blank 在每种校准预算下退为对应均值。
- readouts.npz 保存未校准预测，轴顺序见 src/readout.py 的 KEYS 和 NAMES。effects、reload 对应事前增加的干预与复载。diag、diag_blocks、diag_summary、selection、trajectory、linear、attribution 为事后机制探索。gate4 使用的是相对沿用预测的变化向量，无截距，不等于迁移任务上的 trust4。两者目标、权重和用法均不同。
- 原始采集批次与类别混杂。动作时长与周期也可使两个任务天然不同。全部分析均为已有真机数据离线回放，不能推断交互成本、节省的动作数或真实部署获益。

## 从头再跑

使用新工作目录和空 results、logs，复制 src、docs、data 和 sbatch 脚本。原研究目录不可覆盖。只在 Slurm 分配的计算节点运行。提交 smoke.sbatch 先打乱留出未来检查泄漏，train.sbatch 使用 1 张 H100，PyTorch 2.7.1+cu128。训练结束后依次运行 score.sbatch、challenge.sbatch、diagnose.sbatch、linear.sbatch、replicate.sbatch，均仅需 CPU。重跑产生的原始散列可能因硬件和库版本而异。请根据本地集群修改分区、路径和环境，在新的副本中更新 docs/inputs.sha256 中相应校验值。保存模型权重和解码器原件位于计算服务器 08e_residual/results/state0.pt 至 state14.pt。本精简包只保留冻结记忆与原头预测，复算主表和所有探索比较无需模型权重。

## 下一数据的来源

Michele Rocca、Sheldon Andrews、Kenny Erleben、Hang Yin (2025)，[Suction-based Gripping and Sealing Data under Dynamic Robot Motions](https://zenodo.org/records/17572045)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。只带元数据和 ZIP 目录抽取结果。catalog.py 生成过的索引需要公开 ZIP 最后 2 MiB，放于 data/fera_tail.bin，仅可在尚未有索引的新目录调用。信号和采样方式由后续轮次独立验证。
