# 08A　冻结记忆的迁移与检索

先看 [研究报告](08A-一次接触学到的记忆能否跨任务复用.md) 和 [离线案例](08a-interactive.html)。图表的编号比 NumPy 数组下标大 1。材料参数只在生成与分组验证时使用。

## 在普通电脑复算

解压后从包根目录运行 `python -B replay.py`。用 Python 3.11.6 和 NumPy 1.26.4 测试过。程序检查包内文件散列，在系统临时目录用冻结编码复算模拟数据的各表，对照保存结果。无需 GPU、MuJoCo 或联网。不同 BLAS、硬件和库版本对浮点近似、接近平局的排序可能有影响。保留原始文件，用单独空目录复跑每个脚本，已有输出会阻止写入。

额外复算真实机器人结果可运行 `python -B replay.py --real`。数据来自 Lopes 和 Camarinha-Matos, 1998, [Robot Execution Failures](https://archive.ics.uci.edu/dataset/138/robot+execution+failures)，[DOI](https://doi.org/10.24432/C5M89N)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。不附带原始压缩包。脚本通过 UCI 官方地址读取并校验 zip，只解析五份 lp*.data。派生物包括去重、非线性幅值变换、编码、摘要和比对。来源与评估分组见 docs/addendum.md 及 src/records.py。

## 从传感器数据重新训练

Linux、MuJoCo 3.3.2、NumPy 1.26.4、PyTorch 2.7.1+cu128。先复制 src、docs 和六个 sbatch 文件到新目录，创建空 data、results、checkpoints、logs 子目录。在有授权的 Slurm 集群上适配分区、节点与解释器路径，再按以下顺序逐项等待成功。训练任务每次用一张 H100。打包的权重只有编码器，训练用预测头在冻结后丢弃。

1. collect.sbatch 生成首次探测、后果与隔离的评分文件，train.sbatch 训练首轮编码器。保持原始采集日志供复核。若更换作业号，复算 fresh_eval.py 前把新采集输出复制为日志目录内的 82469.out。
2. newdata.sbatch 生成配对测试探测，more.sbatch 载入冻结权重并训练目标干预对照。
3. repeatdata.sbatch 重放同一训练流并逐个核验首次输入，repeat.sbatch 训练相同动作的三类预测网络。
4. 在含上述新生成文件的目录，依次用 Python 运行 src/evaluate.py、fresh_eval.py、support.py、lookup.py、lookup_score.py、explore.py，后五个也都在 src 下。records.py 为独立离线记录评估。分析使用的真实数值以 CSV 为准。results/lookup.npz 是事先选定的邻居索引。其键为模型名与种子，每行按熟悉与改变幅度两列保存。物体编号和物性没有作为网络输入。
5. SHA256SUMS 校验原证据包快照。重训可能改变压缩容器、硬件计算与文件散列，请用新日志里的散列核对新生成文件，按表格对比性能。

## 计分

summary.csv 等表中 skill 为相对盲选减少的损失比例，任务名后带 Regret 的列是平均多损失的毫米数。检索表中 gain 是相对全库均匀检索缩小的新旧后果差距，Mm 列是绝对毫米差。real_summary.csv 使用 balanced 表示分类平衡准确率。比例均以 1 表示 100%。每个相应 paired 表中正差代表第一种方法较好。网络种子、配对、未通过的比较分别保存在对应表中。
