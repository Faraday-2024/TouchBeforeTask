# 08G 复算指南

从新解压目录根执行。原实验本机用 Python 3.11、NumPy 1.26.4，Slurm 计算节点 PyTorch 2.7.1+cu128。Node.js 用于离线交互检查。保留文件原换行。SHA256SUMS 记录其余所有包内文件的内容散列。

## 轻量检查

```text
python -B src/validate.py
python -B src/view.py results/report.html
node src/test_view.cjs results/report.html
```

validate 核对锁定的输入、全部回传的结果文件、四份统计表与换面收益分解。view 用包内的汇总数据生成单文件交互页。使用新输出名，避免覆盖已有结果。完整训练另开目录。

## 实验与输出

- docs/development.md 和 protocol.md 区分写入训练与补测。源数据和配准限制见 source.md。08F 的公开实测抽样值和记录清单为 data/real.npz、trials.csv。data/pose.npz 为同一批记录前 64 个抽样行的 TCPPose，抽取器逐个核对原始条目 SHA256、CRC、腕部抽样行。包内没有原 ZIP 和压缩成员。若持有按 08F 清单编号的原始分片，可在另一个空输出目录用 `python -B src/pose.py 分片目录` 重建。确认其余输入在位且 data/pose.npz 尚不存在。读取时不执行对象反序列化。
- 旧冻结记忆和对照为 data/codes.npz、ctrl_codes.npz、decision.npz、scenario.csv、comparison.csv，来自 08F 作业 82638、82639、82646、82647，复制前核对了原始输出散列。复算 08F 本身可用同级 08f-evidence.zip。08G 旧记录的过往结果仅用于复核，网络拟合不接收这些评分。
- src/policy.py 写 results/purchases.csv、purchase_summary.csv 等。purchase.npz 的 test 依 purchase_index.csv 排列，末维为实测差、一次预测、两次预测、原购买策略估值。oof 末维为源内一次预测和真实节省。每笔收益为所有购买加总后除以购买数。net 是对所有情形平均的净收益，net_per_buy 以购买为条件。
- src/network.py 写 frozen.npz 及服务器权重，src/readout.py 用冻结值重新读出。writer_predictions.npz 依 writer_index.csv 排列，末维为预测差和实际差，均除以源平均绝对差。writer_detail.csv 到 writer_checks.csv 给出各项复用比较。按档位分解见 projection.md。
- 双留出方案见 challenge.md。src/double.py 写 pair_codes.npz。src/pairscore.py 写 pairs_predictions.npz，依 pairs_index.csv 排列，末维为真实差、普通记忆读出、按源配置查表、查表加残差。每行的 48 个样本先列左面 24 项，再列右面 24 项。两个面内皆为质量升序，动力档位按 low、medium、high、max。表面对等权结果见 pairs_summary.csv。order_error 为按真实差距加权的错序率，order_acc 为未加权的准确率。前者和后者相加不必等于一。mse_ratio 为十对比值的均值，pooled_mse_ratio 以均方误差总和作比。
- robust.md、src/robust.py、diagnostic*.csv 是事后诊断。diagnostic.csv 中 benefit_rate 是正确配对相对换面降低损失的频率，harm_rate 为升高的频率。金额 saved 和 lost 都对全部行平均。omit_surface 只去掉含该表面的评价对，训练不变。diagnostic_mse.csv 的事后系数不可用于部署。
- 源内读出用 1 的岭项，双观测用 2。源内交叉拟合按整面隔离标签。外层测试面全程不参与拟合。未将重复使用的来源当作独立表面。主任务预先在已有数据的开发方案中固定，不等同于新资料盲测。

## 整套计算

复制 docs、src、data 及 sbatch 脚本到独立的 Slurm 工作目录。新建空的 logs、results。启动脚本指定了原集群分区、节点和 预先激活的 Python 路径。换环境时保留原档，在副本记录路径变更并同步更新对应清单。不要改写原输入。每项完成再运行下一项。

```bash
set -e
for job in test policy network readout verify double pairscore checkpair robust
do
  sbatch --wait "$job.sbatch"
done
```

仅 network 与 double 请求一张 H100。未打包服务器保留的分折 .pt 权重，计算节点的重载校验和重建步骤见 src/verify.py、src/checkpair.py、logs/82657.out 和 logs/82660.out。用已有包验算汇总无需这些权重。算法在不同硬件重复训练可能有数值偏差。要核对原始字节请以包内日志为准。
