# 第二阶段复算包

从 [Tatiya 等的公开仓库](https://github.com/gtatiya/Implicit-Knowledge-Transfer/tree/612cbf9dad6e67627e5596c6242993fdd9ef8fde)读取两台机器人离散化的数值特征。论文链接见[原始数据说明](https://arxiv.org/abs/2209.06890)。未运行仓库代码。无须 GPU。报告在 report.md。

## 复算

本次用 Python 3.12.16 和 NumPy 2.3.5。进入解压后的目录，在已装 NumPy 2.x 的环境中按顺序运行下列命令。首次下载四个数据文件约 8.3 MB，校验 SHA-256 后在 data 文件夹下缓存。若已有上一轮运行数据，给每条命令增加 --cache 和包含 data 子目录的路径。脚本缺数据时才访问上游。

```sh
python study.py --out check
python audit.py --out check
python budget.py --out check
python timing.py --out check
python verify.py --out check
```

results/ 下为本次数据，check/ 是你的复算副本。数字因数值库、特征向量符号、分位点和浮点平手可能略有差别。不要用 -O 运行，验证时需保留断言。manifest.json 记录本包中其他文件的字节数和 SHA-256。

## 索引

- analysis_plan.md 在跑出本轮主表前固定。文件哈希 62232101b3055a53627c9fe0c17586bd430229af407b71f5ce46287096f4824c。它不证明独立时间戳或外部预注册。
- scores.csv 是主分析。取 split=combo、reg=0.1、reader=linear、trial=0。repeat7、cross7 分别预测重复摇晃和四种其他动作。cross47 表示每种动作改为只用一个互异试次并输出 7 维，cross4 则是四动作平均目标压到 4 维。pca7 是 PCA。matched7 利用下游目标动作训练编码，label7 使用属性标签，shuffle7 打乱跨动作训练对象，full 为全部摇晃输入。weight_known 等为给真实属性的额外对照。no_goal 只按与训练均值的差距选择。rbf 是核读出，risk 额外预测二阶矩。split_half 为分半复测一致性。contrasts.csv 包括固定模型下去除一种测试颜色或一折后的范围，未重新训练。pairs.csv 为逐对统计。queries.csv 为主设定四种方法下的逐参考物有向差，左减右，正数表示右边更近。
- audit.csv 检查信号来源和分半一致性。all、equal、different 分别表示全部、等重与不同重量的候选对。one_mean 和 one_min 是摇晃声音的单个均值和最小值，hold_mean 取持握声均值。drop-centered 在标准化前先减去每条掉落特征的整体均值。split 轮换初次观测，对余下四次的所有互补二分法评分。audit_pairs.csv 可重算。
- budget.csv 中 one、two 为从联合输入学得的头 1 或 2 个方向，balanced 对声音和机械信号分别拟合首个方向后均分位数，audio、mech 为只写一个通道，a2_m6 等表示位数分配。swap_audio、swap_mech 在 4+4 位方案中交换候选的一半代码。这里使用分位数量化，study.py 和 audit.py 使用幅度截断量化。bits 描述有效表示容量，低于 8 位的编号保存在一个字节，未做跨物体位打包。codes.csv 为 4+4 位方案的实际字节，budget_pairs.csv 为逐对统计。
- timing.csv 比较 early、late 和 half。early 只预知任务类型，late 预先学习两项任务共享的分配，half 固定均分。inner.csv 为各外层折内的分配选择证据。conflicts.csv 对相同参考物、相同候选但两个任务实测最优相反的情形计算 both_correct / conflicts，先汇总各折各试次的分子与分母。equal 是 all 的子集，不能相加。统计为半分平手期望，both_correct 可非整数。examples.csv 只含五轮均反向且全部选对的精选例子，用于定位，不能估计总体表现。
- case_values.csv 是蓝色 150 克骰子与蓝色 150 克意面这一对容器，在全部同色训练模板上逐一回放的距离，包含失败结果。checks.json 为 verify.py 的运行记录。
- 正确率和代价降幅的单位为百分比。saved_pct 等于 100 × (1 − 总代价 / 随机选择的总期望代价)。不要对折或试次的百分比直接取均值。少数组合可能因有向差极小而受浮点影响。minority_pct 统计各候选对中较少获选的一方占模板查询的比例。对冲突任务有兴趣请直接用 conflicts.csv。

## 范围

同一批物体的重复记录做离线决策，不同平台独立拟合。没有真实的闭环操作或实验室验证。训练模板不来自测试物体，编码器和解码器已由历史训练物体拟合，单条写入指测试时的观察次数。
