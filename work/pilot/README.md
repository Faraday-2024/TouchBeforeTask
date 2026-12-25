# 一次摇晃，两种问题

本包包含本次探索性复算的脚本与结果。数据出处为 [Tatiya 等，2022](https://arxiv.org/abs/2209.06890) 和 [作者的公开特征](https://github.com/gtatiya/Implicit-Knowledge-Transfer/tree/612cbf9dad6e67627e5596c6242993fdd9ef8fde)。原始特征没有重新分发。只分析预先计算好的数值特征，不播放录音。

## 运行

本次使用 Python 3.12.16、NumPy 2.3.5。除 NumPy 2.x 外只需 Python 标准库。解压后在本目录运行，三个命令分别产生新的输出，保留包中的参考结果。

```sh
python shake_memory.py --out check/default
python shake_memory.py --penalty 0.01 --out check/weak
python shake_memory.py --penalty 1.0 --out check/strong
```

首次运行需要从 GitHub 下载约 8.3 MB 的四个固定版本数据文件，会缓存在当前目录 data 下。若本地已有这些文件，可以通过 --cache 指定包含 data 子目录的路径。脚本检查 SHA-256，并限制可解码类型。原仓库若改变路径，请使用上述固定提交。平台间浮点运算可能略有差异。

## 输出

- default 为默认惩罚 0.1，weak 为 0.01，strong 为 1。主编码器和线性读出器使用同一惩罚系数。核分类器本身固定使用 0.01，核宽依据训练距离中位数设置。
- scores.csv 给出线性分类器结果。split 是留出分组字段。color 为主分析，content 表示留出整类内容物后估重，weight 表示留出整档重量后认内容物。trial0_pct 单看每个物体第 0 条记录。predictions.csv 给出逐条结果。
- diagnostics.csv 的 predictive_r2 用训练折标准化的全特征预测另一组重复观测的均值。具体做法是用压缩记录重新拟合线性岭回归，预测同一物体其余四次记录的均值。汇总留出误差后，用 1 减去总平方误差与训练折均值基准的误差之比。它可以为负。rgb_hist 在整组颜色留出时会严重外推，不能代表一般视觉能力。rbf 为高斯核分类，ordered 为线性估计克数后按 75 和 125 克切分。列名中的 0 表示只评估 trial 0。没有定义的跨组任务留空。
- contrasts.csv 是线性分类法之间按物体配对的准确率差，单位为百分点。以固定的折外预测进行 10,000 次物体级配对自助重采样。
- retry.csv 为复测规则比较。all_pairs 对每件物体的 20 个不同有序配对平均，trial0_to_1 只看第 0 次到第 1 次。每批 18 件，允许 4 件复测。random_pct 是随机分配的精确期望。delta_pp 为优先复测低把握样本相对随机分配的差。fixed_per90 和 spoiled_per90 是每 90 件中改对和改错的平均数量。retry_pairs.csv 的 hit2 是假如复测后的正确性，selected 表示是否实际被所评估的规则选中。批次排序决策仅使用初测预测。此处仅为离线回放。
- 置信区间没有重新训练模型或重新分配名额，只是条件性描述。记录之间有依赖，不能将所有配对作为独立样本。

## 方法名

每个机器人单独训练。full 为摇晃时的音频、关节用力与末端力。mechanical 为后两者。rgb_hist 为另一个观察阶段记录的粗粒度颜色直方图。PCA 保留训练集最大方差方向。repeat 通过降秩岭回归预测同物体的其他试次，shuffle 在训练时把目标按物体随机重排一次。split 将声音和机械信号拆成两个预测目标，例如 split4a3m 为 4 个声音方向加 3 个机械方向，两个编码器均可看完整输入。weight_only、content_only、joint 分别用重量、内容或两种标签共同监督编码器。数字表示记录的实数维数，未比较比特率。所有属性读出器使用训练标签。
