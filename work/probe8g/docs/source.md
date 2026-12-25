# 来源、处理和数据含义

资料引用 Michele Rocca、Sheldon Andrews、Kenny Erleben、Hang Yin (2025)，[Suction-based Gripping and Sealing Data under Dynamic Robot Motions](https://zenodo.org/records/17572045)，[DOI](https://doi.org/10.5281/zenodo.17572045)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本研究重采样并分析数据，原作者没有参与本轮建模。元数据原文 z17572045.json。

原始公开 ZIP 为 fera_piab.zip，共 2,304,888,777 字节。利用中央目录索引 fera_index.csv，只下载主集合中的 480 个 NPY 压缩成员。取自表面 3D-print-rough、3D-print-smooth、cardboard、foam、plastic-film。排除的五类表面没有完整的动作、重量、档位交叉。抽取器逐条核对档名、长度和 CRC，不声称整档 MD5 验证。按公开文件名对齐水平、竖直、圆周、星形运动。重量为 228、395、502、725、852、1017 克，档位为 low、medium、high、max。相同三个条件只能说明同一标称配置，无法证明是同一时刻、同次装夹或真实可干预的反事实。

每条源 NPY 是对象型序列化存储。仅读取 pickletools 给出的纯数值字节与字段描述。核验 little-endian float64、行优先、各列形状和时间标记。没有运行下载代码、读取 HTML 的脚本或打开 pickle 反序列化。data/trials.csv 每行对应 data/real.npz 的一个样本。wrench 是 480×128×6，suction 和 index 各为 480×128。index 从 0 起计，记录被选行号。源记录前后各略去 floor(5%行数)，在余下区间均匀取最近行，固定 128 个观测。T 与测量行数的偏差逐条记录，按传感器行序处理，不推断采样频率。只用 action 和 surface 做切分和报告，其他条件字段只做排序对齐和质检。主要变量为 raw_wrench 前三列的向量长度，未推断测量单位。测量原始通道与其派生的幅值、时段均值和峰值在报告中区分。

训练与测试均按记录总长度离线切分。不同运动持续时长、停留、采样间隔、重置或掉落等都可能影响传感器和决策。峰值是抽样时刻上的可计算标签，既不保证等于完整记录上的最大值，也不能直接解释为实际安全收益。
