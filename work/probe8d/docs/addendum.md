# 08D 复核说明

原事前方案封存不变。题录补正如下。Zenodo 元数据 publication_date 为 2021-10-09，记录 created 为 2022-03-22。原方案的 2022 引用记录创建年，正式引用按 2021 年。来源和校验值不变。服务器中原始 reproduce.md 和 view.py 仍保留原版本，证据包以更正题录后的本机版本为准。

追加诊断 local_pairs.md 使用四个留两类折对同一条相邻比较取平均，结果见 pairs.csv、local.csv。事后分析见 near.md 和 correction.md。仅用 probe.py、probe.csv 和 bounds.csv。82609 的 near.py、near.sbatch 和日志仅用于追溯已纠正的截距错误。不要将 near.py 当作复算入口。

独立核验入口分别为 python -B src/audit.py、python -B src/extra.py 与 python -B src/checkprobe.py。extra.py 核对扰动表原样行及相邻组别，checkprobe.py 用独立的按索引求和、两个单列的原始形式岭解复算事后压力探针，并对 13 个远端文件比对 Slurm 日志中的散列。读取权重在计算节点复做，服务器留有 10 个折的编码器参数。复现补充分析时请在新目录使用 pairs.sbatch、probe.sbatch。对齐本机视图请用证据包 src/view.py。
