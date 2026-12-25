# 07J　记忆、变化速度与成对复查

解开压缩包，保留 07j/outputs 与 07j/work 的相对目录。在 07j/work/probe7j 下运行。实测 Windows、Python 3.12.16、NumPy 2.3.5，CPU 单线程。保留 Python 的断言，计算不依赖网络、GPU 或外部模型。输入为 results/bank.csv 和 results/frozen.csv，分别为物理采样表和旧控制器门槛，复算无需启动仿真器。

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python -B src/worlds.py --verify
python -B src/evaluate.py --verify
python -B src/audit.py
python -B src/order.py --verify
python -B src/pairs.py --verify
python -B src/doubt.py --verify
python -B src/combine.py --verify
python -B src/check.py
python -B src/view.py --verify
node src/check_view.js
```

- 验证模式把计算结果在内存中逐字节对照。换版本或自动转换换行可能改变字节。直接生成只允许在另一份新目录使用，保留两张输入表、空 diagnostics 与依赖目录，依次运行相同脚本但去掉 --verify。初次生成 HTML 时 outputs 下不可已有同名页面。网页是纯离线展示，只有最后一步测试用到 Node。SHA256SUMS 相对解包后的 07j 目录。
- docs/plan.md 为主实验设计。docs/order.md 是读到主结果前加的反证，先冻结受控假设。docs/pairs.md、docs/doubt.md 分别是读到主结果、排列结果后的新设计。docs/combine.md 是前四项完成后另立的组合检验。均为本地研究记录，不属于公开预注册。
- src/learning.py 包含滤波、任务与复查，worlds.py 负责生成环境、运行和评分。results/series、forecasts 各按环境、策略、重复号记录。summary、contrasts 报整段行动，predict、tests 报同一证据的预测。每条序列 3072 步。配对表 diff 对普通损失和误差取 ref 减 policy，正数有利于 policy。right 是快慢方向准确率，比较反向取差，正数同样有利于 policy。trim 去掉同一物理带合成差两端各 floor(5% × n) 项。空字段表示不适用。
- diagnostics/order* 为过去顺序、未来速度和保留或均分的 2×2×2 试验，序号为 256 条物理带。未来 384 步单独计费，过去两种排列费用严格相同。keep_match 是权重保留时错配减匹配的损失，reset_match 是一次均分后的同一差值，interaction 是两差之差。keep_on_match 和 keep_on_switch 各自以均分减保留计算。
- diagnostics/burst* 为新序列上的成对研究。burst_anchor 每行记录首笔次数、第二笔次数、成功推迟数，以及两个计划实际等待步数之和。burst_pred 中 shared_ 开头的预测器接收 memory 的实际观测流，其余按各自经历预测。顺序控制按同一策略计划安排首笔，本身不能替代独立在线策略。
- diagnostics/doubt* 是另取序列的自动撤销速度证据实验。own 为自主，extra 为人为增加共同付费验证。ff、fs、sf、ss 各自第一个字母为之前的速度，第二个为之后的速度，f 快、s 慢。report 是全程至少一次撤销，response 是潜在分界后至少一次，before 是分界前至少一次。只有 alarm 会产生此标记，不能把同名字段与主实验中“认为在反复变化”混用。
- diagnostics/combine* 在新物理带上将成对触发和速度证据处理交叉。策略名中 own 和 pair 分别是按单笔价值复查与成对复查，memory、alarm、clip、recent、equal 分别是保留、峰值回撤、赔率限幅、慢衰减、每步均分。after 是各序列以各自分界后步数为分母的均值，交互为成对策略内衰减节省减去单笔策略内衰减节省。每条受控序列都读不到分界位置。
