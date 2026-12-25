# 07H　复算指南与数据字典

在 Windows 本机使用 Python 3.12.16、NumPy 2.3.5 和单个 CPU 线程，所有主试验和追加试验顺序完成。无须联网、GPU、重新运行物理引擎或登录任何账号。解压后进入 07h/work/probe7h。相邻目录保存了只读依赖，勿单独移走本目录。以下命令假定 python 可启动相应环境。

## 重跑

~~~powershell
python -B src/audit8.py
python -B src/repeat.py
python -B src/twins.py --verify
python -B src/expiry.py --verify
python -B src/reconsider.py --verify
python -B src/conditional.py --verify
python -B src/ledger.py
python -B src/view.py --verify
~~~

全部执行约需十分钟，实际时长与机器有关。另可用已安装的 Node.js 执行 node src/check_view.js，以内存中的简化控件检查交互图的计算、按钮和滑块范围。无需 Node 即可打开 HTML。输入只有 results/bank.csv 和 results/frozen.csv。前者为旧 MuJoCo 数据库，加载时核对 SHA-256，训练、验证、测试物体数为 576、576、1024。后者为保守阈值方案的冻结参数副本。原物理模型来自训练物体。新增回归用验证物体库抽取的独立经历拟合。全部测试都换用测试物体库，仍与早期研究共享同一套物理来源。

- repeat.py 在本目录下建立临时工作目录，仅复制两个输入，顺序调用 trial8.py 和 score8.py，重算主试验及其分析表，按文件摘要逐一比较。三项带 --verify 的追加实验重新生成计算表并逐字节比对。twins.py 还读取经过复算的 models.csv，使用冻结系数作分支前预测。不同平台或数值库的舍入差异可能影响浮点文本的逐字节一致性。
- 如需另外保存新的计算表，在独立工作目录中建 results，复制两个输入，用脚本的绝对路径依次运行 trial8.py、score8.py、twins.py、expiry.py、reconsider.py，不加 --verify。生成器要求其主输出文件尚不存在。view.py 依赖当前目录的 docs/view.html 和 diagnostics/twins_summary.csv，写出相对当前目录的 ../../outputs/07h-interactive.html。已有页面用 --verify 检查。
- docs/plan.md 为事前设计，docs/contrast.md 为收到 Gemini 的独立建议后、读取结果前增加的同次数分配等对照。docs/twins.md、docs/expiry.md、docs/reconsider.md 都是在看到上一项结果后、读取相应新批次之前写的追加设计，结论分别报告。文档均为本地时间记录，未公开预注册。
- 首次主运行在恢复旧复查器的 previous 标志时中止，修复后重新运行。第三项追加的首次运行中，读数函数有一处多传了一个参数，未生成结果表，删除该多余参数后重跑。两次失败日志为 logs/trial.txt 和 logs/reconsider.txt。成功日志分别为 logs/experiment.txt 和 logs/reconsider-ok.txt，修正均未改变设计与样本。

## 控制器与共用经历

src/agent8.py 在普通任务选定物体、结果尚未揭晓时考察检查机会。首先检查 07G 的空闲和分歧条件，再考虑当前是否处于上一次决定的 128 步窗口内。当前任务与原复查始终有权先使用传感器。训练和诊断用的 random 每次在 skip、now、later 三选一。skip 在 128 步内没有新增检查，now 立即追加，later 从 +33 步开始在同路择机追加一次。延后时要求所选物体仍可复查且训练鉴别力属于前两类，不要求再次出现分歧。每个窗口到 +127 步结束。控制器不知道是否临近实验末尾。

src/trial8.py 在每个完整随机窗口开头保存决策前的四状态、六状态与十二状态信念。评分者使用相同外部物体与潜在读数重建三条后续路径。三者都从同一个已完成的任务选择开始。只有实际购买的读数和选中的结果进入各自的控制器。每个窗口内随机抽中的那个动作逐步与原始行为及费用核对。未完整的窗口不作训练或局部分析，但整条试验照常计费。三分支标签来自模拟器，尚未证明仅靠实际机器单条轨迹就可取得同等质量的训练标签。

训练为 7 个条件 × 48 条，每批每条件 16 条，种子 851201 起每批加 1000。测试为 11 个条件 × 40 条，每批每条件 8 条，种子 861401 起每批加 1000。每条长 3072 步。primary 为 stable（全程正常）、temp（无关 768 步后恢复）、perm（失效至结束）、r100（完整反转 768 步），后三类各含滑动 s 和按压 p 两路。主组七条件等权。shift 为两次各 384 步失效的 twice 与 60% 反向的 r60，各两路。null 为主组中从未反转的五种条件。restore 合并 temp 与 twice。故障强度及时间只用于环境和计分。各条件采用不同的物体序列，策略之间共享外部随机数。

## 观测和拟合

results/train.csv 与 test.csv 每行是一个完整窗口。case、rep、at 分别为世界类型、该条件内序号与决策时刻，均不作特征。channel 为补查通道，0 滑动、1 按压。action 的 0、1、2 表示随机策略实际执行 skip、now、later。先前行动不会在同一行重做。

- SHORT 为通道、prior_checks（上次日常配对后额外检查的次数取 log(1+x)）、first（次数为零）、pair_age 和 task_age（距离最近任意同路验证、最近同路日常配对的已过步数取 log(1+x)）、task_rate（日常配对指示量每步按 1/32 更新的指数平均）。初始次数和年龄为零。
- FULL 增加已选物体的初始码指示量 c0 至 c2，c3 是参照。normal 为该路正常关系的概率，reverse 为各档反向概率乘强度后求和，uncorrelated 是剩余权重。noise 是反馈噪声状态的概率。其余为有符号系数的绝对值与平方、正常和无关权重的平方、各权重乘按压通道标志。
- return64 是不额外付费时随后第 1 至 64 步能否由日常任务取得同路同物体结果配对。lag 为首次取得的步数，超出 127 步记 128。gain_now 与 gain_later 分别是 skip 的总损失减相应分支总损失。cost、fee 是整个窗口的总损失和总测量费，daily 为随后 64 步日常配对次数，changed 为随后 127 步和 skip 相比选不同物体的步数，paid_at 是追加付费的相对时刻，未发生为 −1。
- 两种岭回归都带截距，标准化特征上惩罚 0.03，拟合上述三个目标。若某列标准差小于 1e−9，按 1 缩放。models.csv 是转回原特征尺度后的系数。predictions.csv 是测试随机窗口上的预测，p 与 p_count 为完整与简化模型截断至 [0,1] 的预测，p_constant 为训练均值。now_est 与 later_est 为完整模型的净增益预测。

## 评分

src/score8.py 生成主表。所有成组区间均按完整序列编号重抽 20000 次，同号的不同条件同步抽取，局部分析中同条的所有窗口整体保留。重抽种子 872813。报告百分位区间，未校正多重比较。小分组若有效重抽不足则不作区间解读。物体库与供体池的改变不在区间中。

- calibration.csv 的 Brier 分数即概率的均方误差，越低越好。bin0 至 bin3 对应 [0,.2)、[.2,.5)、[.5,.8)、[.8,1]。分档与局部主结果按窗口平均，所以反复进入检查阶段的环境占比更高。local.csv 的 gain 是相较 skip 每个窗口的总节省，loss 才是每步损失。local_paired.csv 中 Brier 为对手分数减完整模型分数，window 为对手窗口总损失减完整价值法的窗口总损失，skip_minus_now 为立刻查相对不查的净节省。
- shuffle、low_first、high_first 在各环境和通道内部保留 value 的三种计划数。分别按随机置换期望、预测回归概率从低到高和从高到低分配立即名额，其次分配延后名额。相同概率以原行序或其反序分配，另用 ledger.py 求同分随机打破平局的期望。它们只在事后重排固定机会，不能用未知的整批名额在线行动。
- series.csv 每行是一种策略的一整条轨迹，summary.csv 为按序列与条件等权汇总，paired.csv 为对照减 value 的配对差。regret 是所选物体比更优候选多出的代价，fee 为所有触觉费用，loss 为二者之和，按总步数平均。task、review、buy、add 是全程任务测量、原复查、旧增购和新增检查笔数。plan、immediate、delayed 与 incomplete 是采用 128 步窗口的方案启动次数、两种购买计划数与末尾截短数，非窗口策略的相应字段为占位零。
- stale 为任一路连续超过 128 步没有直接配对后累计的步数，ever 和 longest 表示是否出现和最长缺证长度。rev、wrong、mis 分别是反向使用次数、错误反用次数和错误反用且相对相同购买下按正常解释作决定时实际改选的次数。anymis 表示至少发生一次，汇总为序列比例。lag 在整条表中表示真实恢复后再取得一次同路日常配对的等待步数，0 为立即，未发生按 384 计。post 是恢复后前 384 步的平均损失，never 表示窗内仍未配对，twice 取两个恢复窗的平均。无相应时段时逐条表的占位零不进入恢复统计。
- gap 若预测回归概率低于 0.5 就立即查。count 和 value 分别按 SHORT 和 FULL 回归，选取预测净收益最高且大于零的行动，否则跳过。fresh 仅在上次同路日常验证后尚未额外复查时买。joint 为原加权控制器，map 选最大概率的解释，grid 等达到原反向门槛才反用。fixed32、backoff、adapt 分别沿用 07G 的固定等待、每次翻倍和按上次判断变化调间隔，后三种可通过日常配对重置。

## 三项追加试验

各组独立抽 512 条，滑动和按压各 256 条，取持续失效中第一个符合设计的决策点，同一编号形成多份历史相同的后续环境。P 一直无关，R 此刻恢复，L 第 33 步恢复，J 第 1 至 64 步均匀随机选一步恢复。用时刻 0 至 127 步的总损失，含全部费用。分支差异按历史编号配对，不能把复制出的不同环境当作独立样本。每组重抽 20000 次。

- twins.py 对应 diagnostics/twins*.csv。none、early、late、both 是两次均不新增、只查现在、只在第 33 步起择机查、两次都查。pos 是读数与结果更支持恢复的比例。none_minus_early 正值表示立即查有益。confirm 表示第一笔支持恢复才再查，doubt 表示第一笔不支持恢复才再查。检查重排时在通道内保留总数。种子和方案见 docs/twins.md。
- expiry.py 对应 diagnostics/expiry*.csv。keep 保留第一笔，mask 支付同额费用但读数缺失，erase 在第 33 步第一个动作前撤销第一笔对信念的直接作用。影子更新只去掉那次读数，保留当时执行结果和所有后来亲历的行动与信息。before 包含 0 至 32 步，after 包含 33 至 127 步。diff 为 p 减 q。same 指第 1 至 32 步的可见行为与反馈完全相同。方案见 docs/expiry.md。
- reconsider.py 对应 diagnostics/reconsider*.csv。共同获得两笔额外检查结果后才比较留与撤。discord 为第一笔不支持恢复而第二笔支持时才撤。second 为只按第二笔支持恢复，first 为只看第一笔不支持恢复。shuffle 在两路各自内部按相同撤销次数重排。diff 为对照总损失减 discord 总损失。方案见 docs/reconsider.md。

- src/conditional.py 为看过第三项追加后在同一数据上的条件重排分析，不加 --verify 时在空输出路径生成 diagnostics/conditional.csv。channel 只保持通道内的撤销数。preserve_first 还保持第一笔判断，preserve_second 保持第二笔判断。前三行正值表示按两笔分配撤销机会比对应的随机重排更省。余下四行按两笔是否支持正常分组，0 表示不支持，1 表示支持。正数意味着该组撤销比一直保留省。见 docs/conditional.md。

