# 07F 复算与审计

在 Windows 本机用 Python 3.12.16、NumPy 2.3.5 运行。仅使用单个 CPU 线程，顺序执行各实验。无需联网、浏览器、GPU 或重新运行物理引擎。复算包的工作目录是 07f/work/probe7f，须保留相邻 probe6、probe7、probe7b、probe7c、probe7d、probe7e 目录结构。只读依赖已附在包中。每次运行时从当前目录的 results 读取输入。

## 复算

以下 PowerShell 命令的第一行用于定位本机解释器，也可以用装有相同 NumPy 的 Python 路径。复算需要数分钟。所有子步骤串行运行。

~~~powershell
$py=Join-Path (Get-Item (Split-Path (Get-Command pdfinfo.exe).Source)).Parent.Parent.Parent.Parent.FullName 'python\python.exe'
& $py -B src/repeat.py
& $py -B src/decomposition.py --verify
& $py -B src/repair.py --verify
~~~

repeat 把物理记录与历史门槛副本放进新的临时目录，按顺序执行 trial7f.py、stats7f.py、dual.py 和 audit7f.py，不把封存的结果输入计算，重建后逐字节比较。同一平台与数值库版本有利于复现浮点文本。若希望把新结果留在单独的目录，只需在该目录下建立 results，复制下列两份输入，用上述四个脚本的绝对路径依次运行。再用相同方式运行 src/decomposition.py 与 src/repair.py，新生成时不加 --verify。直接运行生成脚本会写新结果文件。

- results/bank.csv 是同一批 MuJoCo 物理记录。旧加载函数校验 SHA-256、拆分训练、验证和测试库，样本数依次为 576、576、1024。
- results/frozen.csv 是 07D 验证门槛副本。沿用 gate 列 0.9628810111390504，只对需要旧启动规则的方法生效，未用 07F 测试数据调门槛。
- docs/plan.md 是本地主设计。docs/contrast.md 是读到 Gemini 回件后补充的反证，在读取主结果之前写下。两者均非公开预注册。

## 程序

src/policy.py 从历史后验生成正常、反向和无关联三种成分的权重，计算四种测量与不测的期望代价，按真实所购读数选物。每个策略保留自己的反馈历史。src/trial7f.py 负责环境、计费和在 grid 相同历史上作单步计算。src/stats7f.py 按完整序列配对统计。src/dual.py 在新序列上补充两种简化或破坏权重含义的干预，交叉计算两种宿主历史上的单步任务代价。src/audit7f.py 独立枚举各解释直接给出的条件预测，检查读取范围、未来输入、跨实现一致性和旧控制器复现。

## 策略与信息边界

- old 为四解释控制器，value 为六解释达到反转门槛后全幅反用，sparse 仅在怀疑时每 48 步至多额外购买一次。grid 达到旧反转门槛后用条件强度，early 则用怀疑某路失效或反转的合计概率提早介入。
- joint 对十二种状态的预测代价加权。map 仅使用其中后验最高的单个状态。three 用正常权重减反转权重，超过 0.5 正用，低于 −0.5 反用，居中停用。ends 在六状态滤波器上做预测加权。quiet 取消 joint 的额外增购，仍可按 06 的原规则在选定后复查。
- scalar 保留有符号强度，正时只用正常预测偏离，负时只用反向偏离，仍依赖十二状态后验。swap 只在作决定时保留后验最高状态并将每路其他强度档的概率反序，对后验学习本身不做置换。每路总异常概率和后验熵保持不变。
- 主方法和简化方法除特别指明外都沿用 07D 按预计减损增购的规则。任务测量决定会改变随后有机会检查的物体，因此不能默认实际购买次数相同。控制器不知道真实反转强度、起止时刻或另一物体的真实代价。单步比较由模拟环境在策略定下购买后提供相应潜在读数，只在评分中使用，不能当作另一策略真正会积累的历史。

## 数据字典

- 主序列种子 811309，时间外推 813137，每个条件 64 条。附加干预 817331，每个条件 48 条。每条 3072 步，主事件长 768 步。主检验重抽种子 811941，附加检验重抽种子 817705，各 20,000 次。不同条件共享外部随机性，先在同一 rep 内等权平均，再重抽序号。
- s 表示滑动，p 表示按压。r40_s 表示滑动有 40% 的读数来自当前物体且反转，另外 60% 来自同初始记忆的独立供体后再反转。r0 为无关联，r100 为完整反转。stable 全正常，mix 为各路独立失效和反馈噪声的已知混合环境，plus、minus 为加入正负 0.6 偏置。brief 为 128 步完整反转。fade 先完整反转 256 步，然后反向联系逐渐减弱 512 步，最后突然恢复正常。
- 主表 primary 为 40%、60%、80% 乘两种通道的六个条件。附加表 primary 只有 40%、80% 乘两种通道的四个条件。known 合并正常、已知混合和两路无关联，bias 单列正负偏置。independent 为两路无关联，full 为两路完整反转。
- results/series.csv 是主实验每条序列的结果，summary.csv 为汇总，paired.csv 为 ref 减 joint 的配对差，loss 的正值有利于 joint。regret 为选中物体比实际更优候选多花的代价，fee 为所有接触费，loss 为两者之和，按整条序列的步数平均。task、review、buy 是任务测量、原有复查和额外增购的次数。stage_loss 和 post_loss 分别是事件内与恢复后 384 步的每步平均损失。stable 和 mix 无单一事件，其分段损失填 0，不参与事件比较。
- reverse 是方向判据标记的反向使用步数。altered 还要求在该次已购读数下，选择与同一购买后按正常关系选择的物体不同。wrong 包含错误通道和恢复以后仍反向使用的情形。any_reverse、altered_any、any_wrong、wrong_choice 等在主汇总表中都是符合条件的序列个数，分母为 pairs 乘 conditions。同一序号内的条件不可视作独立。时间从 0 开始，onset 为 −1 表示没有指定单一事件，first 为 3072 表示从未发生反向任务测量。before_steps 以对照 grid 首次进入反向应对为界，before_reverse 是在该边界前本策略自行闭环时的反用次数。changes 为购买动作或物体选择与 grid 不同的步数。
- shadow.csv、shadow_summary.csv、shadow_paired.csv 记录以 grid 的已见历史为输入的单步反事实比较。saving 是 grid 当下任务损失减候选方法，before_gain 和 after_gain 的分母都是总步数，二者相加等于 saving。事件分项则除以各自时间长度。配对表以 ref 的损失减 joint 为正方向，均不含选物以后可能产生的复查费用。
- dual_series.csv、dual_summary.csv、dual_paired.csv 是独立追加检验。joint_one 与 ends_one 分别用相应控制器产生的历史，分为选择代价 raw 和任务费 fee，双向比较仍不含未来影响。loss、fee 是各策略各自闭环且包含全部费用的结果。wrong_per_reverse 为错误反用次数除以全部反用次数，excess_per_wrong 为仅在误用步上相对直接按初始均值选物的额外即时损失，分母为零时留空。wrong_cost 用整条序列长度归一化，保留正负号。ordinary_on_rev 是受影响通道已测但未被判作反向使用的步数，绝非自动判作选错。

## 看到主结果后追加

主实验结果与双向复核的九张计算表由 repeat 重建。事后追加的五张表输出到 diagnostics，由上方后两条核验命令重算。生成追加表时要求该目录没有同名文件，避免覆盖已有结果。表格与事前设计分开保存。

- docs/decomposition.md 给出代数恒等式，src/decomposition.py 按相同配对单位核算。diagnostics/decomposition.csv 有 same_history、changed_history、review_fee、net 四项以及事后 grid_minus_map 对照。前三项之和为第四项，正值表示对应部分有利于 joint。identity.csv 分别检验没有目标通道配对时的联合似然最大差和单独拿到读数时的边缘概率最大差。paired_tv 是目标通道与反馈配对后，正常与该档故障下联合分布的总变差距离。
- docs/repair.md 在看过主表后、收取双向实验的评分之前写下。src/repair.py 以 818523 为新种子，每条件 64 条，复核重抽种子 818957。diagnostics/repair_series.csv、repair_summary.csv、repair_paired.csv 为逐序列数据、汇总和配对差。dispute 仅在正常情况下本应买某一路、加权方案恰好不买该路时，才可能在选定后补证。clock 等连续 64 步无直接验证再考虑。once 只补第一笔，withheld 按 joint 正常执行，同一时点多扣一笔但不给读数。所有干预均不使用实际隐藏标签。对照从未触发时保留原轨迹。
- add 是原 07F 之外的这次干预所加的次数，buy 仍为原始的按价值增购。stale 是至少一路已连续超过 128 步没有直接验证的步数。longest 是任一路的最大连续缺证步数。first、triggered、channel、eligible 均相对 once 的触发定义。again 与 next_loss 仅比较 once 和 withheld，在第一次增购后仍有完整 128 步的序列内，计算随后该路再次获得直接验证的次数与平均每步损失。逐序列表中 eligible=0 的两个窗口字段不能用于归纳，汇总已排除。配对差均为 ref 减 policy，故 again 为负表示给出真实读数后再验证次数更多。
