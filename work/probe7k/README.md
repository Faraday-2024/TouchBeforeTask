# 07K 复算说明

保留解压后的 07k 目录结构，进入 work/probe7k。实测 Windows，Python 3.12.16，NumPy 2.3.5。物理库已离线保存。无需浏览器、服务器或访问模型服务。请保留 Python 检查断言。

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python -B src/continuation.py --verify
python -B src/test11.py --verify
python -B src/stats11.py --verify
python -B src/prefix.py --verify
python -B src/joint11.py --verify
python -B src/check11.py --verify
python -B src/blind.py --verify
python -B src/precision.py --verify
python -B src/totals.py
python -B src/view.py --verify
node src/verify_view.js
```

验证模式逐字节比较内存中的重算结果。其他浮点环境或行尾格式会影响字节。若在新目录完整生成，保留 results/bank.csv 和 results/frozen.csv 两个输入、空的 diagnostics 和 logs 目录，以及所有相对导入模块，去掉 --verify。HTML 生成目标是 outputs/07k-interactive.html。所有写表脚本有独占创建检查。清单 SHA256SUMS 里的路径相对 07k。Node 只用于网页逻辑测试。

## 研究顺序与单位

- docs/plan.md 为主实验设计。docs/prefix.md 在看主结果前增加，docs/joint.md 在读到主结果后、读到前缀检验结果前记录。均为本地设计，非公开预注册。
- results/train、models 为训练窗口和系数。test、predictions、local、local_paired 为新随机路径上的 128 步分支及配对比较。gain 为不买减购买的累计损失。shuffle 是保持每类实际购买次数的随机重排期望减学习决策。outer 与 channel 联合确定高鉴别力的初始码。wide 移动已经批准的第二笔，使用离线计划，保持每个通道和每种初始码的复查次数。
- series、action、action_paired 为每条序列独立行动结果。首笔和第二笔由是否达到条件决定，cheap 是按单笔价值估价，backoff 是前期的间隔翻倍。loss 为每步总损失，regret 加 fee。right 是末 512 步平均后验判断快慢是否正确，report 为曾认为反复切换的概率超过 0.9，anymis 为至少一次误按反向解读并改变选物。zero 为读数在校准表中没有支持的配对次数。-1 或汇总空白表示不适用。
- forecasts、forecast、forecast_paired 只在 score 的观测流上评价各预测器，不能改变行动。logloss 为可评分的直接配对上结果条件负对数似然之和，按自然对数计算。brier 为 32 步后两路失准的概率平方误差之和在序列中的平均。控制器从未收到这个状态标签。同一物理序号下的策略和情形配对重抽。配对表一般取 ref 减 policy，正数表示节省，准确率和识别率改取 policy 减 ref。
- diagnostics/prefix* 的每行对应是否换速这一对。lead 的 32、128、512 从变化时刻起算，含当步，end 表示第 3072 步结束。identical 是全部经历仍相同，unused 是滤波器收到的码、读数和反馈仍相同。upper 和 model_bound 是对应二选一上界。context 是知道生成方式但不知道具体标签的旁观估计，trust 是对衰减模型的信任分数。source 对应列 task、first、second、cheap 分别是任务测量、第一笔、第二笔、单笔估价的复查。fee 为截至该时的累计费用。配对表中的 identical、unused 和损失列取 ref 减 policy，其他取 policy 减 ref。
- diagnostics/motion* 为联合转移实验，access* 为只在评分时改变证据质量的诊断。joint_paired 收纳两种比较。supported 为事后去掉相关策略发生过无校准支持配对的序列，重新计算差异。

- docs/blind.md 为看到相同经历比例后的追加拆解。diagnostics/blind.csv 每一行都包括 256 对，unchanged 为两边的真实状态从未分开，blind 为状态已经分开但经历相同，separated 为经历已经分开。theory 为状态从未分开的理论概率，frac 和区间为 blind 占全部配对的比例。
- docs/precision.md 是理想状态反馈检验后的新增设计。diagnostics/band.csv 为验证物体上的带宽选择，precision、precision_summary、precision_paired 对应新序列上以三种精度解释相同执行结果的逐条记录、均值和配对差。paired 是直接配对次数。Brier 越低越好，accuracy 越高越好，两项差值的正数均代表优于基准。

## 运行记录

首次训练在 30 个特征误写成 29 个的长度断言处退出，修订检查后从头运行。首次统计脚本假定测试接触的每个分箱都能在校准样本里找到，对账时这个假定被实际记录否定。控制器本来就对这类读数不给任何一方加分。保留行为、费用和全部记录，统计时改为单列次数，并在重算时逐项断言两个模型的全部状态在这些分箱的观测似然均为零。见 logs/train.txt、train2.txt、score.txt 和 score2.txt。
