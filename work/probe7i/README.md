# 07I 复算说明

将压缩包解开，保持 07i 下 outputs 与 work 的相对位置不变。进入 work/probe7i。已测环境为 Windows 本机 CPU，Python 3.12.16，NumPy 2.3.5。重用物体仿真表，无需重做物理仿真、联网、访问服务器或使用 GPU。固定 BLAS 与 OpenMP 单线程。请保留 Python 断言。

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
python -B src/repeat.py
python -B src/ledger9.py
python -B src/audit9.py
python -B src/duration9.py --verify
python -B src/spread.py --verify
python -B src/view.py --verify
node src/verify.js
```

- repeat 在临时目录只带入 results/bank.csv 和 results/frozen.csv，依次运行 fork9、loop9、recovery9、score9，比较 12 张计算表的 SHA-256。不同浮点环境或行尾转换可能导致字节不同。直接生成脚本有独占写保护，不要在已有结果目录重复运行。ledger9 用标量和分组计算对账，audit9 检查时间顺序、遮挡、旧策略及两套模拟路径。
- duration9 独立抽新序列并逐项比较 diagnostics 下 3 张表。含 0 到 40 步的相同经历核验还在内存中进行，不存储 4 个世界的完整逐步张量。无参数调用仅适用于空白 diagnostics 目录。spread 对 duration.csv 逐项独立复核并在 diagnostics/spread.csv 给出个体方向及去掉任一批后的均值范围。绝对差值不超过 1e-10 计持平。view 从 recovery.csv、duration_paired.csv 和 docs/view.html 重建页面并在验证模式下比较字节。Node 只用于可选的离线脚本测试，不启动浏览器。
- 首次 ledger9 校验脚本将形如 1.0 的字符串直接解析为整数，退出。改为先读浮点数再转整数，原输出表和策略未修改。两次记录在 logs/ledger.txt 与 logs/ledger2.txt。spread 首次核对同样将通道 0.0 当作整数字符串读取，修正后通过，两次记录在 logs/spread.txt 和 logs/spread2.txt。
- docs/plan.md 在主实验前记录。docs/contrast.md 在读测试结果前补充。docs/duration.md 在看到主结果后另立假设。均为本地记录。其他代码依赖以相对路径从 work/probe6 至 work/probe7h 的必要模块导入。SHA256SUMS 路径相对解包后的 07i 目录。

## 表和单位

- results/train、models、test、predictions 分别给训练窗口、线性预测系数、测试窗口及其预测。local 与 local_paired 分组按完整窗口计。series 是每条经历每种策略一行，summary 是环境加权均值，paired 的普通行 diff 为 ref 减 policy。loss 是每步总损失，fee 是其中收费，regret 是所选物体比更优候选多出的损失。first9、decision9、authorized、paid、natural、no_pair、discard 分别是第一笔、到达第 33 步、许可、额外付费、已有路径验证、到结束仍缺验证、实际撤销的次数。
- paired_worlds 是 512 组经历各自四种后续环境，recovery 和 recovery_paired 给对应统计量。instant 在窗口第 0 步即恢复，第一笔可能改变。jitter 与 relapse 恢复步相同，后者只恢复 32 步。duration.csv 的恢复一律从第 33 步开始，duration_summary、duration_paired 为追加检验。
- 局部与受控实验报告 128 步累计值。gain 为 wait_discord 减 offer_discord，正数支持开放额外一次复核。gain_keep 是始终保留时的同一差值，interaction 为 gain 减 gain_keep。front 计至 +40 含当步，tail 计 +41 至 +127。equal_fee 只抵销第二笔直接费用，保留之后行为改变带来的全部费用差。表内空格表示不适用。所有重抽都保持同一序列不同策略和条件之间的配对。
