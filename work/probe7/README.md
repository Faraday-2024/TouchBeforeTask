# 第七轮 A 的运行与交接

本机研究目录下的 work/probe7 是当前目录，使用相邻的 ../probe6/src 作为冻结依赖。输入为 results/bank.csv，物理库哈希在 study.py 中核对。控制器直接积分信息增益，未使用近似查表，因而只建立最小的辅助网格。需要 Python 3.10 或以上和 NumPy，主运行使用 Python 3.12 和 NumPy 2.3.5。

- src/study.py 会在输出已经存在时退出，运行中有 results/running.lock。正常完成后保留阈值、逐条分数与 summary.csv。
- src/check.py 不写入结果，可单独重算阈值与事件评分，并删除重放环境中的隐藏标签及真实计分信息再比对轨迹。
- 新种子复算或额外实验请使用独立的新目录。原试验复算时在 work/probe7 下新建一个空子目录，创建其 results 子目录并复制 bank.csv 进去，转到新目录依次运行 python -B ../src/study.py 和 python -B ../src/check.py。脚本按源文件路径导入冻结依赖，按当前工作目录读写结果。

本机 PowerShell 可通过以下方式找到上次可用的 Python，运行时限制为单线程。此处命令用于在 work/probe7 重新检查原始结果。

~~~powershell
$py=Join-Path (Get-Item (Split-Path (Get-Command pdfinfo.exe).Source)).Parent.Parent.Parent.Parent.FullName 'python\python.exe'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
& $py -B src/check.py
~~~

07B 的设计与运行使用新目录，不要覆盖这里的输入与评分。
