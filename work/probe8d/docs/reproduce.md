# 08D　离线核验和复算

## 资料

Ahalya Prabhakar, Aude Billard, Dominic Reber (2021), [Multimodal Sensory Learning for Object Manipulation](https://zenodo.org/records/6372438)，[DOI](https://doi.org/10.5281/zenodo.6372438)，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 使用。保留原始采集分组、试次文件名与出处。衍生版只按记录标记取样和转为 float32，不带音频。代码没有将来源作者列为本研究参与者。原始元数据见 zenodo.json。采样处理和识别局限见 protocol.md。

## 不需服务器即可查分

在解压后的根目录运行。Python 3.11、NumPy 1.26.4。若多核 BLAS 启动开销大，可设置 OPENBLAS_NUM_THREADS 和 MKL_NUM_THREADS 为 1。

```
python -B src/audit.py
python -B src/view.py results/local.html
```

audit.py 独立计算后半关节目标，按所有测试查询对两组候选的排序计算命中率，用 SVD 重算岭回归。不会训练模型或对原档发起联网请求。打开 local.html 切换两项任务或展开每个动作方向。可在 SHA256SUMS 所在目录执行 sha256sum -c SHA256SUMS。打包时会验证所有条目。

## 数据结构

data/real.npz 内有 300 组。按清单 id 读取 index0、value0、joint0、offset0 等。前两者为 144×2944 触觉数组展平后的非零索引与值，其余元素为零。joint 为 144×3×7，第二维依次为 pos、vel、effort。offset 为 2×144，触觉及关节最近收包时刻减请求时刻，单位秒。帧 0–15 在动作前，16–79 为输入，80–143 为反馈。trial 和文件名不进编码器。trials.csv 的 touch_sha 对恢复后的触觉数组以 C 序小端 float32 全量字节计算。

results/memory.npz 的模型键为 方法_折号_种子，简单方法固定种子标志 0。行顺序与清单相同。keep_折号 记录源训练激活通道。results/detail.csv 的 action 为查询动作，0 表示上下晃动，1 表示旋转。acc 为另一动作上的同类检索，norm 是同动作后半 effort 波动的外推均方误差除以训练目标总体方差，mae 为该目标的绝对误差均值。每种子每方向各一行。time_check 的 clock_separation 只用于混杂诊断。决策用 gates.csv，资格见事前方案。intervene.csv 为仅改查询的附加反例。

## 重新训练或提取

复制代码和资料到新的私有工作目录，另建空 results 和 logs。保留 data/real.npz、data/trials.csv、docs 和 src 即可重训。登录节点只做提交与文件管理。训练在调度的计算节点完成，依次运行 train.py、score.py、intervene.py，后两者依赖前者写完。train.sbatch 一次申请一张 H100 并依次训练与读出，intervene.sbatch 只需 CPU。按所在集群配置环境与节点。若更改 sbatch 文件，请在新工作目录先执行 src/manifest.py 生成新的 docs/checks.sha256 并说明差异。训练使用 PyTorch 2.7.1+cu128，cuDNN deterministic，三种子，不能假设不同硬件或版本逐位一致。训练权重不打入证据包。intervene.py 依赖重新训练的权重，或本研究服务器保存的 fold0.pt 到 fold9.pt。

若要从发布档开始复算，在另一个空目录复制 src 和 docs 的说明，建空 data 目录，先运行 src/download.py 后运行 src/extract.py。下载器带断点续传，合计 795,903,546 字节。完整归档经 MD5 及 SHA-256 校验，提取时复核各包 CRC。无需下载 numbered 版本。用于开发的小范围预览文件不参与全量复算。Windows 和 Linux 的文本换行或 NumPy 压缩版本可能导致文件层面散列不同。可逐 trial 核对 touch_sha、时间偏差与 joint 值。只在新目录跑，已有输出受防覆盖保护。
