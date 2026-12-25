# 数据来源与归档说明

本仓库保留研究过程中的设计、反例和纠错记录。结果按当时的实验结论归档，后轮的限制以对应报告为准。

## 公开记录和使用方式

| 来源 | 使用方式 |
|---|---|
| Lopes 与 Camarinha-Matos，1998，[Robot Execution Failures](https://doi.org/10.24432/C5M89N)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | 机器人执行记录的去重、变换、编码与离线比较。[处理细节](work/probe8a/docs/addendum.md) |
| Prabhakar、Billard、Reber，2021，[Multimodal Sensory Learning for Object Manipulation](https://doi.org/10.5281/zenodo.6372438)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | 08D、08E 的触觉与动作数据。按记录标记抽样，转换为数值数组。未包含原始音频。[协议](work/probe8d/docs/protocol.md) |
| Rocca、Andrews、Erleben、Yin，2025，[Suction-based Gripping and Sealing Data under Dynamic Robot Motions](https://doi.org/10.5281/zenodo.17572045)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | 08F、08G 的腕部、吸力和位姿记录。按行重采样，计算后果、预测误差和决策损失。[处理细节](work/probe8g/docs/source.md) |
| Eguchi、Hayase、Hiroi、Hiraki，[Cluster Haptic Texture Dataset](https://doi.org/10.6084/m9.figshare.29438288.v6) | 08H 的新设备检验。仅附公开索引、方案和工具。研究数据从[固定版本](https://huggingface.co/datasets/tamago117/cluster-haptic-texture-dataset/tree/b7c2fb70ed2d68219389478660f35c2cd49c69fb)按需读取。 |

各数据源保留原有许可。对数据的重采样、变换和分析由本研究完成，原始数据作者未参与这些建模和解释。物理仿真、人工设定的故障过程和真实传感数据按各轮方案分别说明。

## 如何复算

- `outputs/` 包含中文报告、方法讨论摘要和离线交互页面。每轮入口见[研究目录](STUDIES.md)。
- `work/` 按研究阶段保留项目代码、实验设计、关键运行日志和结果表。主分支省略了大型二进制、体积较大的逐条记录、运行环境与缓存。部分轮次的脚本需要在对应复算包的目录结构中运行。
- [Release](https://github.com/Faraday-2024/TouchBeforeTask/releases/tag/snapshot-08g) 提供 28 份分轮复算包。不同轮次为了能独立复算，可能复用相同的输入、模型或代码。按需下载即可。07A、07B 的原始研究目录直接保存在主分支。
- [归档清单](archives/manifest.json)列出每份原包和本次归档副本的散列、大小、文件数及调整过的文件名。归档去掉了专用计算节点、用户目录和本地队列标识，相关校验文件同步更新。历史报告或作业日志中的原始散列用于追溯当时的实验。下载后以本次 [SHA-256 清单](archives/SHA256SUMS.txt) 为准。
- 复算包在空目录中解压。重跑计算时使用另一个工作副本。Slurm 脚本使用原实验的分区和资源类型示例，提交前需自行激活兼容环境。原始训练权重及所有基础数据并非每轮都附带，范围以各自说明为准。

## 单独校验下载

从仓库根目录给出一个或多个下载路径。脚本按文件名查清单，完成 SHA-256 和 ZIP 成员校验，不执行包内代码。

```bash
python tools/check_archive.py ~/Downloads/08g-evidence.zip
```
