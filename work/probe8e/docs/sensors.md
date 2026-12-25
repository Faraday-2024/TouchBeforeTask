# 从 08D 复用的传感器记录

公开原包 annotated_bags_mml.zip 的 MD5 为 60ac6f12924764dc813977c053934c98。08D 已全档校验。data/real.npz 的 SHA256 为 0fddc0a5f84843a300f514ecfc92fab050f47e49c94100f75ac7cdb25908ef29。按 trials.csv 的 id 读取 index、value、joint、offset 这些键后缀相应编号。前两项表示 144×2944 触觉数组按 C 序展平后的非零索引和值。其余值补零。joint 是 144×3×7，分别为位置、速度、effort。offset 是相应触觉和关节记录时间减请求时间，单位秒。收包时间的首次 SHAKE 到 STOP 两端各去 0.1 秒，128 帧等间距取最近点。静态对照在 SHAKE 前 0.40 至 0.04 秒取 16 帧。每条触觉数组恢复为小端 float32 后的原字节散列可在清单的 touch_sha 独立校验。触觉原始读数并未校准为牛顿。没有读取原包附带的音频。
