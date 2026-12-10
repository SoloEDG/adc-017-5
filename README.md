# 变长符号序列对齐训练台

基线以帧特征和非逐帧目标符号训练小型线性模型，在本机 C++ 内核里对所有合法单调对齐作概率边际化。路径、模型梯度、逐帧符号后验及报告都来自同一条 CPU 计算链。样本是合成离散事件数据。

## 运行

需要 Python 3.9+、C++20 编译器和 Make。

```sh
make check
make bench
python3 -m alignlab fixture > tiny.ndjson
python3 -m alignlab inspect tiny.ndjson --chunk 1
python3 -m alignlab score tiny.ndjson
python3 -m alignlab report tiny.ndjson
python3 -m alignlab train tiny.ndjson --workers 3 --epochs 2 --save model.json
python3 -m alignlab train tiny.ndjson --model model.json --workers 1
make sanitize PYTHON=python3.11
```

命令默认从标准输入接收数据，其中每个 UTF-8 JSON 记录是一条样本。字段 `id` 是唯一字串，`frames` 是有限浮点帧特征矩阵，`labels` 是正整数符号序列。可选正浮点 `weight` 默认为 1，可选字符串 `cohort` 默认为 all。空符号为 0，不可作为监督符号。内核支持空帧、空目标和相邻重复目标。无法对齐的有效样本进入诊断并排除于训练分母，不会产生梯度。模型检查点保存已完成步骤、参数和速度状态。基线跑多进程数据并行，每个子进程保持全条样本与模型副本。

## 方向导数

`alignlab.kernel.directional(logits, labels, directions)` 是 C++ 内核的原生入口，返回损失梯度沿每个方向的变化率（损失 Hessian 与方向的向量积）。`directions` 是一个或多个与 `logits` 同形状的数组，分量为闭区间 `[-1, 1]` 内的有限数；一次调用可对同一输入查询任意多个方向，原生前向-后向只计算一遍基础概率，各方向共享混合系数。

逐帧为常数的方向（整帧共同移动）是空方向，响应为零；给任意一帧的得分加上帧内共同偏移也不改变响应。目标无合法对齐路径时显式返回 `feasible=False` 并以零填充响应；路径合法但损失溢出可表示范围时，仍在缩放对数空间中返回有限、带正确符号的响应。

ASan/UBSan 验证使用非系统签名的 Python 3.11。此机器的系统 Python 不允许动态加载 Clang 的 ASan 库。
