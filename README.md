# RSE-LTGRL

源码保存在本仓库。包含六套数据、可直接运行的完整包请从 **[Releases](https://github.com/by321323/RSE-LTGRL/releases/latest)** 下载 `RSE-LTGRL.zip`。
如果使用 `git clone` 获取源码，请先从完整包复制 `data/raw` 到本仓库的同名目录，再运行训练。

完整模型 **Relational-State Evolution and Local-Trajectory-Guided Representation Learning** 的六数据集实验包，包含模型源码、原始数据、训练、验证选模、测试、断点恢复及结果汇总。

## 直接运行

解压后进入 `RSE-LTGRL` 文件夹，在原来的 `hlf` 环境执行：

```bat
python run.py --device cuda:0
```

也可运行 `run_all.bat`。默认依次运行 PEMS08、PEMS04、PEMS03、PEMS07、METR-LA、PEMS-BAY，各数据集单独初始化、训练和选模。

只跑指定数据集：

```bat
python run.py --device cuda:0 --datasets PEMS08 PEMS04
python run.py --device cuda:0 --datasets METR-LA PEMS-BAY
```

只准备数据，或进行数据与梯度预检：

```bat
python run.py --device cpu --prepare-only
python run.py --device cuda:0 --verify-only
```

第一次使用也可先执行短流程检查。此模式只截取每套数据前64行，采用8通道、batch 2和2轮训练，输出目录单独命名并标注为流程检查：

```bat
python run.py --device cpu --smoke-test
```

## 数据与训练配置

Release 完整包中的 `data/raw` 已附六套原始 NPZ；Git 仓库仅保存数据元信息。METR-LA、PEMS-BAY 的 NPZ 包含速度、原始时间戳和传感器顺序。

| 数据集 | 传感器 | 数据类型 | 训练/验证/测试 | 正式 batch |
|---|---:|---|---|---:|
| PEMS08 | 170 | 流量 | 60%/20%/20% | 64 |
| PEMS04 | 307 | 流量 | 60%/20%/20% | 64 |
| PEMS03 | 358 | 流量 | 60%/20%/20% | 64 |
| PEMS07 | 883 | 流量 | 60%/20%/20% | 32 |
| METR-LA | 207 | 速度 | 70%/10%/20% | 64 |
| PEMS-BAY | 325 | 速度 | 70%/10%/20% | 64 |

所有数据采用先生成滑动窗口、再按时间顺序划分的原有规则，12步输入、12步输出，每步5分钟。流量数据的两个时间通道沿用按行索引生成的日内与七天周期相位；速度数据的时间通道来自原始时间戳。两种时间定义分别写入各数据集的 manifest。

正式配置：seed 6666，隐藏通道128，dropout 0.1，Ranger 学习率0.001、weight decay 0.0001，梯度裁剪5。每套数据最多500轮，至少训练300轮后按100轮无验证改善的早停规则停止。配置见 `configs/datasets.json`。

仅交通观测通道使用训练窗口的全局均值和标准差归一化。训练和选模使用原始测量单位下的掩码 MAE；所有指标均排除非正目标。速度数据中的 NaN 置为缺失值0；全零目标 batch 会跳过，并在训练 CSV 中记录数量。选模沿用含末批补齐的 batch 平均验证 MAE，最终报告指标剔除补齐样本。

流量指标保留原有 float32 张量计算方式；速度指标保留原有 float64 分批汇总方式。MAPE/WMAPE 在原始指标 CSV 中为比例，`mape_percent` 为百分数。12步平均是各预测步指标的平均；速度数据同时导出第3、6、12步，即15、30、60分钟的结果。

## 输出与恢复

正式结果位于 `runs/RSE-LTGRL-seed6666`：

- 每个数据集独立保存 `best_model.pth`、`last_training_state.pth`、`train.csv`、`run.log`、配置及数据/源码哈希。
- `test_metrics.csv` 保存逐步指标与12步平均，`test_predictions.npz` 保存 `[样本, 传感器, 12]` 排列的预测、真值、有效掩码及样本对齐信息。速度数据额外带原始传感器 ID 和时间戳，流量数据带传感器列索引。
- `dataset_summary.csv` 汇总六个数据集的12步平均结果、参数量、最佳轮数和训练时间。
- `horizon_metrics.csv` 汇总全部预测步；`speed_horizons.csv` 汇总两个速度数据集的第3、6、12步。
- `results.md` 生成结果报告，程序自动打包 `RSE-LTGRL-seed6666-results.zip`。

中断后在原位置执行相同命令，会恢复上一完整 epoch 的模型、优化器、随机状态和批次顺序，已完成的数据集会跳过。结果压缩包不包含用于继续训练的 `last_training_state.pth`；该文件保留在本机结果目录。训练进程已结束但锁文件仍存在时，可删除对应 `.running.lock` 后继续。

旧实验包的运行状态保留在原目录，本包使用新的实验目录和协议标识。模型权重的张量名称保持兼容，整套训练状态不自动从旧包迁移。

## 模型源码

```text
RSE-LTGRL/
  run.py                 六数据集统一入口
  train.py               单数据集训练入口
  evaluate.py            验证集选定模型的最终测试
  preprocessing.py       按数据集处理输入和划分
  verify_experiment.py    数据、梯度和缺失值预检
  rse_ltgrl/
    model.py             RSELTGRL 完整模型
    backbone.py          输入编码、时间交互和共享空间算子
    drse.py              方向性关系状态演化与预测校正
    ltgta.py             局部轨迹引导时间聚合
    tase.py              变换感知空间编码
    training.py          训练、验证和恢复
    evaluation.py        指标和预测缓存导出
  configs/datasets.json  六数据集配置
  data/raw/              六套原始数据
```

包只运行 RSE-LTGRL 完整模型。通用算子和优化器的来源记录集中在 `THIRD_PARTY_NOTICES.md`。

沿用现有 Python/PyTorch/NumPy/pandas 环境即可。只有直接读取外部 H5 时才需要 PyTables；附带的 NPZ 不需要该依赖。本机核验范围见 `verification/release_checks.json`，完整 GPU 训练由上述正式命令执行。
