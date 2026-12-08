# RSE-LTGRL

RSE-LTGRL（关系状态演化与局部轨迹引导的表示学习）用于多步交通流预测。

当前实现包含 DRSE、LTGTA 和 TASE，使用 PyTorch 的卷积、注意力和 AdamW 完成编码与训练。

## 复现论文实验

从 [paper 发布页](https://github.com/by321323/RSE-LTGRL/releases/tag/paper) 下载并解压 `RSE-LTGRL.zip`。按包内 README 准备环境，然后在解压目录中运行：

```bash
python run.py --device cuda:0
```

训练和评估结果会在运行后写入本地 `runs/` 目录。

## 运行主分支

安装 [环境依赖](requirements.txt)，按 [数据说明](data/README.md) 准备输入文件。

```bash
python run.py --device cpu --datasets PEMS08 --raw-dir data/raw --smoke-test
```

完整训练使用 `--device cuda:0` 并去掉 `--smoke-test`。各数据集设置见 [实验配置](configs/datasets.json)。
