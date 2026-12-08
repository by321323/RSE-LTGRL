# RSE-LTGRL

RSE-LTGRL（关系状态演化与局部轨迹引导的表示学习）用于多步交通流预测。

当前实现包含 DRSE、LTGTA 和 TASE，使用 PyTorch 的卷积、注意力和 AdamW 完成编码与训练。论文实验对应的源码与数据归档见 [paper 发布页](https://github.com/by321323/RSE-LTGRL/releases/tag/paper)。

## 运行

安装 [环境依赖](requirements.txt)，按 [数据说明](data/README.md) 准备输入文件。

```bash
python run.py --device cpu --datasets PEMS08 --raw-dir data/raw --smoke-test
```

完整训练使用 `--device cuda:0` 并去掉 `--smoke-test`。见 [实验配置](configs/datasets.json) 和 [验证说明](verification/README.md)。
