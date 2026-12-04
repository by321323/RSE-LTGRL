# RSE-LTGRL

RSE-LTGRL（关系状态演化与局部轨迹引导的表示学习）用于多步交通流预测。

## 下载与运行

从 [发布页](https://github.com/by321323/RSE-LTGRL/releases/latest) 下载 `RSE-LTGRL.zip`。压缩包中的 `data/raw/` 包含 PeMS03、PeMS04、PeMS07、PeMS08、METR-LA 和 PEMS-BAY。

解压后，在项目目录下使用已配置 PyTorch 和 CUDA 的 Python 环境运行。

```bash
python run.py --device cuda:0
```

如果通过 Git 克隆仓库，请先把压缩包中的 `data/raw/` 复制到仓库的同名目录。

[环境依赖](requirements.txt) · [实验配置](configs/datasets.json) · [验证说明](verification/README.md) · [来源说明](THIRD_PARTY_NOTICES.md)
