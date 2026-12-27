# DEMLNet

[English](README.md)

**DEMLNet: Mutual Learning of Degradation and Enhancement for UAV Low-Light Images** 的 PyTorch 实现，用于非配对无人机低光图像增强。训练包含小波退化生成器（WDG）、SNR 引导的小波增强网络（S-WEN）和判别器。推理仅使用 S-WEN。

## 数据集与模型权重

[在 Google Drive 下载数据集和模型权重](https://drive.google.com/drive/folders/1YD2OriFwNDY_Qrul0KcnsY9nzeK-4bfu?usp=drive_link)。[数据目录说明](datasets/README.md)

## 环境安装

主实验在 NVIDIA GeForce RTX 3060 上运行，使用 Python 3.9.25、PyTorch 2.6.0 和 CUDA 12.4。在仓库根目录安装相应的 CUDA 版 PyTorch 和其余依赖。

```
conda create -n demlnet python=3.9.25 -y
conda activate demlnet
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

NVIDIA 驱动需支持 CUDA 12.4。[PyTorch 官方安装说明](https://pytorch.org/get-started/previous-versions/)

## 推理

```bash
python inference.py --input path/to/low_light.png --output results/demo --weight pretrain/demlnet_swen_epoch489.pth --strict
```

`--input` 也支持递归处理目录中的图像。任一边超过 512 像素时，默认以 512 × 512 分块、64 像素重叠和线性加权融合进行推理。输出保持原始尺寸。需要复用配置时，可编辑 [configs/test.yml](configs/test.yml)，再运行 `python inference.py --opt configs/test.yml`。

| S-WEN 权重                           | 来源                          |
| ---------------------------------- | --------------------------- |
| pretrain/demlnet_swen_epoch489.pth | 主对比实验归档中的第 489 轮            |
| pretrain/demlnet_swen.pth          | 较早一次 200 轮训练的第 196 轮，用于冒烟测试 |

两份文件均仅包含 S-WEN 推理参数。权重来源与 SHA-256 见[模型卡](MODEL_CARD.md)。

## 训练

按[数据目录说明](datasets/README.md)准备非配对正常光和低光图像，修改 [configs/train.yml](configs/train.yml) 中的路径，再运行：

```bash
python train.py --opt configs/train.yml
```

公开配置依次执行 WDG 预训练 80 轮、生成静态伪配对、S-WEN 预训练 80 轮和动态互学习 500 轮。S-WEN 在互学习前 20 轮冻结，从第 21 轮开始更新。各模块和阶段的对应关系见[论文与代码术语表](docs/terminology.md)。

主对比实验使用完成 500 轮互学习后选出的第 489 轮最佳权重。此发布包提供模型、训练流程和对比实验的推理参数。精确复算论文表格还需要原始数据、推理及评分协议、基线输出和设置。[复现范围](docs/REPRODUCIBILITY.md)

## 验证

```bash
python -m unittest discover -s tests -v
python scripts/smoke_test.py --weight pretrain/demlnet_swen.pth
```

[GitHub Actions](.github/workflows/ci.yml) 在 Python 3.9.25 和 PyTorch 2.6.0 CPU 版上运行单元测试与冒烟测试。

## 引用与许可

引用信息见 [CITATION.cff](CITATION.cff)。代码与权重的发布条款见 [MIT License](LICENSE)。数据集请按原提供方的条款获取。
