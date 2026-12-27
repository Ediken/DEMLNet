# DEMLNet

[简体中文](README_zh-CN.md)

PyTorch implementation of **DEMLNet: Mutual Learning of Degradation and Enhancement for UAV Low-Light Images** for unpaired UAV low-light image enhancement. Training uses the Wavelet Degradation Generator (WDG), the SNR-guided Wavelet Enhancement Network (S-WEN), and a discriminator. Inference uses S-WEN alone.

## Dataset and checkpoints

[Download the dataset and checkpoints from Google Drive](https://drive.google.com/drive/folders/1YD2OriFwNDY_Qrul0KcnsY9nzeK-4bfu?usp=drive_link). See the [dataset layout](datasets/README.md) for configuration.

## Installation

The main experiment used Python 3.9.25, PyTorch 2.6.0, and CUDA 12.4 on an NVIDIA GeForce RTX 3060. Install the matching CUDA wheels from the repository root.

```
conda create -n demlnet python=3.9.25 -y
conda activate demlnet
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

Use an NVIDIA driver compatible with the CUDA 12.4 build. [PyTorch installation instructions](https://pytorch.org/get-started/previous-versions/)

## Inference

```bash
python inference.py --input path/to/low_light.png --output results/demo --weight pretrain/demlnet_swen_epoch489.pth --strict
```

`--input` also accepts a directory and searches for images recursively. Images larger than 512 pixels along either dimension use 512 × 512 tiles with 64-pixel overlap and linear weighted blending. Output dimensions match the input. Edit [configs/test.yml](configs/test.yml) to use a reusable configuration, then run `python inference.py --opt configs/test.yml`.

| S-WEN checkpoint | Provenance |
| --- | --- |
| `demlnet_swen_epoch489.pth` | Epoch 489, archived main comparison checkpoint |
| `demlnet_swen.pth` | Epoch 196 of an earlier 200-epoch run, used by the smoke test |

Both files contain only the inference state dictionary. See the [model card](MODEL_CARD.md) for SHA-256 checksums and provenance.

## Training

Prepare unpaired normal-light and low-light images using the [dataset layout](datasets/README.md). Set the paths in [configs/train.yml](configs/train.yml) and run:

```bash
python train.py --opt configs/train.yml
```

The public configuration runs 80 epochs of WDG pretraining, generates static pseudo-pairs, runs 80 epochs of S-WEN pretraining, and then runs 500 epochs of dynamic mutual learning. S-WEN is frozen for the first 20 mutual-learning epochs. See the [paper-to-code map](docs/terminology.md) for module and stage names.

The main comparison used the best checkpoint from mutual-learning epoch 489 in the completed 500-epoch run. The release provides the model, training workflow and comparison checkpoint. Exact table reproduction also requires the original data, inference and scoring protocol, baseline outputs and settings. [Reproducibility scope](docs/REPRODUCIBILITY.md)

## Verification

```bash
python -m unittest discover -s tests -v
python scripts/smoke_test.py --weight pretrain/demlnet_swen.pth
```

The [GitHub Actions workflow](.github/workflows/ci.yml) runs the unit tests and smoke test with the PyTorch 2.6.0 CPU build on Python 3.9.25.

## Citation and license

Use the software citation in [CITATION.cff](CITATION.cff). See the [MIT License](LICENSE) for the release terms. Obtain datasets from their original providers under the applicable terms.
