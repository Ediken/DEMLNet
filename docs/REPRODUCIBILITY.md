# Reproducibility scope

The release provides model definitions, the four-stage training workflow, dependency versions, a dataset layout, and two inference checkpoints with checksums. The tests verify strict parameter loading, model shapes, Haar reconstruction and image-file inference.

## Public training configuration

| Setting | Value |
| --- | --- |
| Seed | 3407 |
| Input size and batch size | 256 × 256, 8 |
| WDG / S-WEN pretraining | 80 / 80 epochs |
| Dynamic mutual learning | 500 epochs, with S-WEN frozen for epochs 1–20 |
| Experiment environment | Python 3.9.25, PyTorch 2.6.0, CUDA 12.4, NVIDIA GeForce RTX 3060 |
| WDG / discriminator learning rate, stage 1 | 2e-5 / 1e-5 |
| S-WEN learning rate, stage 3 | 5e-5 |
| WDG / S-WEN / discriminator learning rate, stage 4 | 1e-5 / 2e-5 / 5e-6 |

See [the public configuration](../configs/train.yml) for loss weights, paths and other settings.
When skipping WDG or S-WEN pretraining, set `weights.d_weight` or `weights.e_weight`
to use an existing checkpoint for the later stages. CUDA training can vary with drivers, kernels and hardware.

The WDG encoder applies IMBs at depths 3/2/1. The decoder follows the
archived training implementation and applies IMBs at depths 1/2/3 before the
three IWT steps.

## Archived main comparison

The archived main comparison ran through mutual-learning epoch 500. It started updating S-WEN at epoch 21 and selected epoch 489 as the best checkpoint by the sum of the mean reconstruction feedback and S-WEN reconstruction losses. The public configuration schedules 500 epochs directly and applies the same selection criterion after the freeze period.

The archived comparison processed 117 test images using 512-pixel tiles with 64-pixel overlap and linear blending before converting results to 8-bit PNG for BRISQUE, PIQE and LOE scoring. The public CLI applies the same 512 × 512 tile size, 64-pixel overlap and weighted fusion by default for inputs larger than a tile. Reproducing the comparison tables requires the original dataset and split, the original inference and scoring settings, and baseline outputs or setups.

[Download the experiment dataset and checkpoints from Google Drive](https://drive.google.com/drive/folders/1YD2OriFwNDY_Qrul0KcnsY9nzeK-4bfu?usp=drive_link). The [dataset instructions](../datasets/README.md) describe the 117-image comparison split and the separate U3D test split.

## Verification

Run the tests and checkpoint smoke test from the repository root on Python 3.9.25. See the [README](../README.md) for commands. The automated checks use synthetic inputs and report software behavior. They do not recompute paper metrics.
