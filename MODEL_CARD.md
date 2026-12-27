# DEMLNet S-WEN model card

S-WEN enhances low-light RGB images with inputs normalized to `[0, 1]`. Both checkpoints use feature width 16 and have 63,444 trainable parameters.

[Download the dataset and checkpoints from Google Drive](https://drive.google.com/drive/folders/1YD2OriFwNDY_Qrul0KcnsY9nzeK-4bfu?usp=drive_link).

| File | Provenance | SHA-256 |
| --- | --- | --- |
| `demlnet_swen_epoch489.pth` | Best S-WEN checkpoint at epoch 489 of the 500-epoch main comparison run | `65041cf750b27970c9acaa61a4f290ec95edc66eaa89c8f9591de9d1dbce107e` |
| `demlnet_swen.pth` | S-WEN tensors selected at epoch 196 in an earlier 200-epoch run | `40d782e3eafe3a0c6bee9e9108185f6f3f8de9341a616b649f78969efafa4e11` |

The epoch-489 export contains 50 tensors copied from the `E` state dictionary of the training checkpoint with SHA-256 `9b9fbbf3410a0490fc44f9008878bc45efad73d9dd72f333b8c5358061726fc8`. The export preserves every tensor value. It excludes the optimizer state, other models, training metadata and paths.

Both checkpoints can be loaded through `inference.py` using `--strict`. For large inputs, the release CLI uses the main comparison's overlapping tiles. The reported metrics also depend on the original test images and scoring pipeline. [Reproducibility scope](docs/REPRODUCIBILITY.md)

The model was developed for UAV low-light imagery. Its performance outside that domain is unverified here. The method does not explicitly model strong motion blur.
