# Dataset layout

[Download the DEMLNet dataset and checkpoints from Google Drive](https://drive.google.com/drive/folders/1YD2OriFwNDY_Qrul0KcnsY9nzeK-4bfu?usp=drive_link).

Use the layout below or point the configuration files to the corresponding folders in the downloaded dataset.

```text
datasets/
├── train/
│   ├── normal/
│   └── low/
└── test/
    └── low/
```

Training folders contain unpaired normal-light and low-light UAV images. Filenames, scenes and image counts do not have to match. The default loader resizes training inputs to 256 × 256. Inference keeps the original output dimensions.

The manuscript describes training and validation images sampled from U3D, NWPU, UAV-OBB, AIRST-CS and LSRW. After low-light image flipping, the training split contains 800 images per light domain and the validation split contains 100 per domain. Its main test split has 117 real low-light UAV images from AIRST-CS, UAV-OBB and U3D.

For independent U3D testing, use the original-resolution `lowlight/test` split of 100 images. The main comparison uses the 117-image split described above.
