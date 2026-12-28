# GeoScene AI: Semantic Segmentation of Aerial Images

The second part of the GeoScene AI project. It classifies **every pixel** of an aerial image into one of five classes: `background`, `building`, `woodland`, `water`, `road`.

> The first part (scene classification on NWPU-RESISC45) is separate and is not covered here.

## Dataset

[LandCover.ai](https://landcover.ai.linuxpolska.com/): 41 aerial orthophotos of Poland (25–50 cm/pixel) with manually annotated masks.

- The large images are cut into 512×512 tiles.
- The official train/val/test lists are used when they match the tiles. Otherwise the data is split 70/15/15 by source image to avoid leakage.

## Pipeline

1. Download and extract the dataset
2. Tile the orthophotos
3. Create the splits
4. Preprocess and augment (random 384×384 crop, flips, rotations, brightness/contrast, ImageNet normalization)
5. Build the models
6. Tune hyperparameters
7. Train with early stopping
8. Evaluate on the test set
9. Test robustness
10. Explain predictions with Seg-Grad-CAM
11. Analyze errors and measure inference speed

## Models

| Model | Description |
|---|---|
| `unet_resnet50` | U-Net with an ImageNet-pretrained ResNet50 encoder |
| `deeplabv3plus_resnet50` | DeepLabV3+ with an ImageNet-pretrained ResNet50 encoder |
| `unet_resnet50_dropout` | U-Net ResNet50 with Dropout (0.3) before the output layer |
| `simple_unet_baseline` | Small U-Net trained from scratch |

## Training setup

| Setting | Value |
|---|---|
| Loss | Cross-Entropy + Dice |
| Optimizer | AdamW (weight decay 1e-4) |
| Learning rate | 1e-4 (selected by grid search) |
| Scheduler | ReduceLROnPlateau |
| Batch size | 8 |
| Epochs | Up to 15, early stopping patience 4 |
| Transfer learning | Pretrained encoders frozen for the first epoch |

## Results (test set)

| Model | Params (M) | Pixel accuracy | mIoU |
|---|---|---|---|
| DeepLabV3+ ResNet50 | 26.68 | 0.9462 | **0.8121** |
| U-Net ResNet50 | 32.52 | 0.9445 | 0.8084 |
| U-Net ResNet50 + Dropout | 32.52 | 0.9457 | 0.7991 |
| Simple U-Net (baseline) | 7.76 | 0.9236 | 0.7319 |

Roads are the hardest class (IoU 0.48–0.60).

## Robustness (mIoU at the strongest level)

Measured on the first 200 test tiles, so the clean values differ from the table above.

| Model | Clean | Gaussian noise (0.10) | Blur (21) | Brightness (×1.5) | FGSM (8/255) |
|---|---|---|---|---|---|
| U-Net ResNet50 | 0.788 | 0.204 | 0.039 | 0.726 | 0.315 |
| DeepLabV3+ ResNet50 | 0.775 | 0.316 | 0.050 | 0.640 | 0.397 |
| Simple U-Net | 0.683 | 0.268 | 0.047 | 0.534 | 0.095 |
| U-Net + Dropout | 0.758 | 0.235 | 0.015 | 0.665 | 0.334 |

- Strong blur causes the largest drop.
- Brightness changes have the smallest effect.
- DeepLabV3+ holds up best against noise and FGSM.

## Getting started

### Requirements

```bash
pip install torch torchvision segmentation-models-pytorch albumentations opencv-python numpy matplotlib tqdm jupyter
```

A CUDA GPU is strongly recommended.

### Run

1. Open `geoscene_ai_segmentation_training.ipynb`.
2. Change `BASE_DIR` to a folder on your machine (the default is `D:\CNN_4Project\GeoScene_AI`).
3. Run all cells in order. The dataset is downloaded automatically. If the download fails, place `landcover.ai.v1.zip` in `Dataset_Seg/`.

Set `RUN_TUNING = False` to skip the grid search. If there are no saved tuning results, the default learning rate (3e-4) is used.

## Outputs

```
GeoScene_AI/
├── Dataset_Seg/    # raw data and tiles
├── Models_Seg/     # best checkpoint of each model (used by the Streamlit app)
└── Results_Seg/    # JSON results: tuning, training, test, robustness, speed
```

## Team

| Member | Contribution |
|---|---|
| Hager | Setup, dataset download and tiling |
| Ahmed | Data splits, augmentation, data loaders |
| Maryam | Models, loss and metrics, hyperparameter tuning |
| Hana | Training |
| Mohamed | Test evaluation |
| Noor | Robustness testing and Seg-Grad-CAM |
| Ali | Error analysis and speed benchmark |
