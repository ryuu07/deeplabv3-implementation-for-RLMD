# DeepLabV3 Semantic Segmentation for Road Line Marking Detection (RLMD)

A from-scratch PyTorch implementation of **DeepLabV3** with a ResNet-101 backbone and Atrous Spatial Pyramid Pooling (ASPP), trained and evaluated on the 25-class **Road Line Marking Dataset (`RLMD_1080p`)**.

---

## Overview

This repository contains the complete end-to-end training and inference notebook (`deeplabv3-semanticseg (4).ipynb`) for multi-class road lane and marking segmentation. Instead of relying on pre-packaged segmentation libraries, the ResNet bottleneck architecture, dilated (atrous) convolutions, ASPP multi-scale context module, and multi-class Dice loss are built natively in PyTorch.

### Key Features
- **Custom ResNet-101 Backbone (Output Stride 16):** Implements standard residual bottleneck blocks (`convolutionalBlock`, `identityBlock`) across Stages 1–4, transitioning to atrous convolutions with progressive dilation rates (`2`, `4`, `8`) in Stage 5 to preserve spatial resolution (`32 × 32` feature maps for `512 × 512` inputs).
- **Atrous Spatial Pyramid Pooling (ASPP):** Captures multi-scale context via parallel `1 × 1` convolution, three `3 × 3` dilated convolutions (configured with unit rate `2` and base rates `[3, 6, 9]`, yielding effective dilation rates `6`, `12`, and `18`), and global image-level adaptive average pooling.
- **25-Class RGB-to-ID Mask Mapping:** Full color dictionary (`COLOR_MAP`) and reverse lookup (`ID_TO_COLOR`) supporting 24 distinct road marking categories plus background.
- **Synchronized Data Augmentation:** Custom PyTorch `Dataset` applying paired geometric transforms (random rotation `±10°`, horizontal flip with nearest-neighbor mask interpolation) alongside photometric image augmentations (`ColorJitter` and Gaussian blur to simulate weather/motion conditions).
- **Hybrid Loss Function:** Combines pixel-wise `CrossEntropyLoss` with a custom foreground-focused multi-class `DiceLoss` (excluding class `0` background) to handle severe class imbalance on thin road markings.

---

## Architecture Breakdown

| Stage / Module | Details | Output Resolution (for `512×512` input) |
| :--- | :--- | :--- |
| **Stage 1 (Stem)** | `7×7` Conv (stride 2) + BatchNorm + ReLU + `3×3` MaxPool (stride 2) | `128 × 128 × 64` |
| **Stage 2** | 1× `convolutionalBlock` (stride 1) + 2× `identityBlock` | `128 × 128 × 256` |
| **Stage 3** | 1× `convolutionalBlock` (stride 2) + 3× `identityBlock` | `64 × 64 × 512` |
| **Stage 4** | 1× `convolutionalBlock` (stride 2) + 5× `identityBlock` | `32 × 32 × 1024` |
| **Stage 5 (Atrous)** | 3× Bottleneck blocks with `atrous=True` and dilations `2`, `4`, `8` | `32 × 32 × 2048` |
| **ASPP Module** | `1×1` Conv + 3× `3×3` Atrous Convs (`r=6, 12, 18`) + Image Pooling → `1×1` Projection | `32 × 32 × 256` |
| **Classifier Head** | `1×1` Conv (`256 → 25` classes) + Bilinear Upsampling | `512 × 512 × 25` (or original `1080p` at inference) |

---

## Supported Classes (25 Total)

| ID | Class Name | RGB Color | ID | Class Name | RGB Color |
| :-: | :--- | :--- | :-: | :--- | :--- |
| `0` | Background | `(0, 0, 0)` | `13` | Right arrow | `(41, 64, 96)` |
| `1` | Box junction | `(255, 242, 0)` | `14` | Left straight arrow | `(7, 102, 146)` |
| `2` | Crosswalk | `(34, 117, 76)` | `15` | Right straight arrow | `(247, 153, 255)` |
| `3` | Stop line | `(61, 72, 204)` | `16` | Channelizing line | `(255, 204, 153)` |
| `4` | Solid single white | `(237, 28, 36)` | `17` | Motor prohibited | `(155, 255, 153)` |
| `5` | Solid single yellow | `(163, 73, 164)` | `18` | Slow | `(255, 153, 173)` |
| `6` | Solid single red | `(185, 122, 87)` | `19` | Motor priority lane | `(230, 224, 147)` |
| `7` | Solid double white | `(136, 0, 21)` | `20` | Motor waiting zone | `(35, 27, 87)` |
| `8` | Solid double yellow | `(112, 146, 190)` | `21` | Left turn box | `(193, 158, 155)` |
| `9` | Dashed single white | `(181, 230, 29)` | `22` | Motor icon | `(109, 29, 78)` |
| `10` | Dashed single yellow | `(153, 217, 234)` | `23` | Bike icon | `(3, 164, 204)` |
| `11` | Left arrow | `(158, 159, 76)` | `24` | Parking lot | `(175, 157, 185)` |
| `12` | Straight arrow | `(121, 138, 134)` | | | |

---

## Training Configuration & Results

- **Dataset:** `RLMD_1080p` (`kiyoshi732/road-line-marking-dataset` on Kaggle)
- **Input Resolution:** `512 × 512` (normalized with ImageNet mean `[0.485, 0.456, 0.406]` and std `[0.229, 0.224, 0.225]`)
- **Optimizer:** Adam (`lr = 0.001`)
- **Batch Size:** `16`
- **Loss Function:** `CrossEntropyLoss + DiceLoss` (foreground classes `1..24`)
- **Hardware:** NVIDIA Tesla T4 GPU (CUDA 12.8)
- **Training Progress (25 Epochs):**
  - **Epoch 1 Loss:** `1.3611`
  - **Epoch 10 Loss:** `0.9303`
  - **Epoch 25 Loss:** `0.8011`
- **Saved Weights:** `dlv3---4.pth`

---

## Getting Started

### Prerequisites
Install the required Python dependencies:
```bash
pip install torch torchvision numpy pandas pillow matplotlib
```

### Usage

1. **Dataset Setup:**
   Update `img_dir` and `mask_dir` in the notebook to point to your local or Kaggle `RLMD_1080p` directory structure:
   ```python
   img_dir = Path("/path/to/RLMD_1080p/images/train")
   mask_dir = Path("/path/to/RLMD_1080p/labels/train")
   ```

2. **Training:**
   Run the notebook cells sequentially to instantiate `DeepLabV3(unit_rate=2, rates=[3, 6, 9], num_classes=25)`, train for 25 epochs, and save model weights to `dlv3---4.pth`.

3. **Inference & Visualization:**
   Load the saved checkpoint and run `predict_image()` followed by `visualize()` to generate full-resolution (`1080p`) segmentation masks and blended overlays:
   ```python
   model = DeepLabV3(2, [3, 6, 9], num_classes=25).to(device)
   model.load_state_dict(torch.load("dlv3---4.pth", weights_only=True))
   model.eval()

   image, pred_mask = predict_image("/path/to/val/image.jpg")
   visualize(image, pred_mask)
   ```

---

## Repository Structure

```text
deeplabv3-implementation-for-RLMD/
├── deeplabv3-semanticseg (4).ipynb   # Complete PyTorch model, training loop, and inference visualization
└── README.md                         # Project documentation
```
