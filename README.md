# Image Denoising Using a Basic Autoencoder

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MennatAllahNasrAhmed/Ai-lap-project/blob/main/AI_LAP_sec_MNIST_project.ipynb)
![Python](https://img.shields.io/badge/Python-3.x-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Autoencoder-red)

A PyTorch project that removes noise from handwritten digit images using a **Basic (fully-connected) Autoencoder**, trained on the **MNIST** dataset. The project compares two bottleneck sizes (**Latent Dimension = 32** and **64**) using **MSE** and **PSNR**.

![Original vs Noisy vs Reconstructed](fig2_reconstruction.png)

*Rows from top to bottom: original images, noisy images, reconstruction with Latent = 32, reconstruction with Latent = 64.*

---

## Table of Contents

1. [Project Idea](#project-idea)
2. [Dataset](#dataset)
3. [Model Architecture](#model-architecture)
4. [Training Setup](#training-setup)
5. [Results](#results)
6. [Visualizations](#visualizations)
7. [Conclusions](#conclusions)
8. [Repository Structure](#repository-structure)
9. [How to Run](#how-to-run)
10. [Reproducibility Notes](#reproducibility-notes)
11. [Team](#team)

---

## Project Idea

An autoencoder learns to compress an input into a small representation (the **bottleneck** or **latent space**) and then rebuild it. In **denoising**, the model receives a **noisy** image as input but is trained to reproduce the **clean** original image, so it learns to ignore the noise and keep the digit's shape.

Pipeline:

```
Clean image  ->  add Gaussian noise  ->  Encoder  ->  Latent vector  ->  Decoder  ->  Reconstructed image
                                                                                         |
                                                       MSE loss  <-- compared with the clean image
```

## Dataset

**MNIST** handwritten digits (0 to 9), grayscale images of size 28 x 28.

| Split | Images | Used for |
|---|---|---|
| Training | 50,000 | Learning the weights |
| Validation | 10,000 | Monitoring training and selecting the best weights |
| Test | 10,000 | Final evaluation only |

**Preprocessing:** pixels are scaled from [0, 255] to [0.0, 1.0] (`ToTensor`). **Noise:** Gaussian noise with standard deviation **0.4** is added, then values are clipped back to [0, 1]. Noise is generated once with fixed seeds, so both experiments are trained and evaluated on exactly the same noisy images.

## Model Architecture

A fully-connected autoencoder (`BasicAutoencoder`):

| Part | Layers |
|---|---|
| Encoder | 784 -> 256 -> 128 -> **latent_dim** (ReLU after each layer) |
| Decoder | **latent_dim** -> 128 -> 256 -> 784 (ReLU, final Sigmoid) |

The Sigmoid at the end keeps output pixels in [0, 1].

| Model | Latent Dim | Compression | Trainable Parameters |
|---|---|---|---|
| Experiment 1 | 32 | about 24.5x | 476,720 |
| Experiment 2 | 64 | about 12.25x | 484,944 |

## Training Setup

| Hyperparameter | Value |
|---|---|
| Epochs | 30 |
| Batch Size | 128 |
| Learning Rate | 1e-3 |
| Optimizer | Adam |
| Loss Function | MSE |
| Latent Dimension | 32 and 64 |
| Noise Factor | 0.4 |
| Random Seed | 42 |

The weights from the epoch with the lowest **validation loss** are kept as the final model.

## Results

Evaluated on the **test set** (10,000 noisy images). Results come from a run on **Google Colab with a GPU**.

| Model / Input | Test MSE (lower is better) | Test PSNR (higher is better) |
|---|---|---|
| Noisy input (before the model) | 0.0797 | 11.00 dB |
| Autoencoder, Latent = 32 | 0.01535 | 18.68 dB |
| Autoencoder, Latent = 64 | **0.01357** | **19.16 dB** |

* Both models remove most of the noise (about **81%** MSE reduction with Latent = 32 and about **83%** with Latent = 64).
* **Latent = 64** gives a **11.6% lower MSE** and **+0.48 dB PSNR** compared to Latent = 32.

## Visualizations

### Training and validation loss

![Training vs Validation Loss](fig1_loss_curves.png)

### Validation loss: Latent 32 vs 64

![Validation Loss Comparison](fig4_val_loss_comparison.png)

### MSE and PSNR comparison

![Metrics Comparison](fig3_metrics.png)

### Error maps (|Reconstructed - Original|)

![Error Maps](fig5_error_maps.png)

## Conclusions

* **Both models denoise well:** backgrounds become clean and the digits stay recognizable.
* **A larger latent space helps:** 64 numbers keep more information about the digit than 32, so the decoder rebuilds finer details. The cost is a slightly larger model.
* **No overfitting:** training and validation losses decrease together and the validation loss does not rise. A small gap (about 13% to 15% at epoch 30) is expected because the validation images have different noise.
* **Limitations:** reconstructions are a little blurry and thin strokes lose detail, which is expected from a simple fully-connected autoencoder. Errors are concentrated along the edges of the strokes. The hardest digits (for example some 9s) are distorted by both models. With Latent = 64 the validation loss was still decreasing slowly at epoch 30, so more epochs could help. Each experiment was trained once (one seed).

## Repository Structure

```
Ai-lap-project/
├── AI_LAP_sec_MNIST_project.ipynb   # Full project: data, model, training, evaluation, visualization
├── model_32.pt                      # Trained weights (Latent = 32)
├── model_64.pt                      # Trained weights (Latent = 64)
├── fig1_loss_curves.png             # Training and validation loss
├── fig2_reconstruction.png          # Original / Noisy / Reconstructed images
├── fig3_metrics.png                 # MSE and PSNR comparison
├── fig4_val_loss_comparison.png     # Validation loss of both experiments
├── fig5_error_maps.png              # Error maps
└── README.md
```

The notebook is organized in sections: 1. Setup, 2. Data loading, 3. Split and noise injection, 4. Model architecture, 5. Training (Experiment 1), 6. Evaluation (MSE and PSNR) and Experiment 2, 7. Saving the trained models, 8. Visualization and comparison conclusion.

## How to Run

### Option 1: Google Colab (recommended)

1. Click the **Open In Colab** badge at the top.
2. Choose **Runtime > Change runtime type > T4 GPU**.
3. Choose **Runtime > Run all**.

### Option 2: Locally (for example in VS Code)

```bash
git clone https://github.com/MennatAllahNasrAhmed/Ai-lap-project.git
cd Ai-lap-project
pip install torch torchvision matplotlib pandas jupyter
jupyter notebook AI_LAP_sec_MNIST_project.ipynb
```

MNIST is downloaded automatically on the first run. Training 30 epochs for both experiments is much slower on CPU than on GPU.

### Using the saved models

The `BasicAutoencoder` class is defined in Section 4 of the notebook. After running that cell:

```python
import torch

model = BasicAutoencoder(latent_dim=32)
model.load_state_dict(torch.load("model_32.pt", map_location="cpu"))
model.eval()
```

Use `latent_dim=64` with `model_64.pt` for the second model.

## Reproducibility Notes

Random seeds are fixed (42), so the data split and the noise are identical in every run. Small numerical differences can still appear between CPU and GPU, or between PyTorch versions, so metrics from a re-run may differ slightly from the values above (for example in the third or fourth decimal). The conclusions do not change, because the difference between Latent 32 and 64 is much larger than these variations.

## Team

| Name | Role |
|---|---|
| _Add name_ | _e.g. Data preparation_ |
| _Add name_ | _e.g. Model and training_ |
| _Add name_ | _e.g. Evaluation and visualization_ |
| _Add name_ | _e.g. Demo and presentation_ |
