# Handwritten Mathematical Symbol Recognition Using Convolutional Neural Networks

[![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)](https://jupyter.org/)

## Table of Contents

- [Project Overview](#project-overview)
- [Handwritten Sample Examples](#handwritten-sample-examples)
- [Dataset](#dataset)
- [Data Preprocessing](#data-preprocessing)
- [Model Architecture](#model-architecture)
- [Model Training](#model-training)
- [Model Evaluation](#model-evaluation)
- [Limitations and Future Improvements](#limitations-and-future-improvements)
- [Repository Structure](#repository-structure)
- [Technologies](#technologies)

## Project Overview

This project applies a convolutional neural network (CNN) implemented in PyTorch to classify individual handwritten mathematical symbols. Each $28 \times 28$ grayscale image is assigned to one of 82 classes containing digits, operators, Greek letters, and mathematical functions.

Recognition is challenging because handwriting varies in stroke width, scale, placement, and style, while some symbols are visually similar. This repository covers dataset acquisition and organization, CNN training, model-weight storage, and image-level evaluation.

The repository does **not** implement complete mathematical-expression recognition or conversion to LaTeX.

## Handwritten Sample Examples

The custom set contains 15 handwritten images. The repository preserves the files but has no saved prediction log, so verified predictions cannot be displayed.

| | | | |
|:---:|:---:|:---:|:---:|
| <img src="validation_image/my_alpha.jpg" width="110"> | <img src="validation_image/my_beta.jpg" width="110"> | <img src="validation_image/my_cos.jpg" width="110"> | <img src="validation_image/my_Delta.jpg" width="110"> |
| **alpha** | **beta** | **cos** | **Delta** |
| <img src="validation_image/my_e.jpg" width="110"> | <img src="validation_image/my_exsits.jpg" width="110"> | <img src="validation_image/my_geq.jpg" width="110"> | <img src="validation_image/my_infty.jpg" width="110"> |
| **e** | **exists** *(filename: `my_exsits.jpg`)* | **geq** | **infty** |

Other samples include gamma, limit, logarithm, mu, not equal, sigma, and sine symbols.

## Dataset

The project uses the [Handwritten Mathematical Symbols dataset](https://www.kaggle.com/datasets/xainano/handwrittenmathsymbols) from Kaggle. The provided data is divided into 82 class directories representing symbols such as digits, `+`, `-`, `=`, `Delta`, `alpha`, `beta`, `cos`, `infty`, and `sqrt`.

| Dataset Information | Value |
|---|---:|
| Total images | 375,974 |
| Training images | 300,746 |
| Validation images | 75,228 |
| Training-validation split | 80/20 |
| Symbol categories | 82 |

## Data Preprocessing

The source code implements the following preprocessing pipeline:

1. Convert an image to grayscale with one output channel.
2. Resize it to $28 \times 28$ pixels.
3. Convert it to a PyTorch tensor.
4. Normalize values using mean `0.5` and standard deviation `0.5`.
5. Use `ImageFolder`, where directory names provide class labels.

```mermaid
flowchart LR
    A[Source Image] --> B[Grayscale]
    B --> C[Resize: 28 x 28]
    C --> D[ToTensor]
    D --> E[Normalize]
    E --> F[ImageFolder]
    F --> G[DataLoader]
```

`organize_dataset.py` randomly splits each class independently: 80% is copied to `datasets/train` and 20% to `datasets/validation`. The dataset files are not included in this repository.

## Model Architecture

The CNN contains six $3 \times 3$ convolutional layers, batch normalization, ReLU activations, two $2 \times 2$ max-pooling operations, flattening, and a linear classifier. Convolutions do not use explicit padding.

| Stage | Input channels | Output channels | Kernel / operation | Activation | Batch normalization | Spatial size |
|---|---:|---:|---|---|---|---:|
| Conv 1 | 1 | 32 | $3 \times 3$ convolution | ReLU | BatchNorm2d(32) | $26 \times 26$ |
| Conv 2 | 32 | 32 | $3 \times 3$ convolution | ReLU | BatchNorm2d(32) | $24 \times 24$ |
| Conv 3 | 32 | 32 | $3 \times 3$ convolution | ReLU | BatchNorm2d(32) | $22 \times 22$ |
| Max Pool 1 | 32 | 32 | $2 \times 2$ pooling | — | — | $11 \times 11$ |
| Conv 4 | 32 | 64 | $3 \times 3$ convolution | ReLU | BatchNorm2d(64) | $9 \times 9$ |
| Conv 5 | 64 | 64 | $3 \times 3$ convolution | ReLU | BatchNorm2d(64) | $7 \times 7$ |
| Conv 6 | 64 | 64 | $3 \times 3$ convolution | ReLU | BatchNorm2d(64) | $5 \times 5$ |
| Max Pool 2 | 64 | 64 | $2 \times 2$ pooling | — | — | $2 \times 2$ |
| Flatten | — | 256 features | $64 \times 2 \times 2$ | — | — | 256 values |
| Fully connected | 256 | 82 | Linear | Softmax outside `forward()` | — | 82 logits |

```mermaid
flowchart TD
    I[28 x 28 x 1] --> C1[Conv 32]
    C1 --> C2[Conv 32]
    C2 --> C3[Conv 32]
    C3 --> P1[MaxPool]
    P1 --> C4[Conv 64]
    C4 --> C5[Conv 64]
    C5 --> C6[Conv 64]
    C6 --> P2[MaxPool]
    P2 --> F[Flatten: 256]
    F --> FC[Linear: 256 to 82]
    FC --> O[82 logits -> Softmax -> Argmax]
```

Batch normalization stabilizes each convolutional feature stage, pooling reduces spatial dimensions, and the linear layer produces one output score per class.

## Model Training

Training uses PyTorch cross-entropy loss and Adam. The training DataLoader shuffles samples and uses eight workers.

| Hyperparameter | Implementation |
|---|---|
| Learning rate | `0.001` |
| Batch size | `128` |
| Epochs | `10` |
| Optimizer | Adam |
| Loss function | Cross Entropy Loss |
| Input dimensions | $1 \times 28 \times 28$ |
| Output classes | `82` |
| Hardware support | CUDA when available; otherwise CPU |

For each batch, the script resets gradients, performs a forward pass, calculates loss, backpropagates, and updates parameters. The saved state dictionary is [`models/CNN-weights-1.pt`](models/CNN-weights-1.pt), and validation loads it with `torch.load(..., map_location=network.device)`.

| Epoch | Recorded training accuracy |
|---:|---:|
| 0 | 87.7% |
| 1 | 93.5% |
| 2 | 94.8% |
| 3 | 95.7% |
| 4 | 96.4% |
| 5 | 96.9% |
| 6 | 97.4% |
| 7 | 97.8% |
| 8 | 98.0% |
| 9 | 98.2% |

The notebook reports 2,350 training batches. These are training accuracies, not independent test metrics.

## Model Evaluation

`CNNvalidation.py` evaluates the `datasets/validation` loader and separately processes 15 custom image files. The custom script derives ground-truth labels from filenames and does not preserve per-image predictions.

The historical custom-image result reports **12 correct predictions out of 15**. It should be considered archived rather than independently verified. The filename `my_exsits.jpg` is inconsistent with the likely label `exists`, and the notebook contains no saved validation metric or custom prediction log. Therefore, this repository does not provide sufficient evidence to claim strong generalization.

## Limitations and Future Improvements

- The organized dataset and original 80/20 split are not included.
- The custom sample labels depend on filenames rather than a verified label file.
- The archived notebook does not preserve an independent validation metric or per-image predictions.
- A subsequent audit of the archived dataset found substantial exact-image overlap between training and validation sets. This weakens interpretation of validation accuracy because duplicated images can inflate or bias overlap-based evaluation; the audit does **not** prove that the original training run used exactly this split.

Future work should use deduplication and leakage-free, ideally writer-disjoint, splits, add data augmentation, evaluate independent handwritten samples, and report per-class precision, recall, confusion matrices, and confidence intervals. These are proposed improvements rather than completed capabilities.

## Repository Structure

```text
handwritten-math-symbol-recognition/
├── src/
│   ├── CNNvalidation.py
│   ├── cnn_model_original.py
│   ├── hanwritten math symbol.py
│   └── organize_dataset.py
├── models/
│   └── CNN-weights-1.pt
├── notebooks/
│   └── training_results.ipynb
├── validation_image/
├── README.md
```

| Path | Purpose |
|---|---|
| [`src/cnn_model_original.py`](src/cnn_model_original.py) | CNN architecture, data loading, training, testing, and weight saving. |
| [`src/CNNvalidation.py`](src/CNNvalidation.py) | Loads weights and evaluates custom handwritten images. |
| [`src/organize_dataset.py`](src/organize_dataset.py) | Performs the 80/20 class-wise dataset split. |
| [`src/hanwritten math symbol.py`](src/hanwritten%20math%20symbol.py) | Downloads and extracts the Kaggle dataset. |
| [`models/CNN-weights-1.pt`](models/CNN-weights-1.pt) | Saved PyTorch state dictionary. |
| [`notebooks/training_results.ipynb`](notebooks/training_results.ipynb) | Training run and recorded epoch outputs. |
| [`validation_image/`](validation_image/) | Original handwritten sample images. |

## Technologies

- **Language:** Python
- **Deep learning:** PyTorch, Torchvision
- **Scientific/data:** NumPy
- **Image tools:** PIL/Pillow
- **Visualization:** Matplotlib
- **Notebooks:** Jupyter Notebook
- **Data acquisition:** Kaggle API
- **Version control:** Git and GitHub
