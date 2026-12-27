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

This project applies a convolutional neural network (CNN) implemented in PyTorch to classify individual handwritten mathematical symbols. Each $28 \times 28$ grayscale image is mapped to one of 82 symbol classes, including digits, operators, Greek letters, and named mathematical functions.

Handwriting introduces variation in stroke width, scale, placement, and style. Some classes are also visually similar, making preprocessing and feature extraction important parts of the classification task.

The repository includes dataset acquisition and organization, model training, saved weights, and image-level evaluation for individual symbols.

## Handwritten Sample Examples

| | | | | |
|:---:|:---:|:---:|:---:|:---:|
| <img src="validation_image/my_alpha.jpg" width="110" alt="Alpha handwritten sample"> | <img src="validation_image/my_beta.jpg" width="110" alt="Beta handwritten sample"> | <img src="validation_image/my_gamma.jpg" width="110" alt="Gamma handwritten sample"> | <img src="validation_image/my_Delta.jpg" width="110" alt="Delta handwritten sample"> | <img src="validation_image/my_e.jpg" width="110" alt="e handwritten sample"> |
| **α** | **β** | **γ** | **Δ** | **e** |
| <img src="validation_image/my_cos.jpg" width="110" alt="Cosine handwritten sample"> | <img src="validation_image/my_infty.jpg" width="110" alt="Infinity handwritten sample"> | <img src="validation_image/my_sigma.jpg" width="110" alt="Sigma handwritten sample"> | <img src="validation_image/my_exsits.jpg" width="110" alt="Exists handwritten sample"> | <img src="validation_image/my_geq.jpg" width="110" alt="Greater than or equal handwritten sample"> |
| **cos** | **∞** | **σ** | **∃** | **≥** |
| <img src="validation_image/my_lim.jpg" width="110" alt="Limit handwritten sample"> | <img src="validation_image/my_log.jpg" width="110" alt="Logarithm handwritten sample"> | <img src="validation_image/my_mu.jpg" width="110" alt="Mu handwritten sample"> | <img src="validation_image/my_neq.jpg" width="110" alt="Not equal handwritten sample"> | <img src="validation_image/my_sin.jpg" width="110" alt="Sine handwritten sample"> |
| **lim** | **log** | **μ** | **≠** | **sin** |

## Dataset

The project uses the [Handwritten Mathematical Symbols dataset](https://www.kaggle.com/datasets/xainano/handwrittenmathsymbols) from Kaggle. The data contains 82 symbol categories covering digits, arithmetic and comparison operators, Greek letters, and mathematical functions.

| Dataset information | Value |
|---|---:|
| Total images | 375,974 |
| Training images | 300,746 |
| Validation images | 75,228 |
| Training-validation split | 80/20 |
| Symbol categories | 82 |

## Data Preprocessing

The training and validation pipelines apply the same transformations:

1. Convert images to grayscale with one channel.
2. Resize them to $28 \times 28$ pixels.
3. Convert the images to PyTorch tensors.
4. Normalize pixel values with mean `0.5` and standard deviation `0.5`.
5. Use `ImageFolder` to assign class labels from directory names.

```mermaid
flowchart LR
    A[Source Image] --> B[Grayscale]
    B --> C[Resize to 28 x 28]
    C --> D[ToTensor]
    D --> E[Normalize]
    E --> F[ImageFolder]
    F --> G[DataLoader]
```

`organize_dataset.py` creates an 80/20 class-wise split by randomly assigning 80% of each class's images to `datasets/train` and the remaining 20% to `datasets/validation`.

## Model Architecture

The model is a six-convolution CNN followed by a fully connected classifier. $3 \times 3$ convolutions extract local stroke features, batch normalization stabilizes activation distributions, ReLU introduces nonlinearity, and $2 \times 2$ pooling reduces spatial dimensions while retaining salient features.

| Stage | Input channels | Output channels | Kernel / operation | Activation | Batch normalization | Spatial size |
|---|---:|---:|---|---|---|---:|
| Conv 1 | 1 | 32 | $3 \times 3$, no explicit padding | ReLU | BatchNorm2d(32) | $26 \times 26$ |
| Conv 2 | 32 | 32 | $3 \times 3$, no explicit padding | ReLU | BatchNorm2d(32) | $24 \times 24$ |
| Conv 3 | 32 | 32 | $3 \times 3$, no explicit padding | ReLU | BatchNorm2d(32) | $22 \times 22$ |
| Max Pool 1 | 32 | 32 | $2 \times 2$ pooling | — | — | $11 \times 11$ |
| Conv 4 | 32 | 64 | $3 \times 3$, no explicit padding | ReLU | BatchNorm2d(64) | $9 \times 9$ |
| Conv 5 | 64 | 64 | $3 \times 3$, no explicit padding | ReLU | BatchNorm2d(64) | $7 \times 7$ |
| Conv 6 | 64 | 64 | $3 \times 3$, no explicit padding | ReLU | BatchNorm2d(64) | $5 \times 5$ |
| Max Pool 2 | 64 | 64 | $2 \times 2$ pooling | — | — | $2 \times 2$ |
| Flatten | — | 256 features | $64 \times 2 \times 2$ | — | — | 256 values |
| Fully connected | 256 | 82 | Linear classifier | Softmax is applied after `forward()` | — | 82 logits |

```mermaid
flowchart TD
    I["28 x 28 grayscale image"]
    I --> C1["Conv 1: 32 channels<br/>BatchNorm + ReLU"]
    C1 --> C2["Conv 2: 32 channels<br/>BatchNorm + ReLU"]
    C2 --> C3["Conv 3: 32 channels<br/>BatchNorm + ReLU"]
    C3 --> P1["MaxPool 1: 2 x 2"]
    P1 --> C4["Conv 4: 64 channels<br/>BatchNorm + ReLU"]
    C4 --> C5["Conv 5: 64 channels<br/>BatchNorm + ReLU"]
    C5 --> C6["Conv 6: 64 channels<br/>BatchNorm + ReLU"]
    C6 --> P2["MaxPool 2: 2 x 2"]
    P2 --> F["Flatten: 256 features"]
    F --> FC["Linear: 256 -> 82"]
    FC --> O["82 logits, softmax probabilities, and argmax prediction"]
```

The flattened feature vector is passed to a 256-to-82 linear layer. The highest-scoring class is selected as the predicted symbol.

## Model Training

Training uses PyTorch cross-entropy loss and Adam. The training `DataLoader` shuffles samples and uses eight workers.

| Hyperparameter | Value |
|---|---|
| Learning rate | `0.001` |
| Batch size | `128` |
| Epochs | `10` |
| Optimizer | Adam |
| Loss function | Cross Entropy Loss |
| Input dimensions | $1 \times 28 \times 28$ |
| Output classes | `82` |
| Hardware support | CUDA when available; otherwise CPU |

The training loop resets gradients, performs a forward pass, calculates loss, backpropagates, and updates parameters. The saved state dictionary is [`models/CNN-weights-1.pt`](models/CNN-weights-1.pt); the validation script restores it with `torch.load(..., map_location=network.device)`.

| Epoch | Recorded training accuracy |
|---:|---:|
| 1 | 87.7% |
| 2 | 93.5% |
| 3 | 94.8% |
| 4 | 95.7% |
| 5 | 96.4% |
| 6 | 96.9% |
| 7 | 97.4% |
| 8 | 97.8% |
| 9 | 98.0% |
| 10 | 98.2% |

```mermaid
xychart-beta
    title "Recorded Training Accuracy"
    x-axis [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    y-axis "Accuracy" 85 --> 100
    line [87.7, 93.5, 94.8, 95.7, 96.4, 96.9, 97.4, 97.8, 98.0, 98.2]
```

The notebook reports 2,350 training batches. This progression represents mean batch training accuracy and should not be interpreted as test accuracy.

## Model Evaluation

The project distinguishes training, validation, and custom-sample evaluation:

| Evaluation context | Result |
|---|---|
| Recorded training accuracy, epoch 10 | 98.2% |
| Validation loader | Evaluated by `_test()` without a preserved final metric |
| Custom handwritten samples | Historical result requires verification |

The original custom-image evaluation used 15 images with filename-derived labels.

| Custom evaluation metric | Historical result |
|---|---:|
| Total samples | 15 |
| Originally recorded correct predictions | 12 |
| Originally recorded accuracy | 80% |

This historical 80% result requires verification because `my_exsits.jpg` has a potentially inconsistent filename label relative to `exists`.

## Limitations and Future Improvements

A subsequent audit of the archived dataset found substantial exact-image overlap between training and validation sets. This weakens confidence in validation reliability because duplicated examples can leak between splits. The audit does not assume that the original training run used exactly the same archived split.

The custom handwritten evaluation is also limited to 15 samples, and the reproduction details for its exact label and prediction records are not fully preserved.

Future improvements:

- Dataset deduplication
- Leakage-free dataset splitting
- Data augmentation
- Independent handwritten sample evaluation
- Confusion matrices and class-level performance metrics
- Hyperparameter tuning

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
| [`src/cnn_model_original.py`](src/cnn_model_original.py) | CNN architecture, data loading, training, testing, and weight saving |
| [`src/CNNvalidation.py`](src/CNNvalidation.py) | Loads saved weights and evaluates custom handwritten images |
| [`src/organize_dataset.py`](src/organize_dataset.py) | Creates the 80/20 class-wise training and validation split |
| [`src/hanwritten math symbol.py`](src/hanwritten%20math%20symbol.py) | Downloads and extracts the Kaggle dataset |
| [`models/CNN-weights-1.pt`](models/CNN-weights-1.pt) | Saved PyTorch state dictionary |
| [`notebooks/training_results.ipynb`](notebooks/training_results.ipynb) | Training run and recorded epoch outputs |
| [`validation_image/`](validation_image/) | Original handwritten sample images |

## Technologies

- **Language:** Python
- **Deep learning:** PyTorch, Torchvision
- **Scientific/data:** NumPy
- **Image processing:** PIL/Pillow
- **Visualization:** Matplotlib
- **Notebooks:** Jupyter Notebook
- **Data acquisition:** Kaggle API
- **Version control:** Git and GitHub
