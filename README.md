# Deep Learning Lab: Fashion-MNIST Classification with a Neural Network (TensorFlow / Keras)

This project is a deep learning lab assignment. We build a fully connected neural network (ANN) with TensorFlow/Keras to classify clothing images from the **Fashion-MNIST** dataset, then compare several architectures.

## Project contents

```
.
├── main.py             # Baseline model: loading, training, evaluation, prediction
├── experiments.py      # Section 3: comparison of the 4 architectures (A, B, C, D)
├── data/               # Lab data files
├── requirements.txt    # Python dependencies
└── README.md
```

## What was done

### 1. Baseline model (`main.py`)

- Loading Fashion-MNIST (60,000 training images, 10,000 test images, 10 classes, 28×28 images).
- Visualization of sample images.
- Preprocessing: pixel normalization between 0 and 1, then flattening the images into vectors of 784 values.
- Architecture: `784 → 128 → 64 → 10` (ReLU activation, softmax output).
- Compilation with the Adam optimizer and the `sparse_categorical_crossentropy` loss.
- Training for 10 epochs (batch size 32, 20% of the data used for validation).
- Learning curves, evaluation on the test set, and a prediction example.

### 2. Architecture experiments (`experiments.py`)

Four architectures are trained with exactly the same hyperparameters (only the architecture changes):

| Model | Architecture | Trainable parameters |
|---|---|---|
| A | 784 → 32 → 10 | 25,450 |
| B | 784 → 128 → 10 | 101,770 |
| C | 784 → 128 → 64 → 10 | 109,386 |
| D | 784 → 256 → 128 → 64 → 10 | 242,762 |

For each model, the script compares:

- the **test accuracy**,
- the **training time**,
- the **number of trainable parameters**,
- **overfitting** (gap between training and validation accuracy, loss curves).

The script prints a summary table and generates three images: `learning_curves.png`, `loss_curves.png` and `comparison.png`.

## Download the project

**Option 1: with Git**

```bash
git clone https://github.com/Lisette8/Artificial-Neural-Network.git
cd Artificial-Neural-Network
```

## Technologies

- Python
- TensorFlow / Keras
- NumPy, Matplotlib, Pandas
