# Plankton image classification

Machine Learning project (3rd semester). Plankton images are classified with three different models, which are compared on the same data:

1. Decision tree (scikit-learn)
2. Feed-forward neural network (FFNN, PyTorch)
3. Convolutional neural network (CNN, PyTorch)

## Dataset

The dataset contains 124114 RGB images of plankton with 200 x 200 pixels, divided into 25 classes. The classes are very unbalanced (between 119 and 81523 images per class). The project uses the five most frequent classes (5, 6, 16, 20, 23).

The data is not part of this repository because of its size (about 14 GB). To run the notebook, place the two files in the folder `data/`:

```
data/
├── X_plancton.npy   # images, shape (124114, 120000), uint8, flattened 200 x 200 x 3
└── y_plancton.npy   # labels, shape (124114,), classes 0-24
```

## Setup

Python 3.12 is used. The required packages can be installed with:

```
pip install -r requirements.txt
```

The neural networks are trained on the GPU if one is available (CUDA or Apple Silicon/MPS), otherwise on the CPU.

## Repository structure

| File | Content |
|---|---|
| `Plancton_Project.ipynb` | Main notebook: data preparation, training and comparison of all three models |
| `archive/Plancton_Project_keras_2024.ipynb` | Earlier version of the project using Keras |
| `archive/Notizen_Plancton_Project.md` | Notes on the earlier version (errors and possible improvements) |

## Approach

- The image file is opened with `mmap_mode='r'`, so only the selected images are loaded into memory.
- From each of the five classes, 2500 images are randomly drawn (undersampling), which results in a balanced dataset of 12500 images.
- The images are downscaled to 64 x 64 pixels.
- The data is split into 70 % training, 15 % validation and 15 % test data (stratified). The validation data is used for choosing hyperparameters and early stopping, the test data only for the final comparison.
- The neural networks are trained with Adam and early stopping. The CNN additionally uses data augmentation (random flips and 90 degree rotations).

## Results

Results on the test data (1875 images):

| Model | Accuracy | Macro F1 |
|---|---|---|
| Decision tree (max_depth = 15) | 0.718 | 0.719 |
| FFNN | 0.846 | 0.846 |
| CNN | 0.942 | 0.942 |
