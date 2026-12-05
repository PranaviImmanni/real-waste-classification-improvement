# RealWaste Classification Improvement

This project investigates whether targeted oversampling and image augmentation can improve cardboard classification in the RealWaste landfill-waste dataset without reducing performance on the other material categories.

## Project Overview

The project uses transfer learning with the InceptionV3 convolutional neural network.

The models classify images into nine categories: cardboard, food organics, glass, metal, miscellaneous trash, paper, plastic, textile trash, and vegetation.

Because cardboard was one of the more difficult categories to classify, the training data included additional cardboard examples. Augmentation methods included horizontal flipping, rotation, shearing, distortion, and changes to brightness, contrast, and saturation. The validation and test sets were kept separate from these augmented training images.

## Dataset

The project uses the [RealWaste dataset](https://archive.ics.uci.edu/dataset/908/realwaste) from the UCI Machine Learning Repository. Images are converted to RGB, resized to 524 × 524 pixels, and normalized before training.

The data is organized into training, validation, and test folders. The project uses an approximate 70/20/10 split, with the exact image counts documented in the report.

The dataset is not included in this repository because of its size. Download it from UCI and place it in the expected dataset folders before running the scripts.

The modified dataset and trained model files are available in the project [Google Drive folder](https://drive.google.com/drive/folders/1YrSVJm1VJQ95-sAHUx8hAx8vFj6nAgMz?usp=sharing).

## Repository Contents

```text
.
├── README.md
└── notebooks/
    ├── InceptionV3_Final_Report.ipynb
    └── Trash_Augmentation_And_Inception_Training.ipynb
```

- `InceptionV3_Final_Report.ipynb` contains the final InceptionV3 analysis and reported results.
- `Trash_Augmentation_And_Inception_Training.ipynb` contains the augmentation and InceptionV3 training workflow.

## Evaluation

Models are evaluated using:

- Accuracy
- Precision
- Recall
- Class-specific results
- Confusion matrices

The main comparison is between cardboard performance and the performance of the remaining waste categories. Results are also compared with the original RealWaste study.

## Requirements

The project requires Python 3, TensorFlow, NumPy, OpenCV, Pillow, Augmentor, and Certifi. A GPU is recommended because training the CNN models is computationally intensive.

Example installation command:

```bash
pip install tensorflow numpy opencv-python pillow Augmentor certifi
```

Before running the scripts, update the dataset paths in the relevant Python file or notebook to match your local directory structure.

## References

Single, S., Iranmanesh, S., & Raad, R. (2023). *RealWaste: A Novel Real-Life Data Set for Landfill Waste Classification Using Deep Learning*. Information, 14(12), 633. [https://doi.org/10.3390/info14120633](https://doi.org/10.3390/info14120633)
