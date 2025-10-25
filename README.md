# 🐱🐶 Cat vs Dog Image Classifier

A Convolutional Neural Network (CNN) based image classification project that distinguishes between cats and dogs using TensorFlow and the CIFAR-10 dataset.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)
![License](https://img.shields.io/badge/License-MIT-green)

## 📋 Project Overview

This project implements a deep learning model that can accurately classify images as either cats or dogs. The model is trained on a subset of the CIFAR-10 dataset, using advanced CNN architecture with multiple convolutional layers, pooling, and dropout for regularization.

### Key Features

- **Binary Image Classification**: Distinguishes between cats and dogs
- **CNN Architecture**: 3 convolutional blocks with MaxPooling
- **Data Visualization**: Sample images and prediction results
- **Training Metrics**: Accuracy and loss plots over epochs
- **Model Evaluation**: Test accuracy and visual predictions
- **Dropout Regularization**: Prevents overfitting (50% dropout rate)

## 🎯 Model Architecture

```
Input (32x32x3 RGB images)
    ↓
Conv2D (32 filters, 3x3) + ReLU
    ↓
MaxPooling2D (2x2)
    ↓
Conv2D (64 filters, 3x3) + ReLU
    ↓
MaxPooling2D (2x2)
    ↓
Conv2D (64 filters, 3x3) + ReLU
    ↓
Flatten
    ↓
Dense (64 units) + ReLU
    ↓
Dropout (0.5)
    ↓
Dense (1 unit) + Sigmoid
    ↓
Output (Cat or Dog)
```

## 🚀 Getting Started

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Installation

1. Clone the repository:
```bash
git clone https://github.com/Hashim-69/cat-dog-image-classifier.git
cd cat-dog-image-classifier
```

2. Install required packages:
```bash
pip install tensorflow numpy matplotlib pillow
```

### Running the Project

```bash
python image-classification.py
```

## 📊 Dataset

The project uses a filtered subset of the **CIFAR-10 dataset**:
- **Training samples**: ~10,000 images (cats and dogs)
- **Test samples**: ~2,000 images (cats and dogs)
- **Image size**: 32x32 pixels (RGB)
- **Classes**: 
  - Class 0: Cat
  - Class 1: Dog

## 🎓 Training Details

- **Optimizer**: Adam
- **Loss Function**: Binary Crossentropy
- **Epochs**: 20
- **Batch Size**: 32
- **Validation Split**: 20%
- **Data Normalization**: Pixel values scaled to [0, 1]

## 📈 Results

The model achieves competitive accuracy on the test set. Training and validation metrics are visualized in real-time, showing:
- Accuracy progression over epochs
- Loss reduction over epochs
- Visual predictions with correct/incorrect classifications

## 🖼️ Output Examples

The script generates three visualization plots:

1. **Sample Training Images**: Displays 10 random training images with their labels
2. **Model Predictions**: Shows 10 test images with predicted vs actual labels (green for correct, red for incorrect)
3. **Training History**: Dual plots showing accuracy and loss curves for both training and validation sets

## 🛠️ Technologies Used

- **TensorFlow/Keras**: Deep learning framework
- **NumPy**: Numerical computations
- **Matplotlib**: Data visualization
- **Pillow**: Image processing

## 📝 Code Structure

The project follows a clear 12-step workflow:

1. Library installation and imports
2. Dataset loading (CIFAR-10)
3. Data filtering (cats and dogs only)
4. Sample visualization
5. Data normalization
6. CNN model construction
7. Model compilation
8. Data augmentation setup
9. Model training
10. Model evaluation
11. Prediction visualization
12. Training history plots

## 🔮 Future Enhancements

- [ ] Implement data augmentation in training
- [ ] Add support for custom image uploads
- [ ] Increase image resolution for better accuracy
- [ ] Implement transfer learning (VGG16, ResNet)
- [ ] Add model checkpointing and early stopping
- [ ] Deploy as a web application
- [ ] Expand to multi-class classification (more animals)

## 👨‍💻 Author

**Muhammad Hashim Nawaz**

[![Instagram](https://img.shields.io/badge/Instagram-@__hsh1m__-E4405F?style=flat&logo=instagram&logoColor=white)](https://instagram.com/_hsh1m_)

## 🤖 Project Upload

This project was uploaded to GitHub by **Claude AI** (Anthropic) using the **MCP (Model Context Protocol)**. The MCP enables seamless integration between AI assistants and development tools, allowing for automated repository management and code deployment.

## 📄 License

This project is open source and available under the MIT License.

## 🙏 Acknowledgments

- CIFAR-10 dataset creators
- TensorFlow/Keras community
- Anthropic's Claude AI for project deployment

---

⭐ If you found this project helpful, please consider giving it a star!

💬 Feel free to reach out for questions or collaborations!