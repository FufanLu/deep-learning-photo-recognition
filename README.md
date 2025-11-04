# Deep Learning Photo Recognition Project

A comprehensive Convolutional Neural Network (CNN) implementation for object detection and image classification using PyTorch.

## Features

- **Multiple CNN Architectures**: ResNet50, VGG16, EfficientNet, Custom CNN
- **Advanced Data Augmentation**: Using Albumentations for robust augmentation
- **Transfer Learning**: Pre-trained models with fine-tuning capability
- **Training Monitoring**: TensorBoard integration for real-time metrics
- **Early Stopping**: Automatic training termination to prevent overfitting
- **Comprehensive Evaluation**: Accuracy, Precision, Recall, F1-Score, Confusion Matrix

## Technologies

- **Python 3.8+**
- **PyTorch** - Deep learning framework
- **torchvision** - Pre-trained models and transforms
- **OpenCV** - Image processing
- **Albumentations** - Advanced augmentation
- **TensorBoard** - Training visualization

## Project Structure
```
deep-learning-photo-recognition/
├── data/
│   ├── raw/              # Original dataset
│   ├── processed/        # Preprocessed images
│   └── augmented/        # Augmented images
├── models/               # Saved model checkpoints
├── src/
│   ├── preprocessing/
│   │   ├── data_loader.py
│   │   └── augmentation.py
│   ├── training/
│   │   ├── model.py
│   │   └── trainer.py
│   └── evaluation/
│       └── evaluator.py
├── results/
│   ├── plots/
│   └── metrics/
├── notebooks/            # Jupyter notebooks for exploration
├── deployment/           # Deployment scripts
├── config.yaml           # Configuration file
├── main.py              # Main training script
├── requirements.txt
└── README.md
```

## Installation
```bash
# Clone the repository
git clone <your-repo-url>
cd deep-learning-photo-recognition

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Dataset Preparation

Organize your dataset in the following structure:
```
data/raw/
├── class1/
│   ├── img001.jpg
│   ├── img002.jpg
│   └── ...
├── class2/
│   ├── img001.jpg
│   └── ...
└── classN/
    └── ...
```

## Configuration

Edit `config.yaml` to customize:

- Model architecture (ResNet50, VGG16, EfficientNet, CustomCNN)
- Training parameters (batch size, learning rate, epochs)
- Data augmentation techniques
- Input image size
- Number of classes

## Usage

### Training
```bash
# Start training
python main.py

# Monitor training with TensorBoard
tensorboard --logdir=logs/
```

### Evaluation

The evaluation automatically runs after training and generates:
- Accuracy, Precision, Recall, F1-Score
- Confusion Matrix
- Classification Report
- Saved results in `results/` directory

## Data Augmentation

The project implements comprehensive augmentation:

- Horizontal/Vertical Flips
- Random Rotation
- Color Jittering (Brightness, Contrast)
- Gaussian Noise
- Zoom and Scale
- Normalization with ImageNet statistics

## Model Architectures

### 1. ResNet50 (Recommended)
- Pre-trained on ImageNet
- 50 layers deep
- Residual connections for better gradient flow

### 2. VGG16
- Classic architecture
- 16 layers
- Good for feature extraction

### 3. EfficientNet-B0
- State-of-the-art efficiency
- Compound scaling
- Best accuracy per FLOPS

### 4. Custom CNN
- Built from scratch
- 4 convolutional blocks
- Fully connected layers with dropout

## Training Features

- **Early Stopping**: Prevents overfitting
- **Learning Rate Scheduling**: ReduceLROnPlateau
- **Gradient Clipping**: Prevents exploding gradients
- **Batch Normalization**: Stable training
- **Dropout**: Regularization

## Results Visualization

The project generates:
- Training/Validation loss curves
- Accuracy plots
- Confusion matrix heatmap
- Per-class performance metrics

## Example Results
```
Test Results:
Accuracy: 0.9542
Precision: 0.9521
Recall: 0.9542
F1-Score: 0.9531

Classification Report:
              precision    recall  f1-score   support

      class1       0.96      0.95      0.96       150
      class2       0.94      0.96      0.95       140
      ...
```

## Deployment
```bash
# Save model for deployment
python deployment/export_model.py

# Run inference API
python deployment/api.py
```

## Best Practices

1. **Data Quality**: Ensure high-quality, diverse training data
2. **Augmentation**: Use appropriate augmentation for your domain
3. **Transfer Learning**: Start with pre-trained weights
4. **Validation**: Always use separate validation set
5. **Monitoring**: Watch for overfitting using TensorBoard

## Troubleshooting

### Out of Memory
- Reduce batch size in `config.yaml`
- Use smaller image size
- Enable gradient accumulation

### Poor Performance
- Increase augmentation
- Try different model architecture
- Adjust learning rate
- Check data quality and balance

## GPU Support

The project automatically uses GPU if available:
```python
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
```

## Requirements

- Python 3.8+
- CUDA-capable GPU (recommended)
- 8GB+ RAM
- Storage for dataset and models

## Future Enhancements

- [ ] Object detection with YOLO/Faster R-CNN
- [ ] Multi-GPU training support
- [ ] Model quantization for mobile deployment
- [ ] Real-time inference optimization
- [ ] Web interface for predictions

## License

Personal project - All rights reserved

## Author

[Your Name]

## Acknowledgments

- PyTorch team for the excellent framework
- torchvision for pre-trained models
- Albumentations for augmentation library

---

Built with ❤️ using PyTorch
