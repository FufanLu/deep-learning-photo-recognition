"""
CNN Model architectures for image classification
"""
import torch
import torch.nn as nn
import torchvision.models as models


class CNNModel:
    """Factory class for creating CNN models"""
    
    @staticmethod
    def create_model(config):
        """Create model based on configuration"""
        
        model_name = config['model']['name']
        num_classes = config['model']['num_classes']
        pretrained = config['model']['pretrained']
        
        if model_name == 'ResNet50':
            model = models.resnet50(pretrained=pretrained)
            model.fc = nn.Linear(model.fc.in_features, num_classes)
        
        elif model_name == 'VGG16':
            model = models.vgg16(pretrained=pretrained)
            model.classifier[6] = nn.Linear(4096, num_classes)
        
        elif model_name == 'EfficientNet':
            model = models.efficientnet_b0(pretrained=pretrained)
            model.classifier[1] = nn.Linear(
                model.classifier[1].in_features,
                num_classes
            )
        
        elif model_name == 'CustomCNN':
            model = CustomCNN(num_classes)
        
        else:
            raise ValueError(f"Unknown model: {model_name}")
        
        return model


class CustomCNN(nn.Module):
    """Custom CNN architecture"""
    
    def __init__(self, num_classes):
        super(CustomCNN, self).__init__()
        
        self.features = nn.Sequential(
            # Conv Block 1
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Conv Block 2
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Conv Block 3
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Conv Block 4
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(512 * 14 * 14, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Linear(4096, num_classes)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x
