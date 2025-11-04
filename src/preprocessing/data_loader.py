"""
Data loading and preprocessing module
"""
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import os
import numpy as np


class ImageDataset(Dataset):
    """Custom Dataset for loading images"""
    
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')
        label = self.labels[idx]
        
        if self.transform:
            image = self.transform(image)
        
        return image, label


def get_transforms(config, mode='train'):
    """Get data augmentation transforms"""
    
    if mode == 'train':
        return transforms.Compose([
            transforms.Resize(tuple(config['model']['input_size'])),
            transforms.RandomHorizontalFlip(
                p=0.5 if config['augmentation']['horizontal_flip'] else 0
            ),
            transforms.RandomRotation(config['augmentation']['rotation_range']),
            transforms.ColorJitter(
                brightness=config['augmentation']['brightness_range']
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
    else:
        return transforms.Compose([
            transforms.Resize(tuple(config['model']['input_size'])),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])


def create_data_loaders(train_dataset, val_dataset, test_dataset, config):
    """Create data loaders for training, validation, and testing"""
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=True,
        num_workers=4
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=4
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=4
    )
    
    return train_loader, val_loader, test_loader
