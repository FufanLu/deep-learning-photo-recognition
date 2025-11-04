"""
Data augmentation techniques for enhancing model generalization
"""
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import numpy as np


class DataAugmentation:
    """Advanced data augmentation using Albumentations"""
    
    def __init__(self, config):
        self.config = config
        self.augmentation = self._create_augmentation()
    
    def _create_augmentation(self):
        """Create augmentation pipeline"""
        
        augmentations = []
        
        if self.config['augmentation']['horizontal_flip']:
            augmentations.append(A.HorizontalFlip(p=0.5))
        
        if self.config['augmentation']['vertical_flip']:
            augmentations.append(A.VerticalFlip(p=0.5))
        
        augmentations.extend([
            A.Rotate(
                limit=self.config['augmentation']['rotation_range'],
                p=0.5
            ),
            A.RandomBrightnessContrast(
                brightness_limit=0.2,
                contrast_limit=0.2,
                p=0.5
            ),
            A.GaussNoise(p=0.3 if self.config['augmentation']['noise'] else 0),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            ToTensorV2()
        ])
        
        return A.Compose(augmentations)
    
    def __call__(self, image):
        """Apply augmentation to image"""
        if isinstance(image, np.ndarray):
            augmented = self.augmentation(image=image)
            return augmented['image']
        return image
