"""
CIFAR-10 dataset loader
10 classes: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck
"""
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader


def load_cifar10(config):
    """Load CIFAR-10 dataset"""
    
    # Training transforms with augmentation
    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    # Test transforms without augmentation
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    # Download and load training data
    print('Downloading CIFAR-10 dataset...')
    train_dataset = torchvision.datasets.CIFAR10(
        root='./data/raw',
        train=True,
        download=True,
        transform=train_transform
    )
    
    # Download and load test data
    test_dataset = torchvision.datasets.CIFAR10(
        root='./data/raw',
        train=False,
        download=True,
        transform=test_transform
    )
    
    # Split train into train and validation
    train_size = int(0.8 * len(train_dataset))
    val_size = len(train_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        train_dataset, [train_size, val_size]
    )
    
    # Create data loaders
    batch_size = config['training']['batch_size']
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2
    )
    
    class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                   'dog', 'frog', 'horse', 'ship', 'truck']
    
    print('CIFAR-10 dataset loaded successfully!')
    
    return train_loader, val_loader, test_loader, class_names
