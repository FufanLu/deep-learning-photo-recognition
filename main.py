"""
Main training script for Deep Learning Photo Recognition
Using CIFAR-10 dataset with MPS support for Apple Silicon
"""
import yaml
import torch
from src.preprocessing.cifar10_loader import load_cifar10
from src.training.model import CNNModel
from src.training.trainer import Trainer
from src.evaluation.evaluator import Evaluator
import os


def load_config(config_path='config.yaml'):
    """Load configuration file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def get_device():
    """Get the best available device (MPS > CUDA > CPU)"""
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("✓ Using Apple Silicon GPU (MPS)")
        return device
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print("✓ Using NVIDIA GPU (CUDA)")
        return device
    else:
        device = torch.device("cpu")
        print("⚠ Using CPU (slower)")
        return device


def main():
    # Load configuration
    config = load_config()
    
    # Update config for CIFAR-10
    config['model']['num_classes'] = 10
    config['model']['input_size'] = [32, 32]
    
    # Set device (MPS for Apple Silicon)
    device = get_device()
    
    # Load CIFAR-10 dataset
    print('\nLoading CIFAR-10 dataset...')
    train_loader, val_loader, test_loader, class_names = load_cifar10(config)
    
    print(f'Training samples: {len(train_loader.dataset)}')
    print(f'Validation samples: {len(val_loader.dataset)}')
    print(f'Test samples: {len(test_loader.dataset)}')
    print(f'Classes: {class_names}')
    
    # Create model
    print('\nCreating model...')
    model = CNNModel.create_model(config)
    print(f'Model: {config["model"]["name"]}')
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Total parameters: {total_params:,}')
    print(f'Trainable parameters: {trainable_params:,}')
    
    # Create trainer
    trainer = Trainer(model, config, device)
    
    # Start training
    print('\n' + '='*50)
    print(f'Starting training on {device}...')
    print('='*50)
    trainer.train(train_loader, val_loader)
    
    # Evaluation
    print('\n' + '='*50)
    print('Evaluating model on test set...')
    print('='*50)
    evaluator = Evaluator(model, device)
    results = evaluator.evaluate(test_loader, class_names)
    
    print('\n' + '='*50)
    print('Training complete!')
    print('='*50)
    print(f'Best model saved at: {config["output"]["model_save_path"]}best_model.pth')
    print(f'Results saved at: {config["output"]["results_path"]}')
    print(f'Training logs saved at: {config["output"]["logs_path"]}training_log.json')


if __name__ == '__main__':
    main()
