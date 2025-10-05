"""
Main training script for post-ACDF infection detection model.
"""

import argparse
import yaml
import torch
import torch.nn as nn
from pathlib import Path
from torch.utils.tensorboard import SummaryWriter
import numpy as np
import random

from src.data.dataloader import (
    CervicalSpineDataset,
    create_data_splits,
    create_kfold_splits,
    create_dataloaders,
    get_class_weights
)
from src.data.preprocessing import XRayPreprocessor
from src.data.augmentation import get_training_augmentation, get_validation_augmentation
from src.models.base_model import create_model
from src.training.losses import create_loss_function
from src.training.trainer import Trainer


def set_seed(seed: int):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train infection detection model')
    parser.add_argument('--config', type=str, default='configs/config.yaml',
                       help='Path to config file')
    parser.add_argument('--data_dir', type=str, default=None,
                       help='Override data directory')
    parser.add_argument('--annotations', type=str, default=None,
                       help='Override annotations file')
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint to resume training')
    parser.add_argument('--fold', type=int, default=None,
                       help='Cross-validation fold (0-4)')
    parser.add_argument('--device', type=str, default=None,
                       help='Device to use (cuda, mps, or cpu)')

    return parser.parse_args()


def main():
    """Main training function."""
    args = parse_args()

    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    # Override config with command line arguments
    if args.data_dir:
        config['data']['raw_data_dir'] = args.data_dir
    if args.annotations:
        config['data']['annotations_file'] = args.annotations
    if args.device:
        config['hardware']['device'] = args.device
    if args.fold is not None:
        config['training']['cross_validation']['fold'] = args.fold

    # Set seed
    set_seed(config['project']['random_seed'])

    # Device
    device = config['hardware']['device']
    if device == 'cuda' and not torch.cuda.is_available():
        device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    print(f"Using device: {device}")

    # Create output directories
    Path(config['paths']['model_save_dir']).mkdir(parents=True, exist_ok=True)
    Path(config['logging']['log_dir']).mkdir(parents=True, exist_ok=True)

    # Load data
    print("Loading data...")
    annotations_file = config['data']['annotations_file']
    data_dir = config['data']['raw_data_dir']

    # Create data splits
    if config['training'].get('cross_validation', {}).get('enabled', False):
        # K-fold cross-validation
        n_folds = config['training']['cross_validation']['n_folds']
        fold = config['training']['cross_validation']['fold']

        folds = create_kfold_splits(
            annotations_file,
            n_folds=n_folds,
            random_seed=config['project']['random_seed']
        )

        train_df, val_df = folds[fold]

        # Save fold splits
        train_df.to_csv(f'data/annotations/train_fold{fold}.csv', index=False)
        val_df.to_csv(f'data/annotations/val_fold{fold}.csv', index=False)

        train_annotations = f'data/annotations/train_fold{fold}.csv'
        val_annotations = f'data/annotations/val_fold{fold}.csv'
    else:
        # Simple train/val/test split
        train_df, val_df, test_df = create_data_splits(
            annotations_file,
            train_ratio=config['data']['train_ratio'],
            val_ratio=config['data']['val_ratio'],
            test_ratio=config['data']['test_ratio'],
            random_seed=config['project']['random_seed']
        )

        # Save splits
        train_df.to_csv('data/annotations/train_split.csv', index=False)
        val_df.to_csv('data/annotations/val_split.csv', index=False)
        test_df.to_csv('data/annotations/test_split.csv', index=False)

        train_annotations = 'data/annotations/train_split.csv'
        val_annotations = 'data/annotations/val_split.csv'

    # Create augmentation pipelines
    train_transform = get_training_augmentation(config['augmentation'])
    val_transform = get_validation_augmentation(config['augmentation'])

    # Create datasets
    train_dataset = CervicalSpineDataset(
        data_dir=data_dir,
        annotations_file=train_annotations,
        transform=train_transform,
        target_size=tuple(config['data']['target_size']),
        is_training=True
    )

    val_dataset = CervicalSpineDataset(
        data_dir=data_dir,
        annotations_file=val_annotations,
        transform=val_transform,
        target_size=tuple(config['data']['target_size']),
        is_training=False
    )

    # Create dataloaders
    dataloaders = create_dataloaders(
        train_dataset,
        val_dataset,
        batch_size=config['training']['batch_size'],
        num_workers=config['training']['num_workers'],
        pin_memory=config['training']['pin_memory']
    )

    train_loader = dataloaders['train']
    val_loader = dataloaders['val']

    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")

    # Create model
    print("Creating model...")
    model = create_model(config['model'])
    print(f"Model: {config['model']['architecture']}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Create loss function
    print("Creating loss function...")

    # Get class weights if using weighted loss
    if config['data'].get('balance_method') == 'weighted':
        class_weights = get_class_weights(annotations_file)
        config['training']['loss']['positive_class_weight'] = class_weights[1].item()

    criterion = create_loss_function(config['training']['loss'])

    # Create optimizer
    optimizer_name = config['training']['optimizer']['name'].lower()
    lr = config['training']['optimizer']['learning_rate']
    weight_decay = config['training']['optimizer']['weight_decay']

    if optimizer_name == 'adam':
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
            betas=config['training']['optimizer']['betas']
        )
    elif optimizer_name == 'adamw':
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay
        )
    elif optimizer_name == 'sgd':
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
            momentum=0.9
        )
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")

    # Create learning rate scheduler
    scheduler = None
    if config['training']['lr_scheduler']['enabled']:
        scheduler_name = config['training']['lr_scheduler']['name']

        if scheduler_name == 'reduce_on_plateau':
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode='min',
                patience=config['training']['lr_scheduler']['patience'],
                factor=config['training']['lr_scheduler']['factor'],
                min_lr=config['training']['lr_scheduler']['min_lr']
            )
        elif scheduler_name == 'cosine':
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=config['training']['num_epochs']
            )
        elif scheduler_name == 'step':
            scheduler = torch.optim.lr_scheduler.StepLR(
                optimizer,
                step_size=30,
                gamma=0.1
            )

    # TensorBoard
    writer = None
    if config['logging']['tensorboard']:
        log_dir = Path(config['logging']['log_dir']) / 'tensorboard'
        writer = SummaryWriter(log_dir)
        print(f"TensorBoard logs: {log_dir}")

    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        config=config['training'],
        device=device,
        scheduler=scheduler,
        writer=writer
    )

    # Resume from checkpoint if specified
    if args.resume:
        trainer.load_checkpoint(args.resume)
        print(f"Resumed from checkpoint: {args.resume}")

    # Train
    print("\nStarting training...")
    print("=" * 50)
    history = trainer.train()

    # Save final results
    import json
    results_path = Path(config['paths']['results_dir']) / 'training_history.json'
    results_path.parent.mkdir(parents=True, exist_ok=True)

    with open(results_path, 'w') as f:
        json.dump(history, f, indent=2)

    print(f"\nTraining history saved to {results_path}")

    # Close TensorBoard writer
    if writer:
        writer.close()

    print("\nTraining complete!")


if __name__ == "__main__":
    main()
