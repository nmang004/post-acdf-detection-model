"""
Training pipeline for infection prediction model.
Includes training loop, validation, and checkpointing.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from pathlib import Path
from typing import Dict, Optional, List
from tqdm import tqdm
import time


class Trainer:
    """Main training class."""

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        config: Dict,
        device: str = 'cuda',
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        writer: Optional[SummaryWriter] = None
    ):
        """
        Args:
            model: PyTorch model
            train_loader: Training data loader
            val_loader: Validation data loader
            criterion: Loss function
            optimizer: Optimizer
            config: Training configuration
            device: Device to train on
            scheduler: Learning rate scheduler
            writer: TensorBoard writer
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.config = config
        self.device = device
        self.scheduler = scheduler
        self.writer = writer

        # Training settings
        self.num_epochs = config.get('num_epochs', 100)
        self.gradient_clip = config.get('gradient_clip', 1.0)
        self.mixed_precision = config.get('mixed_precision', True)

        # Early stopping
        self.early_stopping_patience = config.get('early_stopping', {}).get('patience', 20)
        self.early_stopping_monitor = config.get('early_stopping', {}).get('monitor', 'val_loss')
        self.early_stopping_mode = config.get('early_stopping', {}).get('mode', 'min')

        # Checkpointing
        self.checkpoint_dir = Path(config.get('paths', {}).get('model_save_dir', 'models/saved_models'))
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Mixed precision scaler
        self.scaler = torch.cuda.amp.GradScaler() if self.mixed_precision else None

        # Tracking
        self.best_metric = float('inf') if self.early_stopping_mode == 'min' else float('-inf')
        self.patience_counter = 0
        self.epoch = 0
        self.global_step = 0

        # History
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'val_auc': [],
            'learning_rate': []
        }

    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()

        total_loss = 0.0
        num_batches = 0

        pbar = tqdm(self.train_loader, desc=f'Epoch {self.epoch}/{self.num_epochs} [Train]')

        for batch_idx, batch in enumerate(pbar):
            # Get data
            images = batch['image'].to(self.device)
            labels = batch['label'].to(self.device)

            # Zero gradients
            self.optimizer.zero_grad()

            # Forward pass with mixed precision
            if self.mixed_precision:
                with torch.cuda.amp.autocast():
                    outputs = self.model(images)
                    loss = self.criterion(outputs, labels)

                # Backward pass
                self.scaler.scale(loss).backward()

                # Gradient clipping
                if self.gradient_clip > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip)

                # Optimizer step
                self.scaler.step(self.optimizer)
                self.scaler.update()

            else:
                # Standard training
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)

                loss.backward()

                if self.gradient_clip > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip)

                self.optimizer.step()

            # Update metrics
            total_loss += loss.item()
            num_batches += 1

            # Update progress bar
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})

            # Log to TensorBoard
            if self.writer is not None and batch_idx % 10 == 0:
                self.writer.add_scalar('train/batch_loss', loss.item(), self.global_step)

            self.global_step += 1

        avg_loss = total_loss / num_batches
        return {'loss': avg_loss}

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Validate the model."""
        self.model.eval()

        total_loss = 0.0
        num_batches = 0

        all_predictions = []
        all_labels = []

        pbar = tqdm(self.val_loader, desc=f'Epoch {self.epoch}/{self.num_epochs} [Val]')

        for batch in pbar:
            images = batch['image'].to(self.device)
            labels = batch['label'].to(self.device)

            # Forward pass
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)

            # Update metrics
            total_loss += loss.item()
            num_batches += 1

            # Store predictions and labels
            all_predictions.append(outputs.cpu().numpy())
            all_labels.append(labels.cpu().numpy())

        avg_loss = total_loss / num_batches

        # Concatenate all predictions
        all_predictions = np.concatenate(all_predictions)
        all_labels = np.concatenate(all_labels)

        # Calculate metrics
        from sklearn.metrics import roc_auc_score, accuracy_score

        auc = roc_auc_score(all_labels, all_predictions) if len(np.unique(all_labels)) > 1 else 0.0
        accuracy = accuracy_score(all_labels, (all_predictions > 0.5).astype(int))

        return {
            'loss': avg_loss,
            'auc': auc,
            'accuracy': accuracy
        }

    def save_checkpoint(self, filename: str, metrics: Dict[str, float]):
        """Save model checkpoint."""
        checkpoint_path = self.checkpoint_dir / filename

        checkpoint = {
            'epoch': self.epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'metrics': metrics,
            'config': self.config,
            'history': self.history
        }

        if self.scheduler is not None:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()

        torch.save(checkpoint, checkpoint_path)
        print(f"Checkpoint saved: {checkpoint_path}")

    def load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.epoch = checkpoint['epoch']
        self.history = checkpoint.get('history', self.history)

        if self.scheduler is not None and 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        print(f"Checkpoint loaded: {checkpoint_path}")

    def check_early_stopping(self, metric: float) -> bool:
        """Check if early stopping criterion is met."""
        improved = False

        if self.early_stopping_mode == 'min':
            if metric < self.best_metric:
                self.best_metric = metric
                improved = True
        else:
            if metric > self.best_metric:
                self.best_metric = metric
                improved = True

        if improved:
            self.patience_counter = 0
        else:
            self.patience_counter += 1

        return self.patience_counter >= self.early_stopping_patience

    def train(self):
        """Main training loop."""
        print(f"Starting training for {self.num_epochs} epochs...")
        print(f"Device: {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")

        start_time = time.time()

        for epoch in range(self.num_epochs):
            self.epoch = epoch + 1

            # Train
            train_metrics = self.train_epoch()

            # Validate
            val_metrics = self.validate()

            # Update history
            self.history['train_loss'].append(train_metrics['loss'])
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['val_auc'].append(val_metrics['auc'])

            if self.scheduler is not None:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_metrics['loss'])
                else:
                    self.scheduler.step()

                current_lr = self.optimizer.param_groups[0]['lr']
                self.history['learning_rate'].append(current_lr)

                # Log to TensorBoard
                if self.writer is not None:
                    self.writer.add_scalar('train/learning_rate', current_lr, epoch)

            # Log metrics
            print(f"\nEpoch {self.epoch}/{self.num_epochs}")
            print(f"Train Loss: {train_metrics['loss']:.4f}")
            print(f"Val Loss: {val_metrics['loss']:.4f}, Val AUC: {val_metrics['auc']:.4f}, Val Acc: {val_metrics['accuracy']:.4f}")

            # TensorBoard logging
            if self.writer is not None:
                self.writer.add_scalar('train/loss', train_metrics['loss'], epoch)
                self.writer.add_scalar('val/loss', val_metrics['loss'], epoch)
                self.writer.add_scalar('val/auc', val_metrics['auc'], epoch)
                self.writer.add_scalar('val/accuracy', val_metrics['accuracy'], epoch)

            # Save checkpoint
            if val_metrics['auc'] >= max(self.history['val_auc']):
                self.save_checkpoint('best_model.pth', val_metrics)

            self.save_checkpoint('last_model.pth', val_metrics)

            # Early stopping
            monitor_metric = val_metrics.get('loss' if 'loss' in self.early_stopping_monitor else 'auc')
            if self.check_early_stopping(monitor_metric):
                print(f"\nEarly stopping triggered at epoch {self.epoch}")
                break

        # Training complete
        total_time = time.time() - start_time
        print(f"\nTraining completed in {total_time / 60:.2f} minutes")
        print(f"Best {self.early_stopping_monitor}: {self.best_metric:.4f}")

        return self.history


if __name__ == "__main__":
    # Example usage
    from src.models.base_model import create_model
    from src.training.losses import create_loss_function

    config = {
        'model': {
            'architecture': 'resnet50',
            'pretrained': True,
            'hidden_dims': [512, 256],
            'dropout_rate': 0.5,
            'num_classes': 1,
            'output_activation': 'sigmoid'
        },
        'training': {
            'num_epochs': 100,
            'batch_size': 16,
            'gradient_clip': 1.0,
            'mixed_precision': True,
            'early_stopping': {
                'patience': 20,
                'monitor': 'val_auc',
                'mode': 'max'
            }
        },
        'loss': {
            'name': 'focal_loss',
            'focal_alpha': 0.25,
            'focal_gamma': 2.0
        }
    }

    # Create dummy data loaders
    # In practice, use actual data loaders from dataloader.py

    print("Trainer module ready!")
