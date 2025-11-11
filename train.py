"""Training script for TRM (Transformer Reasoning Model)."""

import os
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from puzzle_dataset import PuzzleDataset, PuzzleDatasetConfig
from model import TRM
from losses import compute_loss


@dataclass
class PretrainConfig:
    """Configuration for pretraining."""
    seed: int
    data_path: str
    global_batch_size: int


def create_dataloader(config: PretrainConfig, split: str, **kwargs):
    """Create a dataloader for training or evaluation.

    Args:
        config: Pretraining configuration
        split: Dataset split ("train" or "test")
        **kwargs: Additional arguments passed to PuzzleDatasetConfig
            - test_set_mode: bool (required)
            - epochs_per_iter: int (required)
            - global_batch_size: int (optional, defaults to config.global_batch_size)

    Returns:
        tuple: (dataloader, metadata)
    """
    # Fixed to single GPU training (no distributed)
    rank = 0
    world_size = 1

    # Create dataset with provided configuration
    dataset = PuzzleDataset(
        PuzzleDatasetConfig(
            seed=config.seed,
            dataset_path=config.data_path,
            rank=rank,
            num_replicas=world_size,
            **kwargs
        ),
        split=split
    )

    # Create dataloader with specified settings
    dataloader = DataLoader(
        dataset,
        batch_size=None,  # Dataset handles batching internally
        num_workers=1,
        prefetch_factor=8,
        pin_memory=True,
        persistent_workers=True
    )

    return dataloader, dataset.metadata


class EMA:
    """Exponential Moving Average of model parameters.

    Maintains shadow copies of model parameters that are updated using
    exponential moving average. This helps prevent training collapse
    as described in Section 4.7 of the paper.

    Hardcoded parameters:
    - decay = 0.999
    """

    def __init__(self, model: nn.Module):
        """Initialize EMA with model parameters.

        Args:
            model: The model whose parameters to track
        """
        self.decay = 0.999
        self.shadow = {}
        self.backup = {}

        # Clone all model parameters as shadow parameters
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self, model: nn.Module):
        """Update shadow parameters with current model parameters.

        Args:
            model: The model with updated parameters
        """
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert name in self.shadow
                new_average = (
                    self.decay * self.shadow[name] +
                    (1.0 - self.decay) * param.data
                )
                self.shadow[name] = new_average

    def apply_shadow(self, model: nn.Module):
        """Replace model parameters with shadow parameters.

        Args:
            model: The model to apply shadow parameters to
        """
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert name in self.shadow
                self.backup[name] = param.data.clone()
                param.data = self.shadow[name]

    def restore(self, model: nn.Module):
        """Restore original model parameters.

        Args:
            model: The model to restore parameters to
        """
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert name in self.backup
                param.data = self.backup[name]
        self.backup = {}


def train(
        max_epochs=60000,
        batch_size=64,  # Reduced from 768 (paper spec) for MPS memory constraints
        data_path="./data/sudoku-extreme-1k-aug-1000"
):
    """Main training function implementing Algorithm 3 from the paper.

    All hyperparameters are hardcoded as specified in Page 11:
    - learning_rate = 1e-4
    - weight_decay = 1.0
    - beta1 = 0.9
    - beta2 = 0.95
    - warmup_iterations = 2000
    - max_epochs = 60000
    - max_supervision_steps = 16
    - batch_size = 768 (handled by dataset)

    Training follows Algorithm 3 (Figure 3, Page 5):
    1. Initialize model, optimizer, EMA
    2. For each batch:
        - Initialize y, z from model parameters
        - Deep supervision loop (up to 16 steps):
            - Embed input
            - Deep recursion
            - Compute loss
            - Update parameters
            - Update EMA
            - Check ACT halting signal
    3. Periodic evaluation and checkpointing
    """

    # Hardcoded hyperparameters from Page 11
    warmup_iterations = 2000
    max_supervision_steps = 16

    # Device setup
    if torch.backends.mps.is_available():
        device = torch.device('mps')
    elif torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')

    # device = torch.device('cpu')
    print(f"Using device: {device}")

    # Initialize model
    print("Initializing TRM model...")
    model = TRM().to(device)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {total_params:,} ({total_params/1e6:.1f}M)")

    # Initialize optimizer (AdamW)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-4,
        betas=(0.9, 0.95),
        weight_decay=1.0
    )

    # Learning rate warmup scheduler
    def lr_lambda(step):
        """Linear warmup for first 2000 steps, then constant."""
        if step < warmup_iterations:
            return step / warmup_iterations
        return 1.0

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Initialize EMA
    print("Initializing EMA...")
    ema = EMA(model)

    # Create configuration for dataset
    config = PretrainConfig(
        seed=42,
        data_path=data_path,
        global_batch_size=batch_size
    )

    # Load training data
    print("Loading training data...")
    train_loader, train_metadata = create_dataloader(
        config,
        "train",
        test_set_mode=False,
        epochs_per_iter=1,
        global_batch_size=batch_size
    )

    print(f"Train metadata: {train_metadata}")

    # Create checkpoint directory
    checkpoint_dir = Path("checkpoints")
    checkpoint_dir.mkdir(exist_ok=True)

    # Calculate estimated batches per epoch for progress tracking
    est_batches_per_epoch = train_metadata.total_groups // batch_size

    # Training loop
    print(f"\nStarting training for {max_epochs} epochs...")
    global_step = 0

    for epoch in range(max_epochs):
        model.train()
        epoch_loss = 0.0
        num_batches = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{max_epochs}")
        for __, batch, __ in pbar:
            # Extract input and target from batch
            # batch is a dict with 'inputs' and 'labels' keys from PuzzleDataset
            x_input = batch['inputs'].to(device)  # [B, 81]
            y_true = batch['labels'].to(device)  # [B, 81]

            # Deep supervision loop (Algorithm 3)
            # On first step, forward() initializes y, z from learnable parameters
            # On subsequent steps, forward() reuses states from previous iteration
            batch_loss = 0.0
            y, z = None, None  # Start with fresh initialization

            for step in range(max_supervision_steps):
                # Forward pass: embed input, update states, get predictions
                (y, z), y_hat, q_hat = model(x_input, y, z)

                # Compute loss
                loss = compute_loss(y_hat, y_true, q_hat)

                # Backward pass
                loss.backward()

                # # Gradient clipping (critical for stability in deep recursive networks)
                # grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                #
                # # Monitor gradient norms for debugging
                # if grad_norm > 10.0:
                #     print(f'Warning: Large gradient norm before clipping: {grad_norm:.2f}')

                # Optimizer step
                optimizer.step()
                optimizer.zero_grad()

                # Update learning rate
                scheduler.step()
                global_step += 1

                # Update EMA
                ema.update(model)

                # Accumulate loss
                batch_loss += loss.item()
                # print(f'batch_loss: {batch_loss:.4f}')

                # ACT early stopping: halt if q_hat signal is positive
                if q_hat.mean().item() > 0:
                    break

            # Track statistics
            epoch_loss += batch_loss
            num_batches += 1

            # Update progress bar
            pbar.set_postfix({
                'batch': f'{num_batches}/{est_batches_per_epoch}',
                'loss': f'{batch_loss:.4f}',
                'lr': f'{scheduler.get_last_lr()[0]:.6f}'
            })

        # Epoch statistics
        avg_epoch_loss = epoch_loss / num_batches if num_batches > 0 else 0.0

        # Periodic logging
        if (epoch + 1) % 100 == 0:
            print(f"Epoch {epoch+1}/{max_epochs} - Loss: {avg_epoch_loss:.4f} - Step: {global_step}")

        # Periodic checkpointing and evaluation
        if (epoch + 1) % 1000 == 0:
            print(f"\nSaving checkpoint at epoch {epoch+1}...")

            # Save model checkpoint
            checkpoint_path = checkpoint_dir / f"checkpoint_epoch_{epoch+1}.pt"
            torch.save({
                'epoch': epoch + 1,
                'global_step': global_step,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'ema_shadow': ema.shadow,
                'loss': avg_epoch_loss,
            }, checkpoint_path)

            # Save EMA model separately
            ema_checkpoint_path = checkpoint_dir / f"checkpoint_ema_epoch_{epoch+1}.pt"
            ema.apply_shadow(model)
            torch.save({
                'epoch': epoch + 1,
                'global_step': global_step,
                'model_state_dict': model.state_dict(),
                'loss': avg_epoch_loss,
            }, ema_checkpoint_path)
            ema.restore(model)

            print(f"Checkpoint saved to {checkpoint_path}")

            # TODO: Evaluation will be implemented in Phase 7
            # For now, just print a message
            print("Evaluation: TODO (Phase 7)")

    print("\nTraining complete!")

    # Save final model
    final_checkpoint_path = checkpoint_dir / "checkpoint_final.pt"
    torch.save({
        'epoch': max_epochs,
        'global_step': global_step,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'ema_shadow': ema.shadow,
    }, final_checkpoint_path)

    # Save final EMA model
    final_ema_checkpoint_path = checkpoint_dir / "checkpoint_ema_final.pt"
    ema.apply_shadow(model)
    torch.save({
        'epoch': max_epochs,
        'global_step': global_step,
        'model_state_dict': model.state_dict(),
    }, final_ema_checkpoint_path)

    print(f"Final checkpoints saved to {checkpoint_dir}")


if __name__ == "__main__":
    train()
