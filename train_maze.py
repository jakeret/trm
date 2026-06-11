"""Training script for TRM-Attention on the Maze-Hard dataset.

This script reuses the shared training helpers in `train.py` and only differs
in the model construction, dataset path, batch size, trackio project name,
and checkpoint directory. All Maze-specific hyperparameters are hardcoded
per the paper Page 11 specs and the PRD `.sdd/maze-hard-model/prd.md`.
"""

from pathlib import Path

import torch
from tqdm import tqdm
import trackio as wandb

from model import TRM
from train import (
    EMA,
    PretrainConfig,
    create_dataloader,
    create_training_components,
    save_checkpoint,
    save_ema_checkpoint,
    setup_device,
    train_one_batch,
)


def train_maze(
    max_epochs: int = 60000,
    # batch_size=8 is an MPS-safe default; the paper Page 11 uses 768.
    batch_size: int = 8,
    data_path: str = "./data/maze-30x30-hard-1k",
):
    """Train TRM-Attention on the Maze-Hard dataset.

    All hyperparameters are hardcoded per paper Page 11:
    - learning_rate = 1e-4
    - weight_decay = 1.0
    - betas = (0.9, 0.95)
    - warmup_iterations = 2000
    - max_epochs = 60000
    - max_supervision_steps = 16
    - ema_decay = 0.999

    Model is TRM-Attention with Maze-Hard configuration:
    - vocab_size = 6 (PAD + '#' + ' ' + 'S' + 'G' + 'o')
    - context_length = 900 (30 x 30 maze grid)
    - block_type = "attention" (paper Section 4.5; MLP-Mixer fails on this task)
    - n = 6, T = 3 (strict paper Page 11 adherence)

    Args:
        max_epochs: Maximum number of training epochs (default: 60000)
        batch_size: Batch size (default: 8 for MPS safety; paper spec is 768)
        data_path: Path to Maze-Hard training data
    """
    # Hardcoded hyperparameters from Page 11
    max_supervision_steps = 16
    learning_rate = 1e-4
    weight_decay = 1.0
    warmup_iterations = 2000
    ema_decay = 0.999

    # Setup device
    device = setup_device()

    # Construct the Maze-configured TRM-Attention model explicitly.
    # batch_size=8 is conservative to fit on Apple Silicon MPS; the paper
    # uses 768. If OOM still occurs, reduce n from 6 to 4 in the TRM() call
    # below (see PRD "Memory concerns" section).
    maze_model = TRM(
        vocab_size=6,
        context_length=900,
        block_type="attention",
        n=6,
        T=3,
    )
    model, optimizer, scheduler, ema = create_training_components(
        device, model=maze_model
    )

    # Get total model parameters for config
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Trackio configuration (Maze-appropriate)
    trackio_config = {
        # Optimization hyperparameters
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "beta1": 0.9,
        "beta2": 0.95,
        "warmup_iterations": warmup_iterations,
        # Training hyperparameters
        "max_epochs": max_epochs,
        "batch_size": batch_size,
        "max_supervision_steps": max_supervision_steps,
        "ema_decay": ema_decay,
        # Architecture parameters
        "hidden_size": 512,
        "num_layers": 2,
        "context_length": 900,
        "vocab_size": 6,
        "block_type": "attention",
        "n": 6,
        "T": 3,
        "total_parameters": total_params,
    }

    # Load training data
    print("Loading Maze-Hard training data...")
    config = PretrainConfig(
        seed=42,
        data_path=data_path,
        global_batch_size=batch_size,
    )
    train_loader, train_metadata = create_dataloader(
        config,
        "train",
        test_set_mode=False,
        epochs_per_iter=1,
        global_batch_size=batch_size,
    )
    print(f"Train metadata: {train_metadata}")

    # Create Maze-specific checkpoint directory
    checkpoint_dir = Path("checkpoints/maze")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Calculate estimated batches per epoch for progress tracking
    est_batches_per_epoch = train_metadata.total_groups // batch_size

    # Training loop with trackio
    print(f"\nStarting Maze-Hard training for {max_epochs} epochs...")

    # Initialize trackio with the Maze-specific project so Maze and Sudoku
    # runs don't pollute each other's dashboards.
    wandb.init(project="trm-maze", config=trackio_config)

    global_step = 0

    for epoch in range(max_epochs):
        model.train()
        epoch_loss = 0.0
        num_batches = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{max_epochs}")
        for __, batch, global_batch_size in pbar:
            # Train on single batch with deep supervision
            batch_loss = train_one_batch(
                model,
                batch,
                optimizer,
                scheduler,
                device,
                global_batch_size,
                max_supervision_steps,
            )

            # Update EMA (once per batch)
            ema.update(model)

            # Track statistics
            epoch_loss += batch_loss
            num_batches += 1
            global_step += 1

            # Log step-level metrics to trackio
            wandb.log(
                {
                    "train/learning_rate": scheduler.get_last_lr()[0],
                    "train/global_step": global_step,
                    "train/epoch": epoch,
                }
            )

            # Update progress bar
            pbar.set_postfix(
                {
                    "batch": f"{num_batches}/{est_batches_per_epoch}",
                    "loss": f"{batch_loss:.4f}",
                    "lr": f"{scheduler.get_last_lr()[0]}",
                }
            )

        # Epoch statistics
        avg_epoch_loss = epoch_loss / num_batches if num_batches > 0 else 0.0

        # Periodic logging
        if (epoch + 1) % 1 == 0:
            print(
                f"Epoch {epoch+1}/{max_epochs} - "
                f"Loss: {avg_epoch_loss:.4f} - Step: {global_step}"
            )

        # Periodic checkpointing
        if (epoch + 1) % 1 == 0:
            print(f"\nSaving checkpoint at epoch {epoch+1}...")
            save_checkpoint(
                checkpoint_dir,
                epoch + 1,
                global_step,
                model,
                optimizer,
                scheduler,
                ema,
                avg_epoch_loss,
            )
            save_ema_checkpoint(
                checkpoint_dir, epoch + 1, global_step, model, ema, avg_epoch_loss
            )

    print("\nMaze-Hard training complete!")

    # Save final checkpoints
    print("Saving final checkpoints...")
    save_checkpoint(
        checkpoint_dir, max_epochs, global_step, model, optimizer, scheduler, ema, 0.0
    )
    save_ema_checkpoint(checkpoint_dir, max_epochs, global_step, model, ema, 0.0)
    print(f"Final checkpoints saved to {checkpoint_dir}")

    # Finish trackio run
    wandb.finish()


if __name__ == "__main__":
    train_maze()
