"""
Evaluation script for TRM model on Sudoku-Extreme test set.

This script loads a trained model checkpoint and evaluates it on the test dataset,
reporting accuracy metrics as described in Section 5 of the paper.
"""

import argparse
from pathlib import Path

import torch
from tqdm import tqdm

from losses import IGNORE_LABEL_ID
from model import TRM
from puzzle_dataset import PuzzleDataset, PuzzleDatasetConfig


def evaluate(
    checkpoint_path: str,
    data_dir: str,
    batch_size: int = 768,
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
    seed: int = 42
) -> dict:
    """
    Evaluate TRM model on test dataset.

    Loads model checkpoint, initializes test dataset, runs inference,
    computes accuracy metrics, and prints results.

    Args:
        checkpoint_path: Path to model checkpoint (.pt file)
        data_dir: Path to dataset directory
        batch_size: Batch size for evaluation (default: 768)
        device: Device to run evaluation on (default: cuda if available, else cpu)
        seed: Random seed for reproducibility (default: 42)

    Returns:
        Dictionary with accuracy metrics:
        - 'per_puzzle_accuracy': Percentage of puzzles solved correctly (all 81 cells)
        - 'per_cell_accuracy': Percentage of cells predicted correctly
        - 'num_puzzles': Total number of puzzles evaluated
        - 'num_cells': Total number of cells evaluated
        - 'correct_puzzles': Number of correctly solved puzzles
        - 'correct_cells': Number of correctly predicted cells
    """
    # Set random seed for reproducibility
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Resolve paths
    checkpoint_path = Path(checkpoint_path)
    data_dir = Path(data_dir)

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    # Setup device
    device = torch.device(device)
    print(f"Using device: {device}")

    # Load model checkpoint
    print(f"Loading checkpoint from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Initialize model (hyperparameters are hardcoded inside TRM)
    model = TRM(vocab_size=11, context_length=81)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()

    # Print checkpoint info
    if 'epoch' in checkpoint:
        print(f"Checkpoint from epoch {checkpoint['epoch']}")
    if 'global_step' in checkpoint:
        print(f"Global step: {checkpoint['global_step']}")
    if 'loss' in checkpoint:
        print(f"Training loss: {checkpoint['loss']:.4f}")

    # Count parameters
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params:,}")

    # Initialize test dataset
    print(f"\nLoading test dataset from {data_dir}...")
    test_config = PuzzleDatasetConfig(
        seed=seed,
        dataset_path=str(data_dir),
        global_batch_size=batch_size,
        test_set_mode=True,
        epochs_per_iter=1,
        rank=0,
        num_replicas=1
    )
    test_dataset = PuzzleDataset(test_config, split='test')

    # Run inference and compute metrics
    print("\nStarting evaluation...")
    total_puzzles = 0
    correct_puzzles = 0
    total_cells = 0
    correct_cells = 0

    with torch.no_grad():
        for __, batch, __ in tqdm(test_dataset, desc="Evaluating"):
            # Unpack batch
            inputs = batch['inputs'].to(device)  # [batch, 81]
            labels = batch['labels'].to(device)  # [batch, 81]

            batch_size = inputs.size(0)

            # Run inference (single forward pass with T=3 cycles)
            (y, z), y_hat, q_hat = model(inputs)

            # Get predictions: argmax over vocabulary dimension
            predictions = torch.argmax(y_hat, dim=-1)  # [batch, 81]

            # Compute per-cell accuracy (ignore IGNORE_LABEL_ID positions)
            valid_mask = (labels != IGNORE_LABEL_ID)  # [batch, 81]

            cell_correct = (predictions == labels) & valid_mask
            correct_cells += cell_correct.sum().item()
            total_cells += valid_mask.sum().item()

            # Compute per-puzzle accuracy (all 81 cells must be correct)
            puzzle_correct = (predictions == labels).all(dim=1)  # [batch]
            correct_puzzles += puzzle_correct.sum().item()
            total_puzzles += batch_size

    # Compute final metrics
    per_cell_accuracy = 100.0 * correct_cells / total_cells if total_cells > 0 else 0.0
    per_puzzle_accuracy = 100.0 * correct_puzzles / total_puzzles if total_puzzles > 0 else 0.0

    metrics = {
        'per_puzzle_accuracy': per_puzzle_accuracy,
        'per_cell_accuracy': per_cell_accuracy,
        'num_puzzles': total_puzzles,
        'num_cells': total_cells,
        'correct_puzzles': correct_puzzles,
        'correct_cells': correct_cells,
    }

    # Print results
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    print(f"Per-puzzle accuracy: {metrics['per_puzzle_accuracy']:.2f}%")
    print(f"  (Target from paper: 87.4%)")
    print(f"\nPer-cell accuracy:   {metrics['per_cell_accuracy']:.2f}%")
    print(f"\nPuzzles evaluated:   {metrics['num_puzzles']:,}")
    print(f"  Correctly solved:  {metrics['correct_puzzles']:,}")
    print(f"\nCells evaluated:     {metrics['num_cells']:,}")
    print(f"  Correctly filled:  {metrics['correct_cells']:,}")
    print("="*60)

    # Check if target accuracy is reached
    if metrics['per_puzzle_accuracy'] >= 87.4:
        print("\n✓ Target accuracy reached!")
    else:
        gap = 87.4 - metrics['per_puzzle_accuracy']
        print(f"\n✗ Gap to target: {gap:.2f}%")

    return metrics


def main():
    """Parse command-line arguments and run evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate TRM model on Sudoku-Extreme test set"
    )
    parser.add_argument(
        '--checkpoint',
        default='./checkpoints/checkpoint_ema_final.pt',
        type=str,
        help='Path to model checkpoint (.pt file). Use EMA checkpoint for best results.'
    )
    parser.add_argument(
        '--data-dir',
        default='./data/sudoku-extreme-1k-aug-1000',
        type=str,
        help='Path to dataset directory (e.g., data/sudoku-extreme-1k-aug-1000)'
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=768,
        help='Batch size for evaluation (default: 768, matching training)'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cuda' if torch.cuda.is_available() else 'cpu',
        help='Device to run evaluation on (default: cuda if available, else cpu)'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed for reproducibility (default: 42)'
    )

    args = parser.parse_args()

    # Run evaluation with parsed arguments
    evaluate(
        checkpoint_path=args.checkpoint,
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        device=args.device,
        seed=args.seed
    )


if __name__ == "__main__":
    main()
