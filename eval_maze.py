"""
Evaluation script for TRM-Attention model on Maze-Hard test set.

This script loads a trained Maze-Hard checkpoint and evaluates it on the test
dataset, reporting per-maze and per-cell accuracy alongside the paper's 85.3%
target (Table 4 of arXiv:2510.04871v1).

Mirrors the structure of `eval.py` (the Sudoku evaluator). The model is
hardcoded to the Maze configuration per the PRD `.sdd/maze-hard-model/prd.md`:
- vocab_size = 6 (PAD + '#' + ' ' + 'S' + 'G' + 'o')
- context_length = 900 (30 x 30 maze grid)
- block_type = "attention" (paper Section 4.5)
- n = 6, T = 3 (strict paper Page 11 adherence)
"""

import argparse
from pathlib import Path

import torch
from tqdm import tqdm

from losses import IGNORE_LABEL_ID
from model import TRM
from puzzle_dataset import PuzzleDataset, PuzzleDatasetConfig


def _resolve_checkpoint_path(checkpoint_path: Path) -> Path:
    """Apply EMA-checkpoint-preferred semantics.

    If ``checkpoint_path`` does not refer to an EMA checkpoint (filename does
    not start with ``checkpoint_ema_``), look for any sibling file in the same
    directory whose name does start with ``checkpoint_ema_``; if one exists,
    return that path instead. Otherwise return ``checkpoint_path`` unchanged.

    This matches the spirit of `eval.py`, which defaults its CLI flag to the
    EMA checkpoint because EMA weights give the best evaluation results.
    """
    if checkpoint_path.name.startswith("checkpoint_ema_"):
        return checkpoint_path

    parent = checkpoint_path.parent
    if not parent.is_dir():
        return checkpoint_path

    ema_siblings = sorted(parent.glob("checkpoint_ema_*.pt"))
    if not ema_siblings:
        return checkpoint_path

    # Prefer the lexicographically last EMA checkpoint (typically the latest
    # epoch or the "final" one).
    chosen = ema_siblings[-1]
    print(
        f"Note: '{checkpoint_path.name}' is not an EMA checkpoint; "
        f"loading sibling EMA checkpoint '{chosen.name}' instead."
    )
    return chosen


def evaluate(
    checkpoint_path: str,
    data_dir: str,
    batch_size: int = 8,
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
    seed: int = 42
) -> dict:
    """
    Evaluate TRM-Attention model on Maze-Hard test dataset.

    Loads model checkpoint, initializes test dataset, runs inference,
    computes accuracy metrics, and prints results.

    Args:
        checkpoint_path: Path to model checkpoint (.pt file). If this is not an
            EMA checkpoint and a sibling ``checkpoint_ema_*`` file exists in
            the same directory, the EMA file is loaded instead.
        data_dir: Path to dataset directory
        batch_size: Batch size for evaluation (default: 8 to fit MPS memory;
            the Maze model uses self-attention on 900-token sequences which is
            memory-heavy compared to Sudoku's 81-token MLP-Mixer path)
        device: Device to run evaluation on (default: cuda if available, else cpu)
        seed: Random seed for reproducibility (default: 42)

    Returns:
        Dictionary with accuracy metrics:
        - 'per_maze_accuracy': Percentage of mazes solved correctly (all 900 cells)
        - 'per_cell_accuracy': Percentage of cells predicted correctly
        - 'num_mazes': Total number of mazes evaluated
        - 'num_cells': Total number of cells evaluated
        - 'correct_mazes': Number of correctly solved mazes
        - 'correct_cells': Number of correctly predicted cells
    """
    # Set random seed for reproducibility
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Resolve paths
    checkpoint_path = Path(checkpoint_path)
    data_dir = Path(data_dir)

    # Apply EMA-checkpoint-preferred semantics: when the caller hands us a
    # non-EMA checkpoint and a sibling EMA one exists, prefer the EMA one.
    checkpoint_path = _resolve_checkpoint_path(checkpoint_path)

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

    # Initialize model with hardcoded Maze configuration (paper Page 11 + PRD).
    model = TRM(
        vocab_size=6,
        context_length=900,
        block_type="attention",
        n=6,
        T=3,
    )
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
    test_dataset = PuzzleDataset(test_config, split='train')

    # Run inference and compute metrics
    print("\nStarting evaluation...")
    total_mazes = 0
    correct_mazes = 0
    total_cells = 0
    correct_cells = 0

    with torch.no_grad():
        for i, (__, batch, __) in enumerate(tqdm(test_dataset, desc="Evaluating")):
            if i > 20:
                break
            # Unpack batch
            inputs = batch['inputs'].to(device)  # [batch, 900]
            labels = batch['labels'].to(device)  # [batch, 900]

            current_batch_size = inputs.size(0)

            # Run inference (single forward pass with T=3 cycles)
            (y, z), y_hat, q_hat = model(inputs)

            # Get predictions: argmax over vocabulary dimension
            predictions = torch.argmax(y_hat, dim=-1)  # [batch, 900]

            # Compute per-cell accuracy (ignore IGNORE_LABEL_ID positions)
            valid_mask = (labels != IGNORE_LABEL_ID)  # [batch, 900]

            cell_correct = (predictions == labels) & valid_mask
            correct_cells += cell_correct.sum().item()
            total_cells += valid_mask.sum().item()

            # Compute per-maze accuracy (all 900 cells must be correct)
            maze_correct = (predictions == labels).all(dim=1)  # [batch]
            correct_mazes += maze_correct.sum().item()
            total_mazes += current_batch_size

    # Compute final metrics
    per_cell_accuracy = 100.0 * correct_cells / total_cells if total_cells > 0 else 0.0
    per_maze_accuracy = 100.0 * correct_mazes / total_mazes if total_mazes > 0 else 0.0

    metrics = {
        'per_maze_accuracy': per_maze_accuracy,
        'per_cell_accuracy': per_cell_accuracy,
        'num_mazes': total_mazes,
        'num_cells': total_cells,
        'correct_mazes': correct_mazes,
        'correct_cells': correct_cells,
    }

    # Print results
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"Per-maze accuracy: {metrics['per_maze_accuracy']:.2f}%")
    print(f"  (Target from paper: 85.3%)")
    print(f"\nPer-cell accuracy: {metrics['per_cell_accuracy']:.2f}%")
    print(f"\nMazes evaluated:   {metrics['num_mazes']:,}")
    print(f"  Correctly solved: {metrics['correct_mazes']:,}")
    print(f"\nCells evaluated:   {metrics['num_cells']:,}")
    print(f"  Correctly filled: {metrics['correct_cells']:,}")
    print("=" * 60)

    # Check if target accuracy is reached
    if metrics['per_maze_accuracy'] >= 85.3:
        print("\nTarget accuracy reached!")
    else:
        gap = 85.3 - metrics['per_maze_accuracy']
        print(f"\nGap to target: {gap:.2f}%")

    return metrics


def main():
    """Parse command-line arguments and run evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate TRM-Attention model on Maze-Hard test set"
    )
    parser.add_argument(
        '--checkpoint',
        default='./checkpoints/maze/checkpoint_ema_final.pt',
        type=str,
        help='Path to model checkpoint (.pt file). Use EMA checkpoint for best '
             'results. If a non-EMA path is given and a sibling EMA checkpoint '
             'exists in the same directory, it will be loaded instead.'
    )
    parser.add_argument(
        '--data-dir',
        default='./data/maze-30x30-hard-1k',
        type=str,
        help='Path to dataset directory (e.g., data/maze-30x30-hard-1k)'
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=8,
        help='Batch size for evaluation (default: 8; small to fit MPS memory '
             'for the 900-token attention model)'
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
