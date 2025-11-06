"""
Tests for evaluation script (eval.py).

Tests cover:
- Checkpoint loading
- Dataset loading
- Evaluation function
- Accuracy computation
- Error handling
"""

import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock
import io

import pytest
import torch
import numpy as np

from eval import evaluate
from model import TRM


@pytest.fixture
def device():
    """Get device for testing."""
    return torch.device('cpu')


@pytest.fixture
def model(device):
    """Create a small TRM model for testing."""
    model = TRM(
        vocab_size=11,
        context_length=81
    )
    model.to(device)
    model.eval()
    return model


@pytest.fixture
def sample_checkpoint(model, tmp_path):
    """Create a sample checkpoint file for testing."""
    checkpoint_path = tmp_path / "test_checkpoint.pt"

    torch.save({
        'epoch': 10,
        'global_step': 1000,
        'model_state_dict': model.state_dict(),
        'loss': 0.5,
    }, checkpoint_path)

    return checkpoint_path


@pytest.fixture
def sample_dataset_dir(tmp_path):
    """Create a minimal dataset directory structure."""
    import json

    data_dir = tmp_path / "test_data"
    test_dir = data_dir / "test"
    test_dir.mkdir(parents=True)

    # Create complete metadata with all required fields
    metadata = {
        "pad_id": 10,
        "ignore_label_id": -100,
        "blank_identifier_id": 0,
        "vocab_size": 11,
        "seq_len": 81,
        "num_examples": 10,
        "num_puzzles": 2,
        "num_puzzle_identifiers": 10,
        "total_groups": 2,
        "mean_puzzle_examples": 5.0,
        "sets": ["test"]
    }

    # Save complete metadata
    with open(test_dir / "dataset.json", "w") as f:
        json.dump(metadata, f)

    # Create small numpy arrays for test split
    inputs = np.random.randint(0, 10, (10, 81), dtype=np.int32)
    labels = np.random.randint(0, 10, (10, 81), dtype=np.int32)
    puzzle_identifiers = np.arange(10, dtype=np.int32)
    puzzle_indices = np.array([0, 5, 10], dtype=np.int32)
    group_indices = np.array([0, 1, 2], dtype=np.int32)

    # Save with split prefix (test__)
    np.save(test_dir / "test__inputs.npy", inputs)
    np.save(test_dir / "test__labels.npy", labels)
    np.save(test_dir / "test__puzzle_identifiers.npy", puzzle_identifiers)
    np.save(test_dir / "test__puzzle_indices.npy", puzzle_indices)
    np.save(test_dir / "test__group_indices.npy", group_indices)

    return data_dir


def test_evaluate_missing_checkpoint(sample_dataset_dir):
    """Test that evaluate raises error for missing checkpoint."""
    with pytest.raises(FileNotFoundError, match="Checkpoint not found"):
        evaluate(
            checkpoint_path="nonexistent.pt",
            data_dir=str(sample_dataset_dir),
            device='cpu'
        )


def test_evaluate_missing_data_dir(sample_checkpoint):
    """Test that evaluate raises error for missing data directory."""
    with pytest.raises(FileNotFoundError, match="Data directory not found"):
        evaluate(
            checkpoint_path=str(sample_checkpoint),
            data_dir="nonexistent_dir",
            device='cpu'
        )


@pytest.mark.integration
def test_evaluate_basic_flow(sample_checkpoint, sample_dataset_dir, capsys):
    """Test basic evaluation flow with real checkpoint and dataset."""
    # Run evaluation (will output to stdout)
    metrics = evaluate(
        checkpoint_path=str(sample_checkpoint),
        data_dir=str(sample_dataset_dir),
        batch_size=4,
        device='cpu',
        seed=42
    )

    # Check metrics structure
    assert 'per_puzzle_accuracy' in metrics
    assert 'per_cell_accuracy' in metrics
    assert 'num_puzzles' in metrics
    assert 'num_cells' in metrics
    assert 'correct_puzzles' in metrics
    assert 'correct_cells' in metrics

    # Check metric ranges
    assert 0.0 <= metrics['per_puzzle_accuracy'] <= 100.0
    assert 0.0 <= metrics['per_cell_accuracy'] <= 100.0
    assert metrics['num_puzzles'] >= 0
    assert metrics['num_cells'] >= 0

    # Check output was printed
    captured = capsys.readouterr()
    assert "EVALUATION RESULTS" in captured.out
    assert "Per-puzzle accuracy:" in captured.out
    assert "Per-cell accuracy:" in captured.out


def test_evaluate_custom_batch_size(sample_checkpoint, sample_dataset_dir):
    """Test evaluation with custom batch size."""
    metrics = evaluate(
        checkpoint_path=str(sample_checkpoint),
        data_dir=str(sample_dataset_dir),
        batch_size=2,
        device='cpu',
        seed=42
    )

    # Should still get valid metrics
    assert metrics['num_puzzles'] >= 0


def test_evaluate_custom_seed(sample_checkpoint, sample_dataset_dir):
    """Test evaluation with custom random seed."""
    # Run twice with same seed - should get same results
    metrics1 = evaluate(
        checkpoint_path=str(sample_checkpoint),
        data_dir=str(sample_dataset_dir),
        batch_size=4,
        device='cpu',
        seed=123
    )

    metrics2 = evaluate(
        checkpoint_path=str(sample_checkpoint),
        data_dir=str(sample_dataset_dir),
        batch_size=4,
        device='cpu',
        seed=123
    )

    # Results should be identical with same seed
    assert metrics1['per_puzzle_accuracy'] == metrics2['per_puzzle_accuracy']
    assert metrics1['per_cell_accuracy'] == metrics2['per_cell_accuracy']


def test_evaluate_ema_checkpoint_format(model, tmp_path, sample_dataset_dir):
    """Test loading EMA checkpoint format (simplified format from train.py)."""
    checkpoint_path = tmp_path / "checkpoint_ema_test.pt"

    # Save EMA checkpoint (simplified format, no optimizer/scheduler)
    torch.save({
        'epoch': 100,
        'global_step': 10000,
        'model_state_dict': model.state_dict(),
        'loss': 0.123,
    }, checkpoint_path)

    # Should load and evaluate successfully
    metrics = evaluate(
        checkpoint_path=str(checkpoint_path),
        data_dir=str(sample_dataset_dir),
        batch_size=4,
        device='cpu',
        seed=42
    )

    assert metrics is not None
    assert 'per_puzzle_accuracy' in metrics


def test_evaluate_regular_checkpoint_format(model, tmp_path, sample_dataset_dir):
    """Test checkpoint format matches training script output."""
    checkpoint_path = tmp_path / "checkpoint_test.pt"

    # Save checkpoint in same format as train.py
    torch.save({
        'epoch': 100,
        'global_step': 10000,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': {},  # Not used in eval
        'scheduler_state_dict': {},  # Not used in eval
        'ema_shadow': {},  # Not used in eval
        'loss': 0.123,
    }, checkpoint_path)

    # Should load and evaluate successfully
    metrics = evaluate(
        checkpoint_path=str(checkpoint_path),
        data_dir=str(sample_dataset_dir),
        batch_size=4,
        device='cpu',
        seed=42
    )

    assert metrics is not None
    assert 'per_puzzle_accuracy' in metrics
