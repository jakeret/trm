"""
Tests for evaluation script (eval.py).

Tests cover:
- Checkpoint loading
- Evaluation function
- Accuracy computation
- Integration with real dataset
"""

import tempfile
from pathlib import Path

import pytest
import torch
import numpy as np

from eval import evaluate, load_checkpoint
from model import TRM
from puzzle_dataset import PuzzleDataset, PuzzleDatasetConfig
from losses import IGNORE_LABEL_ID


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


class MockDataset:
    """Mock dataset that yields a fixed number of batches."""

    def __init__(self, num_batches, batch_size, device):
        self.num_batches = num_batches
        self.batch_size = batch_size
        self.device = device

    def __iter__(self):
        for _ in range(self.num_batches):
            # Create simple synthetic batch
            # Inputs: random values 0-9
            inputs = torch.randint(0, 10, (self.batch_size, 81), device=self.device)

            # Labels: same as inputs (perfect case)
            labels = inputs.clone()

            yield {
                'inputs': inputs,
                'labels': labels,
            }


def test_load_checkpoint(sample_checkpoint, device):
    """Test that checkpoint loading works correctly."""
    model = load_checkpoint(sample_checkpoint, device)

    # Check model is loaded
    assert model is not None
    assert isinstance(model, TRM)

    # Check model is in eval mode
    assert not model.training

    # Check model parameters are loaded
    num_params = sum(p.numel() for p in model.parameters())
    assert num_params > 0


def test_load_checkpoint_missing_file(device):
    """Test that loading non-existent checkpoint raises error."""
    with pytest.raises(FileNotFoundError):
        load_checkpoint(Path("nonexistent.pt"), device)


def test_evaluate_perfect_accuracy(model, device):
    """Test evaluation with perfect predictions (100% accuracy)."""
    # Create mock dataset where inputs == labels
    dataset = MockDataset(num_batches=5, batch_size=16, device=device)

    # Override model forward to return perfect predictions
    original_forward = model.forward

    def perfect_forward(x_input, y=None, z=None):
        # Get original outputs
        (y_out, z_out), y_hat, q_hat = original_forward(x_input, y, z)

        # Create perfect predictions: one-hot encoding of labels
        batch_size = x_input.size(0)
        perfect_y_hat = torch.zeros(batch_size, 81, 11, device=device)

        # Set logits to favor correct answer
        for b in range(batch_size):
            for pos in range(81):
                perfect_y_hat[b, pos, x_input[b, pos]] = 10.0  # High logit for correct answer

        return (y_out, z_out), perfect_y_hat, q_hat

    model.forward = perfect_forward

    # Run evaluation
    metrics = evaluate(model, dataset, device)

    # Restore original forward
    model.forward = original_forward

    # Check perfect accuracy
    assert metrics['per_puzzle_accuracy'] == 100.0
    assert metrics['per_cell_accuracy'] == 100.0
    assert metrics['num_puzzles'] == 5 * 16  # 5 batches * 16 per batch
    assert metrics['num_cells'] == 5 * 16 * 81
    assert metrics['correct_puzzles'] == 5 * 16
    assert metrics['correct_cells'] == 5 * 16 * 81


def test_evaluate_zero_accuracy(model, device):
    """Test evaluation with completely wrong predictions (0% accuracy)."""
    # Create mock dataset
    dataset = MockDataset(num_batches=5, batch_size=16, device=device)

    # Override model forward to return wrong predictions
    original_forward = model.forward

    def wrong_forward(x_input, y=None, z=None):
        # Get original outputs
        (y_out, z_out), y_hat, q_hat = original_forward(x_input, y, z)

        # Create wrong predictions: opposite of correct answer
        batch_size = x_input.size(0)
        wrong_y_hat = torch.zeros(batch_size, 81, 11, device=device)

        # Set logits to favor wrong answer
        for b in range(batch_size):
            for pos in range(81):
                correct_label = x_input[b, pos].item()
                wrong_label = (correct_label + 1) % 10  # Wrong answer
                wrong_y_hat[b, pos, wrong_label] = 10.0

        return (y_out, z_out), wrong_y_hat, q_hat

    model.forward = wrong_forward

    # Run evaluation
    metrics = evaluate(model, dataset, device)

    # Restore original forward
    model.forward = original_forward

    # Check zero accuracy
    assert metrics['per_puzzle_accuracy'] == 0.0
    assert metrics['per_cell_accuracy'] == 0.0
    assert metrics['correct_puzzles'] == 0
    assert metrics['correct_cells'] == 0


def test_evaluate_partial_accuracy(model, device):
    """Test evaluation with partial correctness."""
    # Create mock dataset
    dataset = MockDataset(num_batches=4, batch_size=10, device=device)

    # Override model forward to return 50% correct predictions
    original_forward = model.forward

    def partial_forward(x_input, y=None, z=None):
        # Get original outputs
        (y_out, z_out), y_hat, q_hat = original_forward(x_input, y, z)

        # Create 50% correct predictions
        batch_size = x_input.size(0)
        partial_y_hat = torch.zeros(batch_size, 81, 11, device=device)

        # First half correct, second half wrong
        for b in range(batch_size):
            for pos in range(81):
                correct_label = x_input[b, pos].item()
                if pos < 40:  # First ~50% correct
                    partial_y_hat[b, pos, correct_label] = 10.0
                else:  # Second ~50% wrong
                    wrong_label = (correct_label + 1) % 10
                    partial_y_hat[b, pos, wrong_label] = 10.0

        return (y_out, z_out), partial_y_hat, q_hat

    model.forward = partial_forward

    # Run evaluation
    metrics = evaluate(model, dataset, device)

    # Restore original forward
    model.forward = original_forward

    # Check partial accuracy
    # Per-cell should be ~50%
    assert 45.0 <= metrics['per_cell_accuracy'] <= 55.0

    # Per-puzzle should be 0% (no puzzle is fully correct)
    assert metrics['per_puzzle_accuracy'] == 0.0


def test_evaluate_with_ignore_labels(model, device):
    """Test evaluation correctly ignores IGNORE_LABEL_ID positions."""

    class MockDatasetWithIgnore:
        """Mock dataset with some ignored labels."""

        def __init__(self):
            self.device = device

        def __iter__(self):
            # Single batch with some ignored positions
            inputs = torch.randint(0, 10, (4, 81), device=device)
            labels = inputs.clone()

            # Mark first 10 positions as ignored
            labels[:, :10] = IGNORE_LABEL_ID

            yield {
                'inputs': inputs,
                'labels': labels,
            }

    dataset = MockDatasetWithIgnore()

    # Override model to return perfect predictions
    original_forward = model.forward

    def perfect_forward(x_input, y=None, z=None):
        (y_out, z_out), y_hat, q_hat = original_forward(x_input, y, z)

        batch_size = x_input.size(0)
        perfect_y_hat = torch.zeros(batch_size, 81, 11, device=device)

        for b in range(batch_size):
            for pos in range(81):
                perfect_y_hat[b, pos, x_input[b, pos]] = 10.0

        return (y_out, z_out), perfect_y_hat, q_hat

    model.forward = perfect_forward

    # Run evaluation
    metrics = evaluate(model, dataset, device)

    # Restore original forward
    model.forward = original_forward

    # Check that ignored positions are not counted
    # 4 puzzles * 81 cells = 324 total, but 4 * 10 = 40 are ignored
    assert metrics['num_cells'] == 4 * 71  # Only non-ignored cells
    assert metrics['per_cell_accuracy'] == 100.0  # All non-ignored cells correct

    # Per-puzzle accuracy should be 0% because ignored cells are never "correct"
    # (the predictions don't match IGNORE_LABEL_ID)
    assert metrics['per_puzzle_accuracy'] == 0.0


def test_evaluate_empty_dataset(model, device):
    """Test evaluation with empty dataset."""

    class EmptyDataset:
        def __iter__(self):
            return iter([])

    dataset = EmptyDataset()

    # Run evaluation
    metrics = evaluate(model, dataset, device)

    # Check zero counts
    assert metrics['num_puzzles'] == 0
    assert metrics['num_cells'] == 0
    assert metrics['per_puzzle_accuracy'] == 0.0
    assert metrics['per_cell_accuracy'] == 0.0


def test_evaluate_model_in_eval_mode(model, device):
    """Test that evaluate() puts model in eval mode."""
    # Set model to train mode
    model.train()
    assert model.training

    # Create mock dataset
    dataset = MockDataset(num_batches=1, batch_size=4, device=device)

    # Run evaluation
    evaluate(model, dataset, device)

    # Model should now be in eval mode
    assert not model.training


@pytest.mark.integration
def test_evaluate_with_real_model_forward(device):
    """Integration test: Evaluate with real model forward pass."""
    # Create real model
    model = TRM(
        vocab_size=11,
        context_length=81
    )
    model.to(device)
    model.eval()

    # Create mock dataset
    dataset = MockDataset(num_batches=2, batch_size=8, device=device)

    # Run evaluation (will use real model, so accuracy will be random)
    metrics = evaluate(model, dataset, device)

    # Just check that metrics are computed
    assert 0.0 <= metrics['per_puzzle_accuracy'] <= 100.0
    assert 0.0 <= metrics['per_cell_accuracy'] <= 100.0
    assert metrics['num_puzzles'] == 2 * 8
    assert metrics['num_cells'] == 2 * 8 * 81


def test_checkpoint_format_compatibility(model, tmp_path, device):
    """Test that checkpoint format matches training script output."""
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

    # Load checkpoint
    loaded_model = load_checkpoint(checkpoint_path, device)

    # Check parameters match
    for (name1, param1), (name2, param2) in zip(
        model.named_parameters(),
        loaded_model.named_parameters()
    ):
        assert name1 == name2
        assert torch.allclose(param1, param2)


def test_ema_checkpoint_format(model, tmp_path, device):
    """Test loading EMA checkpoint format (simplified format from train.py)."""
    checkpoint_path = tmp_path / "checkpoint_ema_test.pt"

    # Save EMA checkpoint (simplified format, no optimizer/scheduler)
    torch.save({
        'epoch': 100,
        'global_step': 10000,
        'model_state_dict': model.state_dict(),
        'loss': 0.123,
    }, checkpoint_path)

    # Load checkpoint
    loaded_model = load_checkpoint(checkpoint_path, device)

    # Check parameters match
    for (name1, param1), (name2, param2) in zip(
        model.named_parameters(),
        loaded_model.named_parameters()
    ):
        assert name1 == name2
        assert torch.allclose(param1, param2)
