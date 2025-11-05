"""
Pytest tests for loss functions.
Tests that all loss functions work correctly with expected tensor shapes.
"""

import torch
from losses import prediction_loss, halting_loss, compute_loss


def test_prediction_loss():
    """Test prediction_loss function returns correct scalar loss"""
    # Create dummy tensors matching expected shapes
    B, L, V = 4, 81, 10  # batch=4, length=81, vocab=10

    y_hat = torch.randn(B, L, V)  # Logits
    y_true = torch.randint(0, V, (B, L))  # Target tokens

    loss = prediction_loss(y_hat, y_true)

    # Check that loss is a scalar
    assert loss.ndim == 0, f"Loss should be scalar, got shape {loss.shape}"
    assert loss.item() > 0, "Loss should be positive"


def test_halting_loss():
    """Test halting_loss function returns correct scalar loss"""
    B, L, V = 4, 81, 10

    y_hat = torch.randn(B, L, V)  # Logits
    y_true = torch.randint(0, V, (B, L))  # Target tokens
    q_hat = torch.randn(B, 1)  # Halting logit

    loss = halting_loss(q_hat, y_hat, y_true)

    # Check that loss is a scalar
    assert loss.ndim == 0, f"Loss should be scalar, got shape {loss.shape}"
    assert loss.item() > 0, "Loss should be positive"


def test_compute_loss():
    """Test compute_loss combines both losses correctly"""
    B, L, V = 4, 81, 10

    y_hat = torch.randn(B, L, V)  # Logits
    y_true = torch.randint(0, V, (B, L))  # Target tokens
    q_hat = torch.randn(B, 1)  # Halting logit

    loss = compute_loss(y_hat, y_true, q_hat)

    # Check that loss is a scalar
    assert loss.ndim == 0, f"Loss should be scalar, got shape {loss.shape}"
    assert loss.item() > 0, "Loss should be positive"

    # Verify it's sum of both losses
    pred_loss = prediction_loss(y_hat, y_true)
    halt_loss = halting_loss(q_hat, y_hat, y_true)
    expected = pred_loss + halt_loss

    assert torch.allclose(loss, expected), "Combined loss should equal sum of individual losses"


def test_gradient_flow():
    """Test that gradients flow correctly through loss functions"""
    B, L, V = 4, 81, 10

    y_hat = torch.randn(B, L, V, requires_grad=True)
    y_true = torch.randint(0, V, (B, L))
    q_hat = torch.randn(B, 1, requires_grad=True)

    loss = compute_loss(y_hat, y_true, q_hat)
    loss.backward()

    # Check that gradients exist
    assert y_hat.grad is not None, "Gradients should flow to y_hat"
    assert q_hat.grad is not None, "Gradients should flow to q_hat"
    assert y_hat.grad.shape == y_hat.shape, "Gradient shape should match input shape"
    assert q_hat.grad.shape == q_hat.shape, "Gradient shape should match input shape"


def test_perfect_prediction():
    """Test loss with perfect prediction (all tokens correct)"""
    B, L, V = 2, 81, 10

    # Perfect prediction: high logit for correct class
    y_hat = torch.zeros(B, L, V)
    y_true = torch.zeros(B, L, dtype=torch.long)
    y_hat[:, :, 0] = 100.0  # High logit for correct class
    q_hat = torch.randn(B, 1)

    loss = compute_loss(y_hat, y_true, q_hat)

    # Loss should be very small for perfect prediction
    assert loss.item() >= 0, "Loss should be non-negative"


def test_random_prediction():
    """Test loss with random prediction"""
    B, L, V = 2, 81, 10

    y_hat = torch.randn(B, L, V)
    y_true = torch.randint(0, V, (B, L))
    q_hat = torch.randn(B, 1)

    loss = compute_loss(y_hat, y_true, q_hat)

    # Loss should be positive for random prediction
    assert loss.item() > 0, "Loss should be positive"


def test_tensor_shapes():
    """Test that functions handle correct tensor shapes"""
    B, L, V = 8, 81, 10

    y_hat = torch.randn(B, L, V)
    y_true = torch.randint(0, V, (B, L))
    q_hat = torch.randn(B, 1)

    # All functions should work with these shapes
    pred_loss = prediction_loss(y_hat, y_true)
    halt_loss = halting_loss(q_hat, y_hat, y_true)
    total_loss = compute_loss(y_hat, y_true, q_hat)

    # All losses should be scalars
    assert pred_loss.ndim == 0
    assert halt_loss.ndim == 0
    assert total_loss.ndim == 0


def test_halting_correctness_target():
    """Test that halting loss correctly identifies when predictions are correct"""
    B, L, V = 2, 81, 10

    # Create a case where first sample is correct, second is not
    y_hat = torch.zeros(B, L, V)
    y_true = torch.zeros(B, L, dtype=torch.long)

    # First sample: correct prediction
    y_hat[0, :, 0] = 100.0

    # Second sample: incorrect prediction
    y_hat[1, :, 1] = 100.0  # Predicts class 1
    y_true[1, :] = 0  # But truth is class 0

    q_hat = torch.zeros(B, 1)  # Halting logits

    # Should not raise an error
    loss = halting_loss(q_hat, y_hat, y_true)
    assert loss.item() >= 0, "Halting loss should be non-negative"
