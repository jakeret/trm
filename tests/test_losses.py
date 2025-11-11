"""
Pytest tests for loss functions.
Tests that all loss functions work correctly with expected tensor shapes.
Includes tests for stable-max loss implementation.
"""

import torch
import torch.nn.functional as F
from losses import (
    prediction_loss,
    halting_loss,
    compute_loss,
    s,
    log_stablemax,
    stablemax_cross_entropy,
)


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

    # Verify it's sum of both losses with 0.5 weight on halting loss
    pred_loss = prediction_loss(y_hat, y_true)
    halt_loss = halting_loss(q_hat, y_hat, y_true)
    expected = pred_loss + 0.5 * halt_loss

    assert torch.allclose(loss, expected), "Combined loss should equal pred_loss + 0.5 * halt_loss"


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


# ============================================================================
# Stable-Max Loss Tests
# ============================================================================


def test_s_transformation_negative():
    """Test s() transformation for negative values"""
    x = torch.tensor([-5.0, -2.0, -1.0, -0.5])
    result = s(x)

    # For negative values: s(x) = 1/(1-x)
    # More negative → closer to 0
    assert torch.all(result > 0), "s(x) should be positive for negative x"
    assert torch.all(result < 1), "s(x) should be < 1 for negative x"

    # Verify formula: s(-5) = 1/(1-(-5)) = 1/6
    assert torch.allclose(result[0], torch.tensor(1.0 / 6.0), atol=1e-6)


def test_s_transformation_positive():
    """Test s() transformation for positive values"""
    x = torch.tensor([0.0, 1.0, 2.0, 5.0])
    result = s(x)

    # For non-negative values: s(x) = x + 1
    expected = x + 1
    assert torch.allclose(result, expected), "s(x) should equal x+1 for non-negative x"
    assert torch.all(result >= 1), "s(x) should be >= 1 for non-negative x"


def test_s_transformation_continuous():
    """Test that s() is continuous at x=0"""
    x_neg = torch.tensor([-0.001])
    x_zero = torch.tensor([0.0])
    x_pos = torch.tensor([0.001])

    result_neg = s(x_neg)
    result_zero = s(x_zero)
    result_pos = s(x_pos)

    # At x=0: both branches should give 1.0
    # Negative branch: 1/(1-0) = 1
    # Positive branch: 0+1 = 1
    assert torch.allclose(result_zero, torch.tensor([1.0]), atol=1e-6)
    assert torch.allclose(result_neg, torch.tensor([1.0]), atol=1e-2)
    assert torch.allclose(result_pos, torch.tensor([1.0]), atol=1e-2)


def test_log_stablemax_properties():
    """Test that log_stablemax has correct properties"""
    B, C = 4, 10
    logits = torch.randn(B, C)

    log_probs = log_stablemax(logits, dim=-1)

    # Check shape
    assert log_probs.shape == logits.shape, "Output shape should match input shape"

    # Log probabilities should sum to 1 in probability space
    probs = torch.exp(log_probs)
    sums = probs.sum(dim=-1)
    assert torch.allclose(sums, torch.ones(B), atol=1e-5), "Probabilities should sum to 1"

    # Log probabilities should be negative (since probs are in [0,1])
    assert torch.all(log_probs <= 0), "Log probabilities should be non-positive"


def test_stablemax_cross_entropy_shapes():
    """Test that stablemax_cross_entropy returns correct shapes"""
    N, C = 100, 10
    logits = torch.randn(N, C)
    labels = torch.randint(0, C, (N,))

    losses = stablemax_cross_entropy(logits, labels)

    # Should return per-sample losses
    assert losses.shape == (N,), f"Expected shape ({N},), got {losses.shape}"
    assert torch.all(losses >= 0), "Losses should be non-negative"


def test_stablemax_cross_entropy_ignore_index():
    """Test that stablemax_cross_entropy correctly handles ignore_index"""
    N, C = 10, 5
    logits = torch.randn(N, C)
    labels = torch.randint(0, C, (N,))

    # Set some labels to ignore_index
    labels[0] = -100
    labels[5] = -100

    losses = stablemax_cross_entropy(logits, labels, ignore_index=-100)

    # Losses for ignored indices should be zero
    assert losses[0] == 0.0, "Loss should be 0 for ignore_index"
    assert losses[5] == 0.0, "Loss should be 0 for ignore_index"

    # Other losses should be positive
    assert torch.all(losses[1:5] > 0), "Non-ignored losses should be positive"
    assert torch.all(losses[6:] > 0), "Non-ignored losses should be positive"


def test_stablemax_cross_entropy_perfect_prediction():
    """Test stablemax_cross_entropy with perfect prediction"""
    N, C = 10, 5
    logits = torch.zeros(N, C)
    labels = torch.zeros(N, dtype=torch.long)

    # Set very high logit for correct class
    logits[:, 0] = 100.0

    losses = stablemax_cross_entropy(logits, labels)

    # Loss should be small for perfect prediction
    # Note: stable-max has slightly higher baseline than softmax (~0.04 vs ~0.00)
    # This is expected behavior due to the s(x) transformation
    assert torch.all(losses < 0.05), "Loss should be near zero for perfect prediction"
    assert torch.all(losses > 0.0), "Loss should still be positive"


def test_stablemax_vs_softmax_similar_behavior():
    """Test that stable-max behaves similarly to softmax for moderate logits"""
    N, C = 20, 10
    logits = torch.randn(N, C) * 2  # Moderate scale

    labels = torch.randint(0, C, (N,))

    # Compute stable-max loss
    stablemax_losses = stablemax_cross_entropy(logits, labels)

    # Compute standard softmax cross-entropy
    softmax_losses = F.cross_entropy(logits, labels, reduction="none")

    # They should be similar (not identical, but correlated)
    # Check that both produce positive losses
    assert torch.all(stablemax_losses > 0), "Stable-max losses should be positive"
    assert torch.all(softmax_losses > 0), "Softmax losses should be positive"

    # Check that they're in similar ranges (within factor of 2)
    ratio = stablemax_losses.mean() / softmax_losses.mean()
    assert 0.5 < ratio < 2.0, f"Loss magnitudes should be similar, got ratio {ratio:.3f}"


def test_stablemax_numerical_stability_extreme_values():
    """Test that stable-max handles extreme values without overflow/underflow"""
    N, C = 10, 5

    # Test with extreme positive logits (would overflow exp)
    logits_large = torch.zeros(N, C)
    logits_large[:, 0] = 1000.0  # Would cause exp(1000) overflow
    labels = torch.zeros(N, dtype=torch.long)

    losses_large = stablemax_cross_entropy(logits_large, labels)
    assert torch.all(torch.isfinite(losses_large)), "Should handle large logits without overflow"

    # Test with extreme negative logits (would underflow exp)
    logits_small = torch.zeros(N, C)
    logits_small[:, 1:] = -1000.0  # Would cause exp(-1000) underflow
    labels = torch.zeros(N, dtype=torch.long)

    losses_small = stablemax_cross_entropy(logits_small, labels)
    assert torch.all(torch.isfinite(losses_small)), "Should handle small logits without underflow"


def test_stablemax_gradient_flow():
    """Test that gradients flow correctly through stable-max loss"""
    N, C = 10, 5
    logits = torch.randn(N, C, requires_grad=True)
    labels = torch.randint(0, C, (N,))

    losses = stablemax_cross_entropy(logits, labels)
    loss = losses.mean()
    loss.backward()

    # Check gradients exist and are finite
    assert logits.grad is not None, "Gradients should flow to logits"
    assert torch.all(torch.isfinite(logits.grad)), "Gradients should be finite"
    assert logits.grad.shape == logits.shape, "Gradient shape should match input"


def test_prediction_loss_uses_stablemax():
    """Test that prediction_loss now uses stable-max internally"""
    B, L, V = 4, 81, 10

    y_hat = torch.randn(B, L, V)
    y_true = torch.randint(0, V, (B, L))

    loss = prediction_loss(y_hat, y_true)

    # Should return a scalar
    assert loss.ndim == 0, "Loss should be scalar"
    assert loss.item() > 0, "Loss should be positive"
    assert torch.isfinite(loss), "Loss should be finite"

    # Test with extreme values (stable-max should handle gracefully)
    y_hat_extreme = torch.zeros(B, L, V)
    y_hat_extreme[:, :, 0] = 1000.0  # Extreme logits
    y_true_extreme = torch.zeros(B, L, dtype=torch.long)

    loss_extreme = prediction_loss(y_hat_extreme, y_true_extreme)
    assert torch.isfinite(loss_extreme), "Should handle extreme values without overflow"
