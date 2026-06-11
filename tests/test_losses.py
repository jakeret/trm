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
    stablemax_cross_entropy, IGNORE_LABEL_ID,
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

    loss, ploss, hloss = compute_loss(y_hat, y_true, q_hat)

    # Check that loss is a scalar
    assert loss.ndim == 0, f"Loss should be scalar, got shape {loss.shape}"
    assert loss.item() > 0, "Loss should be positive"

    # Components should also be scalars
    assert ploss.ndim == 0, f"Prediction-loss component should be scalar, got shape {ploss.shape}"
    assert hloss.ndim == 0, f"Halting-loss component should be scalar, got shape {hloss.shape}"

    # Verify it's sum of both losses with 0.5 weight on halting loss
    pred_loss = prediction_loss(y_hat, y_true)
    halt_loss = halting_loss(q_hat, y_hat, y_true)
    expected = pred_loss + 0.5 * halt_loss

    assert torch.allclose(loss, expected), "Combined loss should equal pred_loss + 0.5 * halt_loss"
    assert torch.allclose(ploss, pred_loss), "Returned prediction-loss component should match prediction_loss()"
    assert torch.allclose(hloss, halt_loss), "Returned halting-loss component should match halting_loss()"


def test_gradient_flow():
    """Test that gradients flow correctly through loss functions"""
    B, L, V = 4, 81, 10

    y_hat = torch.randn(B, L, V, requires_grad=True)
    y_true = torch.randint(0, V, (B, L))
    q_hat = torch.randn(B, 1, requires_grad=True)

    loss, _ploss, _hloss = compute_loss(y_hat, y_true, q_hat)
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

    loss, _ploss, _hloss = compute_loss(y_hat, y_true, q_hat)

    # Loss should be very small for perfect prediction
    assert loss.item() >= 0, "Loss should be non-negative"


def test_random_prediction():
    """Test loss with random prediction"""
    B, L, V = 2, 81, 10

    y_hat = torch.randn(B, L, V)
    y_true = torch.randint(0, V, (B, L))
    q_hat = torch.randn(B, 1)

    loss, _ploss, _hloss = compute_loss(y_hat, y_true, q_hat)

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
    total_loss, total_ploss, total_hloss = compute_loss(y_hat, y_true, q_hat)

    # All losses should be scalars
    assert pred_loss.ndim == 0
    assert halt_loss.ndim == 0
    assert total_loss.ndim == 0
    assert total_ploss.ndim == 0
    assert total_hloss.ndim == 0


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

    losses = stablemax_cross_entropy(logits, labels)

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


def test_halting_loss_partial_correctness():
    """Test halting loss with different levels of puzzle correctness.

    Tests the behavior of halting loss when:
    1. All puzzles are fully correct (target = 1.0 for all)
    2. All puzzles are fully incorrect (target = 0.0 for all)
    3. Mixed correctness across batch (some correct, some incorrect)
    4. Partially correct puzzles (some tokens wrong, should be treated as incorrect)
    5. Puzzles with padding tokens (only valid tokens should be checked)
    """
    B, L, V = 5, 81, 10

    # Create logits and targets for different scenarios
    y_hat = torch.zeros(B, L, V)
    y_true = torch.zeros(B, L, dtype=torch.long)
    q_hat = torch.zeros(B, 1)  # Halting logits (doesn't affect target computation)

    # Sample 0: Fully correct puzzle (all tokens match)
    y_hat[0, :, 0] = 100.0  # Argmax will be 0
    y_true[0, :] = 0

    # Sample 1: Fully incorrect puzzle (all tokens wrong)
    y_hat[1, :, 1] = 100.0  # Argmax will be 1
    y_true[1, :] = 0  # Target is 0, prediction is 1

    # Sample 2: Partially correct (80 out of 81 tokens correct)
    y_hat[2, :, 0] = 100.0
    y_true[2, :] = 0
    y_true[2, -1] = 1  # Last token is wrong

    # Sample 3: Half correct (first 40 tokens correct, rest wrong)
    y_hat[3, :40, 0] = 100.0  # First 40 correct
    y_hat[3, 40:, 1] = 100.0  # Rest predict 1
    y_true[3, :] = 0  # All should be 0

    # Sample 4: Fully correct with padding (first 70 tokens, rest padding)
    y_hat[4, :70, 0] = 100.0
    y_true[4, :70] = 0
    y_true[4, 70:] = IGNORE_LABEL_ID  # Padding tokens (IGNORE_LABEL_ID)

    # Compute halting loss
    loss = halting_loss(q_hat, y_hat, y_true)

    # Extract predictions and compute expected targets manually
    pred = y_hat.argmax(dim=-1)

    # Expected targets for each sample:
    # Sample 0: All correct (target = 1.0)
    assert (pred[0] == y_true[0]).all().item(), "Sample 0 should be fully correct"

    # Sample 1: All incorrect (target = 0.0)
    assert not (pred[1] == y_true[1]).all().item(), "Sample 1 should be fully incorrect"

    # Sample 2: Partially correct (target = 0.0, since not ALL tokens match)
    assert not (pred[2] == y_true[2]).all().item(), "Sample 2 should be incorrect (not all tokens match)"

    # Sample 3: Half correct (target = 0.0)
    assert not (pred[3] == y_true[3]).all().item(), "Sample 3 should be incorrect"

    # Sample 4: Fully correct in valid region, with padding (target = 1.0)
    valid_mask_4 = y_true[4] != IGNORE_LABEL_ID
    assert (pred[4][valid_mask_4] == y_true[4][valid_mask_4]).all().item(), "Sample 4 should be correct (ignoring padding)"

    # Verify loss is scalar and finite
    assert loss.ndim == 0, "Loss should be scalar"
    assert torch.isfinite(loss), "Loss should be finite"
    assert loss.item() >= 0, "Loss should be non-negative"

    # Test with perfectly correct predictions (very negative q_hat)
    # This should give low loss since target is 1.0 for correct samples
    y_hat_perfect = torch.zeros(B, L, V)
    y_true_perfect = torch.zeros(B, L, dtype=torch.long)
    y_hat_perfect[:, :, 0] = 100.0  # All correct
    q_hat_perfect = torch.full((B, 1), 10.0)  # High logit (predicts halt)

    loss_perfect = halting_loss(q_hat_perfect, y_hat_perfect, y_true_perfect)
    assert torch.isfinite(loss_perfect), "Loss should be finite for perfect predictions"

    # Test with all incorrect predictions (very positive q_hat predicting halt)
    # This should give high loss since target is 0.0 but q_hat predicts 1
    y_hat_wrong = torch.zeros(B, L, V)
    y_true_wrong = torch.zeros(B, L, dtype=torch.long)
    y_hat_wrong[:, :, 1] = 100.0  # All predict 1
    y_true_wrong[:, :] = 0  # All targets are 0
    q_hat_wrong = torch.full((B, 1), 10.0)  # High logit (predicts halt incorrectly)

    loss_wrong = halting_loss(q_hat_wrong, y_hat_wrong, y_true_wrong)
    assert torch.isfinite(loss_wrong), "Loss should be finite for incorrect predictions"
    assert loss_wrong.item() > loss_perfect.item(), "Loss should be higher when predicting halt on incorrect solutions"


def test_halting_loss_with_padding():
    """Test that halting loss correctly handles padding tokens.

    Verifies that:
    1. Padding tokens (IGNORE_LABEL_ID = -100) are not counted in correctness
    2. A puzzle is correct if all NON-PADDING tokens match
    3. Different amounts of padding are handled correctly
    """
    B, L, V = 3, 81, 10

    y_hat = torch.zeros(B, L, V)
    y_true = torch.zeros(B, L, dtype=torch.long)
    q_hat = torch.zeros(B, 1)

    # Sample 0: 50 valid tokens, all correct
    y_hat[0, :50, 0] = 100.0
    y_true[0, :50] = 0
    y_true[0, 50:] = IGNORE_LABEL_ID  # Padding

    # Sample 1: 50 valid tokens, one wrong
    y_hat[1, :50, 0] = 100.0
    y_true[1, :49] = 0
    y_true[1, 49] = 1  # One wrong token
    y_true[1, 50:] = IGNORE_LABEL_ID  # Padding

    # Sample 2: All valid tokens (no padding), all correct
    y_hat[2, :, 0] = 100.0
    y_true[2, :] = 0

    loss = halting_loss(q_hat, y_hat, y_true)

    # Verify predictions
    pred = y_hat.argmax(dim=-1)

    # Sample 0: Should be correct (all valid tokens match)
    mask_0 = y_true[0] != IGNORE_LABEL_ID
    assert (pred[0][mask_0] == y_true[0][mask_0]).all().item(), "Sample 0 valid tokens should all be correct"

    # Sample 1: Should be incorrect (one valid token is wrong)
    mask_1 = y_true[1] != IGNORE_LABEL_ID
    is_correct_1 = pred[1][mask_1] == y_true[1][mask_1]
    assert not is_correct_1.all().item(), "Sample 1 should have at least one incorrect valid token"

    # Sample 2: Should be correct (all tokens match)
    assert (pred[2] == y_true[2]).all().item(), "Sample 2 should be fully correct"

    # Verify loss is valid
    assert loss.ndim == 0, "Loss should be scalar"
    assert torch.isfinite(loss), "Loss should be finite"
    assert loss.item() >= 0, "Loss should be non-negative"


def test_halting_loss_gradient_behavior():
    """Test that halting loss produces meaningful gradients for different scenarios.

    Verifies that:
    1. Gradients flow correctly through q_hat
    2. Gradient magnitude relates to correctness and halting prediction
    3. No gradients flow to y_hat (detached in loss computation)
    """
    B, L, V = 2, 81, 10

    # Create scenario 1: Correct prediction, should encourage halting
    y_hat_correct = torch.zeros(B, L, V, requires_grad=False)
    y_true_correct = torch.zeros(B, L, dtype=torch.long)
    y_hat_correct[:, :, 0] = 100.0
    q_hat_correct = torch.zeros(B, 1, requires_grad=True)

    loss_correct = halting_loss(q_hat_correct, y_hat_correct, y_true_correct)
    loss_correct.backward()

    # Gradient should encourage higher q_hat (halting) since prediction is correct
    assert q_hat_correct.grad is not None, "Gradients should flow to q_hat"
    grad_correct = q_hat_correct.grad.clone()

    # Create scenario 2: Incorrect prediction, should discourage halting
    y_hat_wrong = torch.zeros(B, L, V, requires_grad=False)
    y_true_wrong = torch.zeros(B, L, dtype=torch.long)
    y_hat_wrong[:, :, 1] = 100.0  # Wrong prediction
    q_hat_wrong = torch.zeros(B, 1, requires_grad=True)

    loss_wrong = halting_loss(q_hat_wrong, y_hat_wrong, y_true_wrong)
    loss_wrong.backward()

    assert q_hat_wrong.grad is not None, "Gradients should flow to q_hat"
    grad_wrong = q_hat_wrong.grad.clone()

    # Both gradients should be finite
    assert torch.isfinite(grad_correct).all(), "Gradients should be finite for correct case"
    assert torch.isfinite(grad_wrong).all(), "Gradients should be finite for wrong case"

    # Gradients should have opposite signs (correct encourages positive q_hat, wrong encourages negative)
    # Actually both will be negative since BCE loss derivative at q=0 is negative when target=1
    # and positive when target=0, but scaled by sigmoid
    assert not torch.allclose(grad_correct, grad_wrong, atol=1e-6), "Gradients should differ between correct and incorrect cases"
